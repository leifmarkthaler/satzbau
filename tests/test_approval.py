"""Step 7 - approval and seal: the manifest over actual bytes, the seal run,
the receipt outside the manifest, verification that recomputes the manifest."""

import asyncio
import os
import time
import zlib

import pytest

from satzbau import canonical
from satzbau.approval import approve, manifest, receipt, seal, seal_run_id, verify
from satzbau.decisions import MAIN, commit, create
from satzbau.execution import GleitzeitAdapter
from satzbau.model import Actor
from satzbau.patch import Patch
from satzbau.reviews import REVIEWS, ReviewError, review
from satzbau.store import SourceStore

DR_A = Actor(id="dr_a", kind="human")
DR_B = Actor(id="dr_b", kind="human")


def mk(pid, base, ops):
    return Patch.model_validate({"id": pid, "base": base, "actor": DR_A.model_dump(), "reason": pid,
                                 "operations": ops})


@pytest.fixture
def env(tmp_path):
    sources = SourceStore(tmp_path / "sources")
    digest = sources.put("Erstmobilisation am 1. postoperativen Tag.".encode())
    doc = create(tmp_path / "doc.git", "doc_01", "Entlassbrief", DR_A)
    rev = commit(doc, mk("p_1", doc.ref(MAIN), [
        {"op": "add_block", "block": "b_course", "key": "clinical_course",
         "text": "Erstmobilisation am 1. postoperativen Tag."},
        {"op": "add_source", "source": digest, "name": "verlauf.txt"},
        {"op": "add_claim", "claim": "cl_mob", "statement": "Erstmobilisation am 1. postoperativen Tag"},
        {"op": "bind", "binding": "bd_1", "block": "b_course", "claim_version": "cl_mob/v1",
         "quote": "Erstmobilisation"}]))
    review(doc, "rv_claim", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A)
    return doc, sources, digest, rev


# ---------------------------------------------------------------- without Gleitzeit

def test_manifest_covers_bytes_and_is_pinned_to_the_approval(env):
    doc, _, digest, rev = env
    approve(doc, "rv_ok", rev, DR_A, "freigegeben")
    m = manifest(doc, "rv_ok")
    assert m["revision"] == f"git:{rev}" and m["sources"] == [digest]
    assert m["content"].startswith("sha256:") and m["reviews"].startswith("sha256:")
    assert m["approval"] == {"review": "rv_ok", "approver": "dr_a"}
    # later reviews and later revisions do not change an earlier approval's manifest
    review(doc, "rv_later", {"type": "claim_version", "ref": "cl_mob/v1"}, "contradicted", DR_B)
    commit(doc, mk("p_2", rev, [{"op": "add_block", "block": "b_dx", "key": "diagnosis"}]))
    assert manifest(doc, "rv_ok") == m
    assert canonical.digest(manifest(doc, "rv_ok")) == canonical.digest(m)


def test_only_a_person_approves_and_unsealed_is_pending(env):
    doc, _, _, rev = env
    with pytest.raises(ReviewError, match="person"):
        approve(doc, "rv_bot", rev, Actor(id="bot", kind="agent"))
    approve(doc, "rv_ok", rev, DR_A)
    v = asyncio.run(verify(doc, "rv_ok", None))
    assert v["approved"] and v["seal"] == "pending" and receipt(doc, "rv_ok") is None


# ---------------------------------------------------------------- with Gleitzeit (Docker)

@pytest.fixture
def adapter(gleitzeit_server):
    from gleitzeit.client import GleitzeitClient
    url, token = gleitzeit_server
    loop = asyncio.new_event_loop()
    client = GleitzeitClient(url, api_key=token)
    loop.run_until_complete(client.connect())
    yield GleitzeitAdapter(client, labels=("satzbau", "test"), wait_timeout=120), loop
    loop.run_until_complete(client.close())
    loop.close()


def _verified(loop, doc, ad, approval, sources=None, timeout=30):
    """Gleitzeit seals a run when it has finished - wait for it."""
    deadline = time.monotonic() + timeout
    while True:
        v = loop.run_until_complete(verify(doc, approval, ad, sources))
        if v["seal"] != "sealed" or time.monotonic() > deadline:
            return v
        time.sleep(0.5)


def test_seal_and_verify(adapter, env):
    ad, loop = adapter
    doc, sources, _, rev = env
    approve(doc, "rv_ok", rev, DR_A, "freigegeben")
    r = loop.run_until_complete(seal(doc, "rv_ok", ad))
    assert r["execution"]["run_id"] == seal_run_id(doc, "rv_ok")
    assert r["manifest_digest"] == canonical.digest(manifest(doc, "rv_ok"))
    v = _verified(loop, doc, ad, "rv_ok", sources)
    assert v["seal"] == "verified" and v["problems"] == [] and v["sources"] == {d: "available" for d in v["sources"]}
    # sealing again: the same receipt, no second run
    assert loop.run_until_complete(seal(doc, "rv_ok", ad)) == r
    # the receipt is outside the manifest: recording it changed nothing sealed
    assert manifest(doc, "rv_ok")["review_head"] != f"git:{doc.ref(REVIEWS)}"


def test_rewritten_reviews_log_is_a_mismatch_although_gleitzeit_is_intact(adapter, env):
    """A forged reviews log - the claim review turned into 'supported by dr_b'
    - under the same ref: git's ids all check out, the SHA-256 manifest does not."""
    ad, loop = adapter
    doc, sources, _, rev = env
    approve(doc, "rv_ok", rev, DR_A)
    r = loop.run_until_complete(seal(doc, "rv_ok", ad))
    chain = list(reversed(doc.log(REVIEWS)))
    forged_parent = None
    for c in chain:
        files = doc.files(c)
        raw = files.get("reviews/rv_claim.json")
        if raw:
            body = canonical.loads(raw)
            body["reviewer"] = "dr_b"
            files["reviews/rv_claim.json"] = canonical.dumps(body)
        forged_parent = doc.write_commit(files, [forged_parent] if forged_parent else [], doc.summary(c),
                                         doc.trailers(c), actor="forger")
    with doc.lock():
        assert doc.cas(REVIEWS, doc.ref(REVIEWS), forged_parent)
    v = loop.run_until_complete(verify(doc, "rv_ok", ad, sources))
    assert v["seal"] == "mismatch" and v["manifest_digest"] == r["manifest_digest"] != v["recomputed_digest"]
    # Gleitzeit's own record of the seal run is still intact - that alone would have said "fine"
    assert loop.run_until_complete(ad.execution_status(r["execution"])) == "verified"


def test_changed_object_bytes_are_a_mismatch(adapter, env):
    ad, loop = adapter
    doc, sources, _, rev = env
    approve(doc, "rv_ok", rev, DR_A)
    loop.run_until_complete(seal(doc, "rv_ok", ad))
    store = doc.repo.object_store
    tree = store[store[rev.encode()].tree]
    blob_id = store[tree[b"blocks"][1]][b"b_course.json"][1].decode()
    path = doc.path / "objects" / blob_id[:2] / blob_id[2:]
    forged = store[blob_id.encode()].as_raw_string().replace("1. postoperativen".encode(), "3. postoperativen".encode())
    os.chmod(path, 0o644)
    path.write_bytes(zlib.compress(b"blob %d\x00" % len(forged) + forged))
    from satzbau.store import Document
    v = loop.run_until_complete(verify(Document(doc.path), "rv_ok", ad, sources))
    assert v["seal"] == "mismatch" and "do not match their ids" in v["problems"][0]


def test_a_deleted_source_is_reported_beside_a_valid_seal(adapter, env):
    ad, loop = adapter
    doc, sources, digest, rev = env
    approve(doc, "rv_ok", rev, DR_A)
    loop.run_until_complete(seal(doc, "rv_ok", ad))
    sources.delete(digest)
    v = _verified(loop, doc, ad, "rv_ok", sources)
    assert v["seal"] == "verified" and v["approved"]          # the approval and its seal stand
    assert v["sources"] == {digest: "missing"} and any("missing" in p for p in v["problems"])


def test_verify_says_the_approvers_identity_is_not_checked(env):
    doc, _, _, rev = env
    approve(doc, "rv_ok", rev, DR_A)
    v = asyncio.run(verify(doc, "rv_ok", None))
    assert v["approver"] == "dr_a" and v["identity"] == "declared, not checked"
