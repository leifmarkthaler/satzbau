"""Step 8 - export: the git bundle keeps every ref and gives the same trace;
plain git can verify and read it; the JSON view."""

import shutil
import subprocess

import pytest

from satzbau import canonical
from satzbau.approval import approve, manifest
from satzbau.decisions import (CLOSED, DECISIONS, MAIN, ProposalStale, accept, commit, create, decision, propose,
                               proposals, reject, repository_id)
from satzbau.export import ExportError, document_refs, export_bundle, export_json, import_bundle, write_json
from satzbau.model import Actor, text_hash
from satzbau.patch import Patch
from satzbau.reviews import REVIEWS, review
from satzbau.store import DocumentError, SourceStore
from satzbau.trace import inventory, trace

DR_A = Actor(id="dr_a", kind="human")
TEXT = "Die Erstmobilisation erfolgte am 1. postoperativen Tag."


def mk(pid, base, ops, actor=None, **kw):
    return Patch.model_validate(dict({"id": pid, "base": base, "actor": actor or DR_A.model_dump(),
                                      "reason": pid, "operations": ops}, **kw))


def agent(pid, base, text, attempt):
    return mk(pid, base, [{"op": "set_text", "block": "b_course", "text": text, "expected_text_hash": text_hash(""),
                           "bindings": [{"binding": f"bd_{attempt}", "claim_version": "cl_mob/v1",
                                         "quote": "Erstmobilisation"}]}],
              actor={"id": "writer", "kind": "agent"},
              execution={"run_id": "workflow-1", "task_key": "draft", "task_id": "t-1", "attempt": attempt,
                         "result_digest": canonical.digest({"a": attempt})})


@pytest.fixture
def full(tmp_path):
    """A document with every kind of ref: accepted, rejected, stale and open
    proposals, the decisions log, reviews, an approval."""
    sources = SourceStore(tmp_path / "sources")
    digest = sources.put("Erstmobilisation am 1. postoperativen Tag.".encode())
    doc = create(tmp_path / "doc.git", "doc_01", "Entlassbrief", DR_A)
    base = commit(doc, mk("p_setup", doc.ref(MAIN), [
        {"op": "add_block", "block": "b_course", "key": "clinical_course"},
        {"op": "add_source", "source": digest, "name": "verlauf.txt"},
        {"op": "add_claim", "claim": "cl_mob", "statement": "Erstmobilisation am 1. postoperativen Tag"},
        {"op": "add_evidence", "evidence": "ev_1", "claim_version": "cl_mob/v1", "source": digest,
         "quote": "Erstmobilisation am 1. postoperativen Tag", "relation": "supports"}]), sources)
    for i, pid in enumerate(["p_a", "p_b", "p_c", "p_d"], 1):
        propose(doc, agent(pid, base, TEXT + ("" if i == 1 else f" Variante {i}."), i), sources)
    rev = accept(doc, "p_a", DR_A, "ok", sources=sources).record
    reject(doc, "p_b", DR_A, "zu lang")
    with pytest.raises(ProposalStale):
        accept(doc, "p_c", DR_A, "zu spät", sources=sources)
    review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A)
    approve(doc, "rv_ok", rev, DR_A, "freigegeben")
    return doc, sources, tmp_path


def test_bundle_round_trip_keeps_every_ref_and_the_trace(full):
    doc, sources, tmp = full
    refs = export_bundle(doc, tmp / "doc.bundle")
    assert {MAIN, DECISIONS, REVIEWS} <= set(refs)
    assert any(r.startswith("refs/proposals/") for r in refs) and any(r.startswith(CLOSED) for r in refs)
    copy = import_bundle(tmp / "doc.bundle", tmp / "copy.git")
    assert document_refs(copy) == document_refs(doc)
    assert repository_id(copy) == repository_id(doc)
    assert trace(copy, "clinical_course", sources) == trace(doc, "clinical_course", sources)
    assert inventory(copy) == inventory(doc)
    assert manifest(copy, "rv_ok") == manifest(doc, "rv_ok")             # the approval recomputes byte for byte
    for pid in ("p_a", "p_b", "p_c"):
        assert decision(copy, pid) == decision(doc, pid)
    assert [p.id for p in proposals(copy)] == ["p_d"]


def test_plain_git_verifies_and_reads_the_bundle(full):
    if not shutil.which("git"):
        pytest.skip("no git")
    doc, _, tmp = full
    export_bundle(doc, tmp / "doc.bundle")
    git = lambda *a, cwd=tmp: subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    assert git("init", "--bare", str(tmp / "empty.git")).returncode == 0
    r = git("bundle", "verify", str(tmp / "doc.bundle"), cwd=tmp / "empty.git")     # complete: no prerequisites
    assert r.returncode == 0, r.stderr
    r = git("clone", "--bare", "--mirror", str(tmp / "doc.bundle"), str(tmp / "cloned.git"))
    assert r.returncode == 0, r.stderr
    assert git("fsck", "--strict", cwd=tmp / "cloned.git").returncode == 0
    assert git("rev-parse", "refs/heads/main", cwd=tmp / "cloned.git").stdout.strip() == doc.ref(MAIN)
    log = git("log", "--format=%s", "refs/heads/main", cwd=tmp / "cloned.git").stdout
    assert "ok" in log and "Create doc_01" in log
    # the original repository is readable by git directly, too (HEAD -> main)
    assert git("log", "-1", "--format=%H", cwd=doc.path).stdout.strip() == doc.ref(MAIN)


def test_import_refuses_what_is_not_a_whole_document(full):
    doc, _, tmp = full
    export_bundle(doc, tmp / "doc.bundle")
    import_bundle(tmp / "doc.bundle", tmp / "copy.git")
    with pytest.raises(DocumentError, match="not empty"):
        import_bundle(tmp / "doc.bundle", tmp / "copy.git")
    if shutil.which("git"):
        subprocess.run(["git", "bundle", "create", str(tmp / "other.bundle"), "refs/meta/reviews"],
                       cwd=doc.path, capture_output=True, check=True)
        with pytest.raises(ExportError, match="not a Satzbau document"):
            import_bundle(tmp / "other.bundle", tmp / "other.git")


def test_json_view(full):
    doc, sources, tmp = full
    view = export_json(doc, sources)
    assert view["head"] == doc.ref(MAIN) and view["document"]["id"] == "doc_01"
    assert view["traces"][0]["text"] == TEXT
    assert {p["proposal"]: (p["decision"] or {}).get("decision") for p in view["proposals"]} == {
        "p_a": "accepted", "p_b": "rejected", "p_c": "stale", "p_d": None}
    assert [r["id"] for r in view["reviews"]] == ["rv_1", "rv_ok"]
    write_json(view, tmp / "a.json")
    write_json(export_json(doc, sources), tmp / "b.json")
    assert (tmp / "a.json").read_bytes() == (tmp / "b.json").read_bytes()


def test_import_refuses_a_bundle_with_an_inconsistent_revision(full):
    """A forged revision (a binding to a claim that does not exist) is
    refused at import - the bundle's objects are not trusted because git's ids check out."""
    doc, _, tmp = full
    head = doc.ref(MAIN)
    files = {k: canonical.loads(v) for k, v in doc.files(head).items()}
    files["bindings/b_course.json"][0]["claim_version"] = "cl_gone/v1"
    forged = doc.write_commit(files, [head], "forged", {"Satzbau-Kind": "edit"}, actor="forger")
    with doc.lock():
        assert doc.cas(MAIN, head, forged)
    export_bundle(doc, tmp / "forged.bundle")
    with pytest.raises(ExportError, match="not a valid document state"):
        import_bundle(tmp / "forged.bundle", tmp / "forged.git")
