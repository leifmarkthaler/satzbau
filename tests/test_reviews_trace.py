"""Step 5 - reviews log, claim state, inventory and trace (latest / pinned)."""

import pytest

from satzbau import canonical
from satzbau.decisions import MAIN, accept, commit, create, propose
from satzbau.model import Actor, text_hash
from satzbau.patch import Patch
from satzbau.reviews import REVIEWS, ReviewError, check_evidence, review, reviews
from satzbau.store import SourceStore
from satzbau.trace import inventory, trace

DR_A = Actor(id="dr_a", kind="human")
DR_B = Actor(id="dr_b", kind="human")
BOT = Actor(id="checker", kind="agent")
SOURCE = "Verlauf: Erstmobilisation am 1. postoperativen Tag. Kein Fieber.".encode()
TEXT = "Die Erstmobilisation erfolgte am 1. postoperativen Tag. Der Verlauf war fieberfrei."


def mk(pid, base, ops, actor=None, **kw):
    return Patch.model_validate(dict({"id": pid, "base": base, "actor": actor or {"id": "dr_a", "kind": "human"},
                                      "reason": pid, "operations": ops}, **kw))


@pytest.fixture
def env(tmp_path):
    sources = SourceStore(tmp_path / "sources")
    digest = sources.put(SOURCE)
    doc = create(tmp_path / "doc.git", "doc_01", "Entlassbrief", DR_A)
    commit(doc, mk("p_setup", doc.ref(MAIN), [
        {"op": "add_block", "block": "b_course", "key": "clinical_course"},
        {"op": "add_source", "source": digest, "name": "verlauf.txt"}]))
    agent = mk("p_draft", doc.ref(MAIN), [
        {"op": "add_claim", "claim": "cl_mob", "label": "mobilisation",
         "statement": "Erstmobilisation am 1. postoperativen Tag"},
        {"op": "add_claim", "claim": "cl_fever", "statement": "fieberfreier Verlauf"},
        {"op": "add_evidence", "evidence": "ev_1", "claim_version": "cl_mob/v1", "source": digest,
         "quote": "Erstmobilisation am 1. postoperativen Tag", "relation": "supports"},
        {"op": "set_text", "block": "b_course", "text": TEXT, "expected_text_hash": text_hash(""),
         "bindings": [{"binding": "bd_mob", "claim_version": "cl_mob/v1",
                       "quote": "Erstmobilisation erfolgte am 1. postoperativen Tag"},
                      {"binding": "bd_fever", "claim_version": "cl_fever/v1", "quote": "fieberfrei"}]},
    ], actor={"id": "clinical_writer", "kind": "agent"},
        execution={"run_id": "workflow-1", "task_key": "draft", "task_id": "t-1", "attempt": 1,
                   "result_digest": canonical.digest({"x": 1})})
    propose(doc, agent, sources)
    rev = accept(doc, "p_draft", DR_A, "ok", sources=sources).record
    return doc, sources, digest, rev


def test_reviews_never_move_main(env):
    doc, _, _, rev = env
    r = review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A, "Pflege-Doku")
    assert r.new and doc.ref(MAIN) == rev and doc.ref(REVIEWS) == r.record
    again = review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A, "Pflege-Doku")
    assert not again.new and again.record == r.record
    with pytest.raises(ReviewError, match="other content"):
        review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "contradicted", DR_A)


@pytest.mark.parametrize("target, decision, who, message", [
    ({"type": "claim_version", "ref": "cl_mob/v9"}, "supported", DR_A, "no claim version"),
    ({"type": "claim_version", "ref": "cl_mob/v1"}, "approved", DR_A, "decision"),
    ({"type": "claim_version", "ref": "cl_mob/v1", "extra": 1}, "supported", DR_A, "exactly"),
    ({"type": "revision", "revision": "0" * 40}, "approved", DR_A, "not a revision"),
    ({"type": "binding", "binding": "bd_none", "revision": None}, "confirmed", DR_A, "not a revision"),
    ({"type": "evidence", "evidence": "ev_1"}, "available", DR_A, "machine"),
    ({"type": "opinion"}, "fine", DR_A, "unknown"),
])
def test_invalid_reviews_are_refused(env, target, decision, who, message):
    doc, *_ = env
    with pytest.raises(ReviewError, match=message):
        review(doc, "rv_9", target, decision, who)


def test_a_machine_never_approves(env):
    doc, _, _, rev = env
    with pytest.raises(ReviewError, match="person"):
        review(doc, "rv_9", {"type": "revision", "revision": rev}, "approved", BOT)


def test_trace_answers_the_five_questions(env):
    doc, sources, _, rev = env
    review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A)
    review(doc, "rv_2", {"type": "binding", "binding": "bd_mob", "revision": rev}, "confirmed", DR_A)
    check_evidence(doc, sources, "ev_1", "rv_3")
    t = trace(doc, "clinical_course", sources)
    assert t["text"] == TEXT and t["revision"] == rev
    assert t["authorship"][0]["actor"] == "clinical_writer" and t["authorship"][0]["commit"]
    mob = next(c for c in t["claims"] if c["binding"] == "bd_mob")
    assert mob["quote"] == "Erstmobilisation erfolgte am 1. postoperativen Tag"
    assert mob["evidence"][0]["excerpt"] == "Erstmobilisation am 1. postoperativen Tag"
    assert mob["evidence"][0]["checks"] == ["available"]
    assert mob["review"]["decision"] == "supported" and mob["binding_review"]["decision"] == "confirmed"
    assert mob["produced_by"]["run_id"] == "workflow-1" and mob["produced_by"]["execution"] == "not_checked"
    assert "executions not checked" in t["incomplete"]
    assert "cl_fever/v1 not reviewed by a person" in t["incomplete"]
    assert "cl_mob/v1 not reviewed by a person" not in t["incomplete"]


def test_execution_status_comes_from_the_checker(env):
    doc, sources, _, _ = env
    seen = []
    t = trace(doc, "clinical_course", sources,
              check_execution=lambda ref: seen.append(ref) or "unverified:no seal yet")
    assert seen and seen[0]["run_id"] == "workflow-1"
    assert any("unverified:no seal yet" in i for i in t["incomplete"])


def test_pinned_trace_excludes_later_reviews(env):
    doc, sources, _, rev = env
    first = review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A).record
    review(doc, "rv_2", {"type": "claim_version", "ref": "cl_mob/v1"}, "contradicted", DR_B)
    pinned = trace(doc, "clinical_course", sources, reviews_at=first)
    latest = trace(doc, "clinical_course", sources)
    mob = lambda t: next(c for c in t["claims"] if c["binding"] == "bd_mob")
    assert mob(pinned)["review"] == {"decision": "supported", "by_reviewer": {"dr_a": "supported"},
                                     "disagreement": False, "machine": []}
    assert mob(latest)["review"]["decision"] == "contradicted"
    assert mob(latest)["review"]["disagreement"] is True                 # shown, not averaged
    assert pinned["revision"] == latest["revision"] == rev                # the content is the same
    assert len(reviews(doc, first)) == 1 and len(reviews(doc)) == 2


def test_a_missing_source_is_unavailable_never_verified(env):
    doc, sources, digest, _ = env
    sources.delete(digest)
    t = trace(doc, "clinical_course", sources)
    ev = next(c for c in t["claims"] if c["binding"] == "bd_mob")["evidence"][0]
    assert ev["source_available"] is False and ev["excerpt"] is None
    assert any("unavailable" in i for i in t["incomplete"])
    assert check_evidence(doc, sources, "ev_1", "rv_7").review["decision"] == "unavailable"


def test_binding_review_lapses_when_the_binding_goes_stale(env):
    doc, sources, _, rev = env
    review(doc, "rv_1", {"type": "binding", "binding": "bd_fever", "revision": rev}, "confirmed", DR_A)
    new_text = TEXT.replace("Der Verlauf war fieberfrei.", "Der Verlauf war nicht fieberfrei.")
    commit(doc, mk("p_edit", rev, [{"op": "set_text", "block": "b_course", "text": new_text,
                                     "expected_text_hash": text_hash(TEXT)}], actor={"id": "dr_b", "kind": "human"}))
    t = trace(doc, "clinical_course", sources)
    fever = next(c for c in t["claims"] if c["binding"] == "bd_fever")
    assert fever["binding_status"] == "stale" and fever["binding_review"]["decision"] is None
    mob = next(c for c in t["claims"] if c["binding"] == "bd_mob")
    assert mob["binding_status"] == "current"
    assert any("bd_fever is stale" in i for i in t["incomplete"])
    # the old revision keeps its confirmed binding
    old = trace(doc, "clinical_course", sources, revision=rev)
    assert next(c for c in old["claims"] if c["binding"] == "bd_fever")["binding_review"]["decision"] == "confirmed"


def test_inventory_lists_problems_first(env):
    doc, _, _, rev = env
    review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A)
    base = commit(doc, mk("p_conf", rev, [
        {"op": "add_claim", "claim": "cl_late", "statement": "Mobilisation am 3. Tag"},
        {"op": "relate_claims", "relation": "rl_1", "from_claim": "cl_late", "to_claim": "cl_mob",
         "kind": "conflicts_with"}]))
    commit(doc, mk("p_rev", base, [{"op": "revise_claim", "claim": "cl_fever", "version": 1,
                                     "statement": "subfebrile Temperatur an Tag 2"}]))
    inv = inventory(doc)
    order = [c["claim"] for c in inv["claims"]]
    by = {c["claim"]: c for c in inv["claims"]}
    assert by["cl_late"]["problems"][0] == "conflict" and by["cl_mob"]["relations"]["conflicts_with"] == ["cl_late"]
    assert by["cl_fever"]["use"] == "bound_to_older_version" and by["cl_fever"]["review"] is None
    assert by["cl_mob"]["evidence"] == "supporting" and by["cl_mob"]["review"] == "supported"
    assert order.index("cl_late") < order.index("cl_fever")
    assert set(order[:2]) == {"cl_late", "cl_mob"}                         # both carry the conflict


def test_review_target_is_checked_under_the_document_lock(env, monkeypatch):
    """External review: the check ran before the lock was taken - nothing it
    checks can be removed today, but the check and the write are one step now."""
    import satzbau.reviews as reviews_mod
    doc, *_ = env
    seen = []
    original = reviews_mod._check_target
    monkeypatch.setattr(reviews_mod, "_check_target", lambda d, *a: seen.append(d.locked) or original(d, *a))
    review(doc, "rv_1", {"type": "claim_version", "ref": "cl_mob/v1"}, "supported", DR_A)
    assert seen == [True]
