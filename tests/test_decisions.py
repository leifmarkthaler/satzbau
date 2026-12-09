"""Step 4 - proposals and decisions: one authoritative record, idempotent
retries, stale proposals, dropped operations, crashes, racing processes."""

import json
import subprocess
import sys
import textwrap
import time

import pytest

from satzbau import canonical, decisions
from satzbau.decisions import (CLOSED, DECISIONS, MAIN, DecisionError, ProposalStale, accept, commit,
                               create, decision, find, propose, proposals, reject, state_at)
from satzbau.model import Actor, text_hash
from satzbau.patch import Patch
from satzbau.store import SourceStore

DR_A = Actor(id="dr_a", kind="human")
DR_B = Actor(id="dr_b", kind="human")
WRITER = {"id": "clinical_writer", "kind": "agent"}
SOURCE = "Erstmobilisation am 1. postoperativen Tag.".encode()


def execution(attempt=1, task="t-draft"):
    return {"run_id": "workflow-1", "task_key": "draft", "task_id": task, "attempt": attempt,
            "result_digest": canonical.digest({"attempt": attempt})}


def mk(pid, base, ops, actor=None, **kw):
    return Patch.model_validate(dict({"id": pid, "base": base, "actor": actor or {"id": "dr_a", "kind": "human"},
                                      "reason": f"patch {pid}", "operations": ops}, **kw))


@pytest.fixture
def env(tmp_path):
    sources = SourceStore(tmp_path / "sources")
    digest = sources.put(SOURCE)
    doc = create(tmp_path / "doc.git", "doc_01", "Entlassbrief", DR_A)
    rev = commit(doc, mk("p_setup", doc.ref(MAIN), [
        {"op": "add_block", "block": "b_course", "key": "clinical_course"},
        {"op": "add_source", "source": digest, "name": "verlauf.txt"}]))
    return doc, sources, digest, rev


def draft(env, pid="p_draft", attempt=1, text="Erstmobilisation am 1. postoperativen Tag."):
    doc, _, digest, _ = env
    return mk(pid, doc.ref(MAIN), [
        {"op": "add_claim", "claim": "cl_mob", "statement": "Erstmobilisation am 1. postoperativen Tag"},
        {"op": "add_evidence", "evidence": "ev_1", "claim_version": "cl_mob/v1", "source": digest,
         "quote": "Erstmobilisation am 1. postoperativen Tag", "relation": "supports"},
        {"op": "set_text", "block": "b_course", "text": text, "expected_text_hash": text_hash(""),
         "bindings": [{"binding": "bd_1", "claim_version": "cl_mob/v1", "quote": "Erstmobilisation"}]},
    ], actor=WRITER, execution=execution(attempt))


# ---------------------------------------------------------------- revisions

def test_direct_commit_needs_the_head_and_is_idempotent(env):
    doc, _, _, rev = env
    p = mk("p_title", rev, [{"op": "add_block", "block": "b_dx", "key": "diagnosis"}])
    r1 = commit(doc, p)
    assert commit(doc, p) == r1 and doc.ref(MAIN) == r1
    with pytest.raises(DecisionError, match="based on"):
        commit(doc, mk("p_old", rev, [{"op": "add_block", "block": "b_x", "key": "x"}]))
    with pytest.raises(DecisionError, match="proposed"):
        commit(doc, draft(env))


# ---------------------------------------------------------------- proposals

def test_one_proposal_per_producing_attempt(env):
    doc, sources, _, rev = env
    p = propose(doc, draft(env), sources)
    assert p.new and p.ref == "refs/proposals/gz/workflow-1/t-draft/1" and p.base == rev
    assert doc.ref(MAIN) == rev                                  # proposing never moves main
    again = propose(doc, draft(env), sources)
    assert not again.new and again.commit == p.commit
    with pytest.raises(DecisionError, match="another patch"):
        propose(doc, draft(env, pid="p_other"), sources)         # same attempt, other content
    second = propose(doc, draft(env, pid="p_retry", attempt=2), sources)
    assert second.new and len(proposals(doc)) == 2


# ---------------------------------------------------------------- accept / reject

def test_accept_records_on_main_and_keeps_authorship(env):
    doc, sources, _, rev = env
    p = propose(doc, draft(env), sources)
    d = accept(doc, "p_draft", DR_A, "Fachlich korrekt", sources=sources)
    assert d.new and d.decision == "accepted"
    assert doc.ref(MAIN) == d.record and doc.parents(d.record) == [rev, p.commit]
    state = state_at(doc, d.record)
    assert {s["actor"] for s in state.blocks["b_course"]["authorship"]} == {"clinical_writer"}
    assert state.claims["cl_mob"]["versions"][0]["execution"]["run_id"] == "workflow-1"
    assert doc.trailers(d.record)["Satzbau-Actor"] == "dr_a"     # acceptance is not authorship
    assert proposals(doc) == [] and doc.ref(CLOSED + "gz/workflow-1/t-draft/1") == p.commit
    # retried - by anyone, either way - returns the original decision
    for again in (accept(doc, "p_draft", DR_B, "noch einmal", sources=sources),
                  reject(doc, "p_draft", DR_B, "doch nicht")):
        assert not again.new and again.decision == "accepted" and again.record == d.record
    assert doc.ref(MAIN) == d.record


def test_reject_is_recorded_apart_from_main_and_never_reopened(env):
    doc, sources, _, rev = env
    propose(doc, draft(env), sources)
    d = reject(doc, "p_draft", DR_A, "Quelle fehlt")
    assert d.decision == "rejected" and doc.ref(MAIN) == rev and doc.ref(DECISIONS) == d.record
    assert decision(doc, "p_draft").record == d.record
    again = propose(doc, draft(env), sources)                    # the same attempt arrives again
    assert not again.open and not again.new
    assert accept(doc, "p_draft", DR_A, "x", sources=sources).decision == "rejected"
    assert doc.ref(MAIN) == rev


def test_a_stale_proposal_cannot_overwrite_main(env):
    doc, sources, _, rev = env
    propose(doc, draft(env, pid="p_one", attempt=1), sources)
    propose(doc, draft(env, pid="p_two", attempt=2, text="Erstmobilisation am 1. postoperativen Tag, gut."),
            sources)
    won = accept(doc, "p_one", DR_A, "ok", sources=sources)
    with pytest.raises(ProposalStale):
        accept(doc, "p_two", DR_A, "ok", sources=sources)
    assert doc.ref(MAIN) == won.record
    assert decision(doc, "p_two").decision == "stale"
    assert not find(doc, "p_two").open


def test_accept_with_a_claim_dropped_drops_its_binding_and_evidence(env):
    doc, sources, _, _ = env
    propose(doc, draft(env), sources)
    d = accept(doc, "p_draft", DR_A, "Text ja, Claim nein", drop=[0], sources=sources)
    s = state_at(doc, d.record)
    assert s.blocks["b_course"]["text"] == "Erstmobilisation am 1. postoperativen Tag."
    assert s.claims == {} and s.evidence == {} and s.bindings.get("b_course", []) == []
    assert d.dropped == [0] and decision(doc, "p_draft").dropped == [0]
    with pytest.raises(DecisionError, match="drop"):
        decisions.without(draft(env), [7])


def test_only_people_accept(env):
    doc, sources, _, _ = env
    propose(doc, draft(env), sources)
    with pytest.raises(DecisionError, match="person"):
        accept(doc, "p_draft", Actor(id="reviewer_bot", kind="agent"), "ok", sources=sources)


# ---------------------------------------------------------------- crashes

class Crash(Exception):
    pass


@pytest.mark.parametrize("point, op", [("after_accept", "accept"), ("after_closed_ref", "accept"),
                                       ("after_decision_record", "reject"), ("after_closed_ref", "reject")])
def test_crash_between_record_and_cleanup_recovers(env, monkeypatch, point, op):
    """The authoritative record is written, the process dies before the
    proposal's ref is moved: the next write closes it; a retry returns the
    original decision."""
    doc, sources, _, _ = env
    propose(doc, draft(env), sources)

    def crash(name):
        if name == point:
            raise Crash(name)
    monkeypatch.setattr(decisions, "_checkpoint", crash)
    with pytest.raises(Crash):
        if op == "accept":
            accept(doc, "p_draft", DR_A, "ok", sources=sources)
        else:
            reject(doc, "p_draft", DR_A, "nein")
    monkeypatch.setattr(decisions, "_checkpoint", lambda _name: None)
    first = decision(doc, "p_draft")
    assert first is not None
    retry = accept(doc, "p_draft", DR_B, "retry", sources=sources) if op == "accept" \
        else reject(doc, "p_draft", DR_B, "retry")
    assert not retry.new and retry.record == first.record and retry.actor == "dr_a"
    assert proposals(doc) == []                                   # closed by recovery
    assert len(proposals(doc, include_closed=True)) == 1


def test_crash_before_the_record_leaves_nothing_decided(env, monkeypatch):
    doc, sources, _, rev = env
    propose(doc, draft(env), sources)
    monkeypatch.setattr(decisions, "apply", lambda *_a, **_k: (_ for _ in ()).throw(Crash("apply")))
    with pytest.raises(Crash):
        accept(doc, "p_draft", DR_A, "ok", sources=sources)
    monkeypatch.undo()
    assert doc.ref(MAIN) == rev and decision(doc, "p_draft") is None
    assert accept(doc, "p_draft", DR_A, "ok", sources=sources).new


# ---------------------------------------------------------------- racing processes

RACER = """
    import json, sys, time
    from pathlib import Path
    from satzbau import decisions
    from satzbau.model import Actor
    from satzbau.store import Document, SourceStore
    path, sources, pid, mode, who = sys.argv[1:6]
    doc = Document(path)
    go = Path(path) / "go"
    while not go.exists():
        time.sleep(0.001)
    actor = Actor(id=who, kind="human")
    try:
        if mode == "accept":
            d = decisions.accept(doc, pid, actor, "race", sources=SourceStore(sources))
        else:
            d = decisions.reject(doc, pid, actor, "race")
        print(json.dumps({"decision": d.decision, "record": d.record, "new": d.new, "actor": d.actor}))
    except decisions.ProposalStale:
        print(json.dumps({"decision": "stale", "new": False}))
"""


def _race(doc, sources, jobs):
    procs = [subprocess.Popen([sys.executable, "-c", textwrap.dedent(RACER), str(doc.path), str(sources.root),
                               pid, mode, f"dr_{n}"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for n, (pid, mode) in enumerate(jobs)]
    time.sleep(0.5)
    (doc.path / "go").touch()
    out = []
    for p in procs:
        o, e = p.communicate(timeout=60)
        assert p.returncode == 0, e
        out.append(json.loads(o))
    return out


def test_racing_accepts_and_rejects_give_one_decision(env):
    doc, sources, _, _ = env
    propose(doc, draft(env), sources)
    results = _race(doc, sources, [("p_draft", "accept")] * 6 + [("p_draft", "reject")] * 6)
    assert sum(r["new"] for r in results) == 1
    final = decision(doc, "p_draft")
    assert all(r["decision"] == final.decision and r["record"] == final.record for r in results)
    accepting = [c for c in doc.log(MAIN) if doc.trailers(c).get("Satzbau-Accepts") == "p_draft"]
    assert len(accepting) == (1 if final.decision == "accepted" else 0)
    assert proposals(doc) == []


def test_racing_accepts_of_two_proposals_on_one_base(env):
    doc, sources, _, rev = env
    propose(doc, draft(env, pid="p_one", attempt=1), sources)
    propose(doc, draft(env, pid="p_two", attempt=2, text="Erstmobilisation am 1. postoperativen Tag, gut."),
            sources)
    results = _race(doc, sources, [("p_one", "accept"), ("p_two", "accept")] * 4)
    states = {decision(doc, "p_one").decision, decision(doc, "p_two").decision}
    assert states == {"accepted", "stale"}
    assert len(doc.log(MAIN)) == len(doc.log(rev)) + 1          # exactly one accepting commit
    assert sum(r["new"] for r in results if r["decision"] == "accepted") == 1


def test_documents_created_alike_have_different_repository_ids(tmp_path):
    """Commits are content-addressed: without the random id two documents
    created alike in the same second would share their first commit."""
    a = create(tmp_path / "a.git", "doc_01", "Entlassbrief", DR_A, when=0)
    b = create(tmp_path / "b.git", "doc_01", "Entlassbrief", DR_A, when=0)
    assert decisions.repository_id(a) != decisions.repository_id(b)
    assert a.ref(MAIN) != b.ref(MAIN)


def test_a_used_patch_id_with_other_content_is_refused(env):
    """Second external review: a reused patch id returned the earlier result
    silently. A retry (the same patch) still returns it; another patch under
    the same id is refused - for direct edits and for proposals."""
    doc, sources, _, rev = env
    p = mk("p_title", rev, [{"op": "add_block", "block": "b_dx", "key": "diagnosis"}])
    r1 = commit(doc, p)
    assert commit(doc, p) == r1
    with pytest.raises(DecisionError, match="another patch"):
        commit(doc, mk("p_title", rev, [{"op": "add_block", "block": "b_other", "key": "other"}]))
    first = propose(doc, draft(env), sources)
    assert propose(doc, draft(env), sources).commit == first.commit
    changed = draft(env, text="Erstmobilisation am 1. postoperativen Tag, gut.")
    with pytest.raises(DecisionError, match="another patch"):
        propose(doc, changed, sources)
    accept(doc, "p_draft", DR_A, "ok", sources=sources)
    with pytest.raises(DecisionError, match="another patch"):
        propose(doc, changed, sources)                     # also once it is accepted
