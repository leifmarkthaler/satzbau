"""Step 6 - the Gleitzeit adapter, against a running `gleitzeit serve`
(tests/conftest.py starts one of its own). The writer is deterministic Python:
these tests check the infrastructure and the provenance, not a model."""

import asyncio

import pytest

from satzbau import canonical, decisions
from satzbau.decisions import MAIN, accept, commit, create, proposals, state_at
from satzbau.execution import (ContractError, ExecutionError, GleitzeitAdapter, check_definition,
                               draft_definition, draft_inputs)
from satzbau.model import Actor
from satzbau.patch import Patch
from satzbau.store import SourceStore
from satzbau.trace import trace

DR_A = Actor(id="dr_a", kind="human")
SOURCE = ("Pflegebericht: Erstmobilisation am 1. postoperativen Tag an der Bettkante. "
          "Wunde reizlos.").encode()

# a deterministic writer: one sentence and one claim per fact found in the sources
WRITER = '''
facts = [("Erstmobilisation am 1. postoperativen Tag", "Die Erstmobilisation erfolgte am 1. postoperativen Tag."),
         ("Wunde reizlos", "Die Wunde war reizlos.")]
text, claims = [], []
for fact, sentence in facts:
    for s in inputs["sources"]:
        if fact in s["text"]:
            text.append(sentence)
            claims.append({"statement": fact, "quote": sentence.rstrip("."),
                           "evidence": [{"source": s["digest"], "quote": fact}]})
            break
if inputs["instruction"]:
    text.append(inputs["instruction"])
result = {"block": inputs["block"], "text": " ".join(text), "claims": claims}
'''


@pytest.fixture
def adapter(gleitzeit_server):
    from gleitzeit.client import GleitzeitClient
    url, token = gleitzeit_server

    async def make():
        client = GleitzeitClient(url, api_key=token)
        await client.connect()
        return client
    loop = asyncio.new_event_loop()
    client = loop.run_until_complete(make())
    yield GleitzeitAdapter(client, labels=("satzbau", "test"), wait_timeout=120), loop
    loop.run_until_complete(client.close())
    loop.close()


@pytest.fixture
def env(tmp_path):
    sources = SourceStore(tmp_path / "sources")
    digest = sources.put(SOURCE)
    doc = create(tmp_path / "doc.git", "doc_01", "Entlassbrief", DR_A)
    commit(doc, Patch.model_validate({"id": "p_setup", "base": doc.ref(MAIN), "actor": DR_A.model_dump(),
                                      "reason": "setup", "operations": [
        {"op": "add_block", "block": "b_course", "key": "clinical_course"},
        {"op": "add_source", "source": digest, "name": "pflegebericht.txt"}]}))
    return doc, sources, digest


def test_a_draft_runs_in_gleitzeit_and_becomes_one_proposal(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    head = doc.ref(MAIN)
    p = loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    assert p.new and p.ref.startswith("refs/proposals/gz/workflow-") and doc.ref(MAIN) == head
    patch = decisions.patch_of(doc, p.commit)
    e = patch.execution
    value, ref = loop.run_until_complete(ad.attempt_result(e.run_id))
    assert ref == e and e.attempt == 1 and e.result_digest == canonical.digest(value)
    # the same attempt processed again: the same proposal, nothing new
    again = loop.run_until_complete(ad.propose_run(doc, e.run_id, head, sources, {digest: "pflegebericht.txt"}))
    assert not again.new and again.commit == p.commit and len(proposals(doc)) == 1


def test_accepted_draft_traces_to_a_verified_execution(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    p = loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    rev = accept(doc, p.id, DR_A, "übernommen", sources=sources).record
    check = loop.run_until_complete(ad.checker(doc, rev))
    t = trace(doc, "clinical_course", sources, check_execution=check)
    assert t["text"] == "Die Erstmobilisation erfolgte am 1. postoperativen Tag. Die Wunde war reizlos."
    assert [c["produced_by"]["execution"] for c in t["claims"]] == ["verified", "verified"]
    assert [c["evidence"][0]["excerpt"] for c in t["claims"]] == ["Erstmobilisation am 1. postoperativen Tag",
                                                                  "Wunde reizlos"]
    assert "executions not checked" not in t["incomplete"]
    assert not any(i.startswith("execution ") for i in t["incomplete"])


def test_execution_check_finds_a_different_result_and_a_missing_run(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    p = loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    ref = decisions.patch_of(doc, p.commit).execution.model_dump()
    assert loop.run_until_complete(ad.execution_status(ref)) == "verified"
    forged = dict(ref, result_digest=canonical.digest({"something": "else"}))
    assert loop.run_until_complete(ad.execution_status(forged)).startswith("unverified:result differs")
    assert loop.run_until_complete(ad.execution_status(dict(ref, run_id="workflow-gone"))) == "unavailable"


def test_regenerate_replays_against_the_new_head(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    first = loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    run = decisions.patch_of(doc, first.commit).execution.run_id
    # a person edits the document meanwhile: the draft is now on an old base
    commit(doc, Patch.model_validate({"id": "p_edit", "base": doc.ref(MAIN), "actor": DR_A.model_dump(),
                                      "reason": "Diagnose", "operations": [
        {"op": "add_block", "block": "b_dx", "key": "diagnosis", "text": "Spinalkanalstenose L4/5."}]}))
    with pytest.raises(decisions.ProposalStale):
        accept(doc, first.id, DR_A, "zu spät", sources=sources)
    head = doc.ref(MAIN)
    second = loop.run_until_complete(ad.regenerate(doc, run, sources, instruction="Entlassung nach Hause."))
    assert second.new and second.base == head and doc.ref(MAIN) == head     # replay never touches main
    e2 = decisions.patch_of(doc, second.commit).execution
    assert e2.run_id != run
    replay_tasks = loop.run_until_complete(ad.client.get_workflow_tasks(e2.run_id))
    assert replay_tasks[0]["status"] == "completed"
    rev = accept(doc, second.id, DR_A, "ok", sources=sources).record
    assert state_at(doc, rev).blocks["b_course"]["text"].endswith("Entlassung nach Hause.")


def test_an_unusable_result_makes_no_proposal(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    bad_quote = WRITER.replace('"quote": sentence.rstrip(".")', '"quote": "kommt nicht vor"')
    with pytest.raises(ContractError, match="not found"):
        loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], bad_quote))
    extra = WRITER + "\nresult['score'] = 0.9\n"
    with pytest.raises(ContractError, match="not a draft"):
        loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], extra))
    failing = "raise RuntimeError('model down')"
    with pytest.raises(ExecutionError, match="failed"):
        loop.run_until_complete(ad.draft(doc, "clinical_course", sources, [digest], failing))
    assert proposals(doc, include_closed=True) == []


def test_model_tasks_must_declare_model_and_options():
    """A default from the server's configuration is not a declared input."""
    base = draft_definition({"document": "d", "block": "b"}, "result = {}")
    check_definition(base)
    llm = {"name": "write", "type": "ollama", "params": {"prompt": "..."}}
    for params, message in [({"prompt": "..."}, "model"),
                            ({"prompt": "...", "model": "qwen3.5:4b"}, "options")]:
        with pytest.raises(ExecutionError, match=message):
            check_definition(dict(base, tasks=base["tasks"] + [dict(llm, params=params)]))
    check_definition(dict(base, tasks=base["tasks"] + [dict(llm, params={
        "prompt": "...", "model": "qwen3.5:4b", "options": {"temperature": 0, "seed": 1}})]))
    with pytest.raises(ExecutionError, match="no task"):
        check_definition({"name": "x", "tasks": [{"name": "other", "type": "python"}]})


# the first attempt times out (Gleitzeit retries only transient errors), the second runs
FLAKY = '''
import os, time
marker = "/tmp/satzbau-flaky-" + inputs["base"]
if not os.path.exists(marker):
    open(marker, "w").close()
    time.sleep(10)
''' + WRITER


def test_the_execution_check_names_the_producing_attempt(adapter, env):
    """Second external review: the check did not compare the recorded attempt
    with the one that produced the result. The writer fails once - Gleitzeit
    retries - attempt 2 produces the result."""
    ad, loop = adapter
    doc, sources, digest = env
    base = doc.ref(MAIN)
    state = state_at(doc, base)
    inputs = draft_inputs(state, base, "clinical_course", {digest: SOURCE.decode()}, "")
    definition = draft_definition(inputs, FLAKY, timeout=2)
    definition["tasks"][0]["retry"] = {"max_attempts": 3, "backoff": "fixed", "delay": 1}
    run = loop.run_until_complete(ad.submit(definition, "doc_01"))
    p = loop.run_until_complete(ad.propose_run(doc, run, base, sources, {digest: "pflegebericht.txt"}))
    ref = decisions.patch_of(doc, p.commit).execution.model_dump()
    assert ref["attempt"] == 2
    assert loop.run_until_complete(ad.execution_status(ref)) == "verified"
    assert loop.run_until_complete(ad.execution_status(dict(ref, attempt=1))).startswith(
        "unverified:attempt 1 is not the attempt")
    assert loop.run_until_complete(ad.execution_status(dict(ref, task_key="other"))).startswith(
        "unverified:the task is not")
