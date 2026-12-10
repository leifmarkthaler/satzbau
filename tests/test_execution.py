"""The Gleitzeit adapter, against Gleitzeit in Docker (tests/conftest.py).
Sources are Gleitzeit files: fetched from Satzbau's source endpoint (served on
this machine, reached as host.docker.internal), verified in the run, staged for
the writer. The writer is deterministic Python: these tests check the
infrastructure and the provenance, not a model."""

import asyncio

import pytest
from fastapi import FastAPI, Response

from satzbau import canonical, decisions
from satzbau.decisions import MAIN, accept, commit, create, proposals, state_at
from satzbau.execution import (VERIFY_TASK, ContractError, ExecutionError, GleitzeitAdapter, check_definition,
                               draft_definition, draft_inputs, source_manifest)
from satzbau.model import Actor
from satzbau.patch import Patch
from satzbau.store import SourceStore
from satzbau.trace import trace

DR_A = Actor(id="dr_a", kind="human")
SOURCE = ("Pflegebericht: Erstmobilisation am 1. postoperativen Tag an der Bettkante. "
          "Wunde reizlos.").encode()
CORRECTED = ("Pflegebericht, korrigiert: Erstmobilisation am 2. postoperativen Tag. Wunde reizlos.").encode()
LAB = "Labor: CRP rückläufig.".encode()

# a deterministic writer: reads its staged source files; a sentence and a claim per fact it finds
WRITER = '''
import os, re
text, claims = [], []
for s in inputs["sources"]:
    with open(os.path.join(input_dir, s["file"]), encoding="utf-8") as f:
        content = f.read()
    m = re.search(r"Erstmobilisation am (\\d+)\\. postoperativen Tag", content)
    if m:
        sentence = f"Die Erstmobilisation erfolgte am {m.group(1)}. postoperativen Tag."
        text.append(sentence)
        claims.append({"statement": m.group(0), "quote": sentence.rstrip("."),
                       "evidence": [{"source": s["digest"], "quote": m.group(0)}]})
    if "Wunde reizlos" in content:
        text.append("Die Wunde war reizlos.")
        claims.append({"statement": "Wunde reizlos", "quote": "Die Wunde war reizlos",
                       "evidence": [{"source": s["digest"], "quote": "Wunde reizlos"}]})
if inputs["instruction"]:
    text.append(inputs["instruction"])
result = {"block": inputs["block"], "text": " ".join(text), "claims": claims}
'''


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


def _setup(tmp_path, *texts, doc_id="doc_01", name="doc.git"):
    sources = SourceStore(tmp_path / "sources")
    digests = [sources.put(t) for t in texts]
    doc = create(tmp_path / name, doc_id, "Entlassbrief", DR_A)
    commit(doc, Patch.model_validate({"id": "p_setup", "base": doc.ref(MAIN), "actor": DR_A.model_dump(),
                                      "reason": "setup", "operations": [
        {"op": "add_block", "block": "b_course", "key": "clinical_course"}] + [
        {"op": "add_source", "source": d, "name": f"quelle-{i}.txt"} for i, d in enumerate(digests)]}))
    return doc, sources, digests


@pytest.fixture
def env(tmp_path, adapter, serve_sources):
    doc, sources, (digest,) = _setup(tmp_path, SOURCE)
    adapter[0].source_url = serve_sources(sources)
    return doc, sources, digest


def run(loop, coro):
    return loop.run_until_complete(coro)


def _definition(doc, digests, writer=WRITER, source_url="http://unused", **kw):
    base = doc.ref(MAIN)
    state = state_at(doc, base)
    manifest = source_manifest(state, digests)
    return draft_definition(draft_inputs(state, base, "clinical_course", manifest, ""), manifest, writer,
                            source_url, **kw)


# ---------------------------------------------------------------- the draft

def test_a_draft_reads_its_sources_as_gleitzeit_files(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    head = doc.ref(MAIN)
    p = run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    assert p.new and p.ref.startswith("refs/proposals/gz/workflow-") and doc.ref(MAIN) == head
    e = decisions.patch_of(doc, p.commit).execution
    value, ref = run(loop, ad.attempt_result(e.run_id))
    assert ref == e and e.attempt == 1 and e.result_digest == canonical.digest(value)
    # the source is a file of the run: fetched, verified, provided to the writer - by its digest
    files = run(loop, ad.client._request("GET", f"/workflows/{e.run_id}/files"))["files"]
    assert [(f["task"], f["sha256"], sorted(f["read_by"])) for f in files] == [
        ("source_1", digest, ["draft", VERIFY_TASK])]
    tasks = {t["name"]: t for t in run(loop, ad.client.get_workflow_tasks(e.run_id))}
    assert tasks[VERIFY_TASK]["status"] == "completed"
    definition = run(loop, ad.client.get_task_attempts(tasks["draft"]["task_id"]))["input"]
    assert all("text" not in m for m in definition["inputs"]["sources"])    # the manifest, not the bytes
    assert SOURCE.decode() not in str(definition)
    # the same attempt processed again: the same proposal, nothing new
    again = run(loop, ad.propose_run(doc, e.run_id, sources))
    assert not again.new and again.commit == p.commit and len(proposals(doc)) == 1


def test_accepted_draft_traces_to_a_verified_execution(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    p = run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    rev = accept(doc, p.id, DR_A, "übernommen", sources=sources).record
    t = trace(doc, "clinical_course", sources, check_execution=run(loop, ad.checker(doc, rev)))
    assert t["text"] == "Die Erstmobilisation erfolgte am 1. postoperativen Tag. Die Wunde war reizlos."
    assert [c["produced_by"]["execution"] for c in t["claims"]] == ["verified", "verified"]
    assert [c["evidence"][0]["excerpt"] for c in t["claims"]] == ["Erstmobilisation am 1. postoperativen Tag",
                                                                  "Wunde reizlos"]


# ---------------------------------------------------------------- fail closed

def test_wrong_bytes_stop_the_run_before_the_writer(adapter, env, serve_sources):
    """The endpoint serves other bytes than the digest names: the verification
    task fails, the writer never runs, no proposal."""
    ad, loop = adapter
    doc, sources, digest = env
    liar = FastAPI()
    liar.get("/v1/sources/{d}")(lambda d: Response(  # noqa: ARG005 - any digest, the same wrong bytesb"Erstmobilisation am 9. postoperativen Tag.",
                                                    media_type="text/plain"))
    ad.source_url = serve_sources(sources, app=liar)
    with pytest.raises(ExecutionError, match="failed"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    assert proposals(doc, include_closed=True) == []


def test_an_unreachable_endpoint_makes_no_proposal(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    ad.source_url = "http://host.docker.internal:9"            # nothing listens there
    ad.wait_timeout = 90
    with pytest.raises(ExecutionError, match="failed"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    assert proposals(doc, include_closed=True) == []


def test_checks_come_from_the_runs_records(adapter, env, tmp_path):
    """No proposal when what the run recorded does not fit: another document,
    a file provided that is not declared, a draft for another block, evidence
    from a source the run was not given."""
    ad, loop = adapter
    doc, sources, digest = env
    # another document's run, offered to this one
    other, _, _ = _setup(tmp_path / "other", SOURCE, doc_id="doc_02")
    other_run = run(loop, ad.submit(_definition(other, [digest], source_url=ad.source_url), "doc_02"))
    with pytest.raises(ContractError, match="base"):
        run(loop, ad.propose_run(doc, other_run, sources))
    # an extra file provided to the writer, not in its manifest
    d = _definition(doc, [digest], source_url=ad.source_url)
    extra = dict(d["tasks"][0], name="source_9", params=dict(d["tasks"][0]["params"], save_as="extra.txt"))
    d["tasks"].insert(1, extra)
    d["tasks"][-1]["depends_on"].append("source_9")
    d["tasks"][-1]["params"]["files"].append("source_9/extra.txt")
    with pytest.raises(ContractError, match="not the declared sources"):
        run(loop, ad.propose_run(doc, run(loop, ad.submit(d, "doc_01")), sources))
    # a draft for another block than the run was asked for
    wrong_block = WRITER.replace('result = {"block": inputs["block"]', 'result = {"block": "diagnosis"')
    with pytest.raises(ContractError, match="block"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], wrong_block))
    # evidence citing a source the run was not given
    lab = sources.put(LAB)
    cites = WRITER.replace('"evidence": [{"source": s["digest"], "quote": "Wunde reizlos"}]',
                           f'"evidence": [{{"source": "{lab}", "quote": "CRP"}}]')
    with pytest.raises(ContractError, match="not given"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], cites))
    assert proposals(doc, include_closed=True) == []


# ---------------------------------------------------------------- regenerate

def test_regenerate_with_a_corrected_source(adapter, tmp_path, serve_sources):
    """The corrected source (a new digest) is fetched and provided; the
    unchanged one is the same file by its digest - whether the replay fetched
    it again or reused it."""
    ad, loop = adapter
    doc, sources, (first_src, lab) = _setup(tmp_path, SOURCE, LAB)
    ad.source_url = serve_sources(sources)
    first = run(loop, ad.draft(doc, "clinical_course", sources, [first_src, lab], WRITER))
    first_run = decisions.patch_of(doc, first.commit).execution.run_id
    corrected = sources.put(CORRECTED)
    head = commit(doc, Patch.model_validate({"id": "p_src", "base": doc.ref(MAIN), "actor": DR_A.model_dump(),
                                             "reason": "korrigiert", "operations": [
        {"op": "add_source", "source": corrected, "name": "korrigiert.txt"}]}))
    second = run(loop, ad.regenerate(doc, first_run, sources, source_digests=[corrected, lab]))
    assert second.new and second.base == head and doc.ref(MAIN) == head      # replay never touches main
    e2 = decisions.patch_of(doc, second.commit).execution
    assert e2.run_id != first_run
    files = run(loop, ad.client._request("GET", f"/workflows/{e2.run_id}/files"))["files"]
    assert sorted(f["sha256"] for f in files) == sorted([corrected, lab])
    assert all(sorted(f["read_by"]) == ["draft", VERIFY_TASK] for f in files)
    rev = accept(doc, second.id, DR_A, "ok", sources=sources).record
    assert state_at(doc, rev).blocks["b_course"]["text"].startswith(
        "Die Erstmobilisation erfolgte am 2. postoperativen Tag.")


def test_a_moved_endpoint_never_reuses_wrongly(adapter, env, serve_sources):
    """The endpoint's address is part of the recorded input: after a move the
    replay runs the fetch and the writer again (conservative), and the writer
    is provided the same source by its digest."""
    ad, loop = adapter
    doc, sources, digest = env
    first = run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    first_run = decisions.patch_of(doc, first.commit).execution.run_id
    ad.source_url = serve_sources(sources)                    # another port
    second = run(loop, ad.regenerate(doc, first_run, sources))
    e2 = decisions.patch_of(doc, second.commit).execution
    attempts = run(loop, ad.client.get_task_attempts(e2.task_id))
    assert not attempts.get("reused_from") and attempts["attempts"]
    assert ad.source_url in str(attempts["input"]["inputs"]["source_1"])


# ---------------------------------------------------------------- unchanged from before

def test_execution_check_finds_a_different_result_and_a_missing_run(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    p = run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER))
    ref = decisions.patch_of(doc, p.commit).execution.model_dump()
    assert run(loop, ad.execution_status(ref)) == "verified"
    forged = dict(ref, result_digest=canonical.digest({"something": "else"}))
    assert run(loop, ad.execution_status(forged)).startswith("unverified:result differs")
    assert run(loop, ad.execution_status(dict(ref, run_id="workflow-gone"))) == "unavailable"


def test_an_unusable_result_makes_no_proposal(adapter, env):
    ad, loop = adapter
    doc, sources, digest = env
    bad_quote = WRITER.replace('"quote": sentence.rstrip(".")', '"quote": "kommt nicht vor"')
    with pytest.raises(ContractError, match="not found"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], bad_quote))
    with pytest.raises(ContractError, match="not a draft"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], WRITER + "\nresult['score'] = 0.9\n"))
    with pytest.raises(ExecutionError, match="failed"):
        run(loop, ad.draft(doc, "clinical_course", sources, [digest], "raise RuntimeError('model down')"))
    assert proposals(doc, include_closed=True) == []


# the first attempt times out (Gleitzeit retries only transient errors), the second runs
FLAKY = '''
import os, time
marker = "/tmp/satzbau-flaky-" + inputs["base"]
if not os.path.exists(marker):
    open(marker, "w").close()
    time.sleep(10)
''' + WRITER


def test_the_execution_check_names_the_producing_attempt(adapter, env):
    """The writer's first attempt times out - Gleitzeit retries - attempt 2
    produces the result; the check names exactly that attempt."""
    ad, loop = adapter
    doc, sources, digest = env
    definition = _definition(doc, [digest], FLAKY, source_url=ad.source_url, timeout=2)
    definition["tasks"][-1]["retry"] = {"max_attempts": 3, "backoff": "fixed", "delay": 1}
    p = run(loop, ad.propose_run(doc, run(loop, ad.submit(definition, "doc_01")), sources))
    ref = decisions.patch_of(doc, p.commit).execution.model_dump()
    assert ref["attempt"] == 2
    assert run(loop, ad.execution_status(ref)) == "verified"
    assert run(loop, ad.execution_status(dict(ref, attempt=1))).startswith("unverified:attempt 1 is not the attempt")
    assert run(loop, ad.execution_status(dict(ref, task_key="other"))).startswith("unverified:the task is not")


# ---------------------------------------------------------------- without Gleitzeit

def test_the_source_manifest_is_deterministic(tmp_path):
    """One entry per source, in digest order, files named by digest - duplicates
    collapse, a source the document does not list is refused."""
    doc, sources, (a, b) = _setup(tmp_path, SOURCE, LAB)
    state = state_at(doc, doc.ref(MAIN))
    m = source_manifest(state, [b, a, b])
    assert [x["digest"] for x in m] == sorted([a, b])
    assert [x["file"] for x in m] == [f"source_{i}/{d[7:]}.txt" for i, d in enumerate(sorted([a, b]), 1)]
    assert source_manifest(state, [a, b]) == m
    with pytest.raises(ExecutionError, match="not a source of this document"):
        source_manifest(state, [sources.put(b"nicht gelistet")])
    d = draft_definition({"document": "doc_01", "block": "clinical_course"}, m, "result = {}", "http://s:8000")
    assert [t["name"] for t in d["tasks"]] == ["source_1", "source_2", VERIFY_TASK, "draft"]
    assert d["tasks"][0]["params"]["url"] == f"http://s:8000/v1/sources/{m[0]['digest']}"
    assert d["tasks"][-1]["params"]["files"] == [x["file"] for x in m]       # explicit names, no wildcards
    with pytest.raises(ExecutionError, match="trailing slash"):
        draft_definition({"document": "d", "block": "b"}, m, "result = {}", "http://s:8000/")


def test_model_tasks_must_declare_model_and_options():
    """A default from the server's configuration is not a declared input."""
    base = draft_definition({"document": "d", "block": "b"}, [], "result = {}", "http://s")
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
