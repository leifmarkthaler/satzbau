"""The Gleitzeit adapter: agent work runs as Gleitzeit runs.

Satzbau uses Gleitzeit through its public client only (D1) - submit, wait,
read tasks / attempts / results, replay, history with the seal check. Nothing
here re-implements what Gleitzeit records.

**A draft** is a run whose result task returns the contract below. Its
**sources are Gleitzeit files**: one `http` task per source fetches it from
Satzbau's source endpoint by digest (`<source_url>/v1/sources/sha256:<hex>`,
`save_as: <hex><ext>`), Gleitzeit stores it by its SHA-256; a verification
task checks every staged file's SHA-256 against its digest and fails the run
before the writer starts if one differs; the writer gets the files staged by
explicit name (`files:`). Its other inputs are declared in the definition: the
base revision, the block's current text, the claims, the instruction and the
source manifest (digest, name, media type, file) - not the sources' bytes.

**Before a proposal**, Satzbau checks the run's records, not the caller's
arguments: the producing attempt's recorded inputs (document, base, block,
source manifest); the files staged for the writer (`input_files`) are exactly
the manifest's, each with its digest; the verification task completed with
the manifest; every source is the document's and in Satzbau's store; every
evidence quote names one of them. Vocabulary: a source is *declared* (in the
manifest), *retrieved* (fetched), *verified* (bytes match), *provided* (staged
for the writer) - `input_files` says provided, not that code read or
understood it; *cited* (evidence) and *reviewed* (a person) are later steps.

**A proposal** is built from one completed attempt: its `ExecutionRef` names
run, task and attempt and the digest of the value Satzbau consumed (Gleitzeit's
own value digest, D14). Ids are derived from that attempt, so processing the
same attempt again gives the same patch and therefore the same proposal.
Quotes are located in the text and sources by Satzbau - never offsets from a
model (D11).

**Regenerating** is Gleitzeit's replay: the original run replayed with the
definition rebuilt against the current head - a linked new run, `main`
untouched until a person accepts.

**Declared inputs.** Everything that shapes a result is stated in the
definition: a model task names its `model` and its sampling options instead
of taking a default from the server's configuration - a default set elsewhere
is not part of what the run declares (`check_definition`).

**The execution check** for a trace asks Gleitzeit: the run's seal verifies
(`get_workflow_history(verify=True)` -> `evidence.verified`) and the task's
result re-read now has the recorded digest. It never relies on Gleitzeit's
verify alone: the digest comparison is Satzbau's.
"""

import asyncio
import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import canonical, decisions
from .decisions import MAIN, Proposal, state_at
from .model import DocState, ExecutionRef, is_digest, text_hash
from .patch import Patch, PatchError, apply
from .store import Document, SourceStore

RESULT_TASK = "draft"
MODEL_TYPES = {"ollama", "llm", "openai", "vllm"}
MODEL_OPTIONS = {"ollama": "options", "llm": "options"}           # where the sampling settings go


class ExecutionError(Exception):
    pass


class ContractError(ExecutionError):
    """The run's result is not a usable draft."""


# ------------------------------------------------------------------ the result contract

class EvidenceOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    quote: str = Field(min_length=1)
    relation: str = Field(default="supports", pattern="^(supports|contradicts)$")


class ClaimOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(min_length=1)
    qualifiers: Dict[str, Any] = {}
    quote: str = Field(min_length=1)        # where the text expresses it - located by Satzbau
    evidence: List[EvidenceOut] = []


class Draft(BaseModel):
    """What a draft run's result task returns."""
    model_config = ConfigDict(extra="forbid")
    block: str
    text: str
    claims: List[ClaimOut] = []


# ------------------------------------------------------------------ definitions

def check_definition(definition: Mapping[str, Any], result_task: str = RESULT_TASK) -> None:
    """Refuse a definition Satzbau cannot trust: no result task, or a model task
    whose model or sampling options come from Gleitzeit's configuration
    instead of the definition."""
    tasks = definition.get("tasks") or []
    if not any(t.get("name") == result_task for t in tasks):
        raise ExecutionError(f"the definition has no task {result_task!r}")
    for t in tasks:
        kind = (t.get("type") or "python").lower()
        if kind in MODEL_TYPES:
            params = t.get("params") or {}
            if not params.get("model"):
                raise ExecutionError(f"task {t.get('name')!r}: state `model` - a default from the "
                                     "configuration is not a declared input")
            opt = MODEL_OPTIONS.get(kind)
            if opt and not isinstance(params.get(opt), dict):
                raise ExecutionError(f"task {t.get('name')!r}: state `{opt}` (temperature, seed, ...)")


EXTENSIONS = {"text/plain": ".txt", "text/markdown": ".md", "application/json": ".json",
              "application/pdf": ".pdf", "image/png": ".png", "image/jpeg": ".jpg"}
VERIFY_TASK = "verify_sources"
VERIFY_CODE = """
import hashlib, os
for file, digest in sorted(inputs["expected"].items()):
    with open(os.path.join(input_dir, file), "rb") as f:
        got = "sha256:" + hashlib.sha256(f.read()).hexdigest()
    if got != digest:
        raise ValueError(f"{file}: its bytes are {got}, not {digest}")
result = inputs["expected"]
"""


def source_manifest(state: DocState, digests: List[str]) -> List[Dict[str, Any]]:
    """One entry per unique source, in digest order - the task that fetches it
    and the file it becomes: `{digest, name, media_type, task, file}`. Every
    source must be the document's (listed in its sources)."""
    out = []
    for i, d in enumerate(sorted(set(digests)), 1):
        if not is_digest(d) or d not in state.sources:
            raise ExecutionError(f"{d!r} is not a source of this document (add_source first)")
        meta = state.sources[d]
        media = meta.get("media_type") or "application/octet-stream"
        task = f"source_{i}"
        out.append({"digest": d, "name": meta.get("name") or "", "media_type": media, "task": task,
                    "file": f"{task}/{d[len('sha256:'):]}{EXTENSIONS.get(media, '.bin')}"})
    return out


def draft_inputs(state: DocState, base: str, block_key: str, manifest: List[Dict[str, Any]],
                 instruction: str) -> Dict[str, Any]:
    """The declared inputs of a draft - the source manifest, not the sources' bytes."""
    block_id = state.block_by_key(block_key)
    if block_id is None:
        raise ExecutionError(f"no block {block_key!r}")
    claims = [{"claim": cl, "version": f"{cl}/v{len(c['versions'])}", "statement": c["versions"][-1]["statement"],
               "qualifiers": c["versions"][-1]["qualifiers"]}
              for cl, c in sorted(state.claims.items()) if not c["withdrawn"]]
    return {"document": state.document["id"], "base": base, "block": block_key,
            "current_text": state.blocks[block_id]["text"], "claims": claims, "instruction": instruction,
            "sources": [{k: m[k] for k in ("digest", "name", "media_type", "file")} for m in manifest]}


def draft_definition(inputs: Dict[str, Any], manifest: List[Dict[str, Any]], writer_code: str, source_url: str,
                     name: str = "satzbau-draft", timeout: int = 120) -> Dict[str, Any]:
    """Fetch each source (a Gleitzeit file), verify the staged bytes, then the
    writer (Python: `inputs` and the staged files -> `result`, the contract)."""
    if not source_url or source_url.endswith("/"):
        raise ExecutionError(f"source_url is the endpoint's base, without a trailing slash: {source_url!r}")
    fetch = [m["task"] for m in manifest]
    files = [m["file"] for m in manifest]
    tasks: List[Dict[str, Any]] = [
        {"name": m["task"], "type": "http",
         "params": {"url": f"{source_url}/v1/sources/{m['digest']}", "save_as": m["file"].split("/", 1)[1]}}
        for m in manifest]
    if manifest:
        tasks.append({"name": VERIFY_TASK, "type": "python", "depends_on": list(fetch), "timeout": 60,
                      "params": {"files": list(files), "inputs": {"expected": {m["file"]: m["digest"] for m in manifest}},
                                 "code": VERIFY_CODE}})
    writer: Dict[str, Any] = {"name": RESULT_TASK, "type": "python", "timeout": timeout,
                              "params": {"inputs": inputs, "code": writer_code}}
    if manifest:
        writer["depends_on"] = [VERIFY_TASK] + list(fetch)
        writer["params"]["files"] = list(files)              # each task its own list
    tasks.append(writer)
    return {"name": name, "description": f"Satzbau draft of {inputs['document']}/{inputs['block']}", "tasks": tasks}


# ------------------------------------------------------------------ result -> patch

def _id(kind: str, seed: str, *parts: Any) -> str:
    h = hashlib.sha256("/".join([seed, *map(str, parts)]).encode()).hexdigest()[:12]
    return {"patch": "p_", "claim": "cl_", "evidence": "ev_", "binding": "bd_"}[kind] + h


def to_patch(state: DocState, base: str, draft: Draft, execution: ExecutionRef,
             source_names: Mapping[str, str], actor_id: str, reason: str) -> Patch:
    """The patch of one attempt's draft. Deterministic in the attempt."""
    seed = f"{execution.run_id}/{execution.task_id}/{execution.attempt}"
    block_id = state.block_by_key(draft.block)
    if block_id is None:
        raise ContractError(f"the draft is for block {draft.block!r}, which the document does not have")
    ops: List[Dict[str, Any]] = []
    for digest in sorted({e.source for c in draft.claims for e in c.evidence}):
        if digest not in source_names:
            raise ContractError(f"evidence names source {digest}, which the run was not given")
        if digest not in state.sources:
            ops.append({"op": "add_source", "source": digest, "name": source_names[digest]})
    bindings = []
    for i, c in enumerate(draft.claims):
        existing = state.find_claim(c.statement, c.qualifiers)
        if existing:
            version = f"{existing}/v{state.latest(existing)}"
        else:
            claim = _id("claim", seed, i)
            ops.append({"op": "add_claim", "claim": claim, "statement": c.statement, "qualifiers": c.qualifiers})
            version = f"{claim}/v1"
        for j, e in enumerate(c.evidence):
            ops.append({"op": "add_evidence", "evidence": _id("evidence", seed, i, j), "claim_version": version,
                        "source": e.source, "quote": e.quote, "relation": e.relation})
        bindings.append({"binding": _id("binding", seed, i), "claim_version": version, "quote": c.quote})
    ops.append({"op": "set_text", "block": block_id, "text": draft.text,
                "expected_text_hash": text_hash(state.blocks[block_id]["text"]), "bindings": bindings})
    return Patch.model_validate({"id": _id("patch", seed), "base": base,
                                 "actor": {"id": actor_id, "kind": "agent"}, "reason": reason,
                                 "execution": execution.model_dump(), "operations": ops})


# ------------------------------------------------------------------ the adapter

class GleitzeitAdapter:
    """Satzbau's use of a Gleitzeit server (a `GleitzeitClient`, connected)."""

    def __init__(self, client, labels: Tuple[str, ...] = ("satzbau",), wait_timeout: float = 300,
                 source_url: Optional[str] = None):
        """`source_url`: Satzbau's source endpoint as Gleitzeit's workers reach
        it - stable per installation (it is part of the recorded inputs: a
        changed host or port makes a replay run again)."""
        self.client = client
        self.source_url = source_url
        self.labels = list(labels)
        self.wait_timeout = wait_timeout

    async def _finished(self, run_id: str) -> None:
        status = await self.client.wait_for_workflow(run_id, timeout=self.wait_timeout, poll_interval=0.5)
        if status.status != "completed":
            raise ExecutionError(f"run {run_id} ended {status.status}: {status.error}")

    async def _exists(self, run_id: str) -> bool:
        try:
            return bool(await self.client.get_workflow_tasks(run_id))
        except Exception:
            return False

    async def submit(self, definition: Dict[str, Any], document_id: str, run_id: Optional[str] = None,
                     result_task: str = RESULT_TASK) -> str:
        """Submit and wait. With `run_id`: idempotent - a run of that id that
        exists already (a retry, a concurrent caller) is waited for, not run again."""
        check_definition(definition, result_task)
        if not (run_id and await self._exists(run_id)):
            try:
                response = await self.client.submit_workflow(definition, workflow_id=run_id,
                                                             labels=self.labels + [document_id])
                run_id = response.workflow_id
            except Exception:
                if not (run_id and await self._exists(run_id)):     # not "taken meanwhile": a real error
                    raise
        assert run_id
        await self._finished(run_id)
        return run_id

    async def attempt_result(self, run_id: str, task_key: str = RESULT_TASK) -> Tuple[Any, ExecutionRef]:
        """The completed task's value and the reference to the attempt that
        produced it (a result a replay reused points to its original attempt)."""
        tasks = await self.client.get_workflow_tasks(run_id)
        task = next((t for t in tasks if t.get("name") == task_key), None)
        if task is None or task.get("status") != "completed":
            raise ExecutionError(f"run {run_id}: task {task_key!r} did not complete")
        attempts = await self.client.get_task_attempts(task["task_id"])
        if attempts.get("reused_from"):
            origin = attempts["reused_from"]
            origin_run = origin.get("workflow_id") if isinstance(origin, dict) else None
            if origin_run:
                return await self.attempt_result(origin_run, task_key)
        done = [a for a in attempts.get("attempts") or [] if a.get("status") == "completed"]
        if not done:
            raise ExecutionError(f"run {run_id}: task {task_key!r} has no completed attempt")
        value = await self.client.get_task_result(task["task_id"], run_id)
        ref = ExecutionRef(run_id=run_id, task_key=task_key, task_id=task["task_id"],
                           attempt=int(done[-1]["attempt"]), result_digest=canonical.digest(value))
        return value, ref

    async def _recorded_checks(self, doc: Document, ref: ExecutionRef, draft: "Draft",
                               sources: SourceStore) -> Tuple[str, Dict[str, str]]:
        """What the run recorded, checked before a proposal: the producing
        attempt's inputs (document, base, block, source manifest), the files
        staged for it (exactly the manifest's, by digest), the verification
        task, the sources in Satzbau's store. (base, {digest: name})."""
        run = ref.run_id
        attempts = await self.client.get_task_attempts(ref.task_id)
        recorded = ((attempts.get("input") or {}).get("inputs")) or {}
        base = recorded.get("base")
        if not isinstance(base, str) or base not in doc.log(MAIN):
            raise ContractError(f"run {run}: its recorded base {base!r} is not a revision of this document")
        state = state_at(doc, base)
        if recorded.get("document") != state.document["id"]:
            raise ContractError(f"run {run} drafted document {recorded.get('document')!r}, not {state.document['id']!r}")
        if recorded.get("block") != draft.block:
            raise ContractError(f"run {run} was asked for block {recorded.get('block')!r}, its draft is for {draft.block!r}")
        manifest = recorded.get("sources") or []
        expected = {m["file"]: m["digest"] for m in manifest}
        if len(expected) != len(manifest) or len({m["digest"] for m in manifest}) != len(manifest):
            raise ContractError(f"run {run}: its source manifest repeats a file or a source")
        tasks = {t.get("name"): t for t in await self.client.get_workflow_tasks(run)}
        staged = json.loads((tasks.get(ref.task_key) or {}).get("input_files") or "[]")
        provided = {f"{x['task']}/{x['name']}": x["sha256"] for x in staged}
        if provided != expected:
            raise ContractError(f"run {run}: the files provided to the writer {sorted(provided.items())} "
                                f"are not the declared sources {sorted(expected.items())}")
        if manifest:
            verify = tasks.get(VERIFY_TASK) or {}
            if verify.get("status") != "completed" or verify.get("result") != expected:
                raise ContractError(f"run {run}: the sources were not verified in the run")
        names = {}
        for m in manifest:
            if m["digest"] not in state.sources:
                raise ContractError(f"run {run}: source {m['digest']} is not a source of the document at its base")
            try:
                sources.get(m["digest"])                    # in Satzbau's store, bytes matching
            except Exception as e:
                raise ContractError(f"run {run}: source {m['digest']} is not available to Satzbau: {e}") from None
            names[m["digest"]] = m.get("name") or state.sources[m["digest"]].get("name", "")
        cited = {e.source for c in draft.claims for e in c.evidence}
        if not cited <= set(names):
            raise ContractError(f"run {run}: evidence cites sources it was not given: {sorted(cited - set(names))}")
        return base, names

    async def propose_run(self, doc: Document, run_id: str, sources: SourceStore,
                          actor_id: str = "satzbau-writer", reason: Optional[str] = None,
                          task_key: str = RESULT_TASK) -> Proposal:
        """The proposal of a finished run's draft - one per attempt. Its base,
        block and sources come from the run's records, checked first."""
        value, ref = await self.attempt_result(run_id, task_key)
        try:
            draft = Draft.model_validate(value)
        except ValidationError as e:
            raise ContractError(f"run {run_id}: the result is not a draft: {e}") from None
        base, names = await self._recorded_checks(doc, ref, draft, sources)
        state = state_at(doc, base)
        patch = to_patch(state, base, draft, ref, names, actor_id,
                         reason or f"Draft of {draft.block} (run {run_id})")
        try:
            apply(state, patch, lambda d: sources.get(d).decode("utf-8"))
        except PatchError as e:
            raise ContractError(f"run {run_id}: the draft does not apply: {e}") from None
        return decisions.propose(doc, patch, sources)

    def _source_url(self) -> str:
        if not self.source_url:
            raise ExecutionError("no source_url: where Gleitzeit reaches Satzbau's source endpoint")
        return self.source_url

    async def draft(self, doc: Document, block_key: str, sources: SourceStore, source_digests: List[str],
                    writer_code: str, instruction: str = "", actor_id: str = "satzbau-writer") -> Proposal:
        """Run a draft of a block against the head and propose it."""
        base = decisions.head(doc)
        state = state_at(doc, base)
        manifest = source_manifest(state, source_digests)
        for m in manifest:
            sources.get(m["digest"])                        # Satzbau has it, bytes matching - before any run
        definition = draft_definition(draft_inputs(state, base, block_key, manifest, instruction), manifest,
                                      writer_code, self._source_url())
        run_id = await self.submit(definition, state.document["id"])
        return await self.propose_run(doc, run_id, sources, actor_id)

    async def regenerate(self, doc: Document, run_id: str, sources: SourceStore,
                         instruction: Optional[str] = None, actor_id: str = "satzbau-writer",
                         source_digests: Optional[List[str]] = None) -> Proposal:
        """Replay a draft run against the current head (Gleitzeit's replay with
        the definition rebuilt) and propose the new run's draft. `source_digests`
        replaces the run's sources (a corrected source); default: the same."""
        tasks = await self.client.get_workflow_tasks(run_id)
        task = next((t for t in tasks if t.get("name") == RESULT_TASK), None)
        if task is None:
            raise ExecutionError(f"run {run_id} is not a Satzbau draft")
        old = (await self.client.get_task_attempts(task["task_id"]))["input"]
        old_inputs = old["inputs"]
        base = decisions.head(doc)
        state = state_at(doc, base)
        digests = source_digests if source_digests is not None else [m["digest"] for m in old_inputs["sources"]]
        manifest = source_manifest(state, digests)
        for m in manifest:
            sources.get(m["digest"])
        inputs = draft_inputs(state, base, old_inputs["block"], manifest,
                              old_inputs["instruction"] if instruction is None else instruction)
        definition = draft_definition(inputs, manifest, old["code"], self._source_url())
        check_definition(definition)
        replay = await self.client.replay_workflow(run_id, workflow=definition)
        new_run = replay["workflow_id"]
        await self._finished(new_run)
        return await self.propose_run(doc, new_run, sources, actor_id,
                                      reason=f"Regenerated {old_inputs['block']} (replay of {run_id} as {new_run})")

    async def execution_status(self, ref: Mapping[str, Any]) -> str:
        """`verified` | `unverified:<why>` | `unavailable` for one execution
        reference: the run's seal verifies, the task belongs to that run under
        the recorded key, the recorded attempt is the one that produced the
        result, and the result has the recorded digest."""
        try:
            history = await self.client.get_workflow_history(ref["run_id"], verify=True)
        except Exception:
            return "unavailable"
        evidence = history.get("evidence") or {}
        if evidence.get("verified") is None:
            return "unverified:not sealed yet"
        if not evidence.get("verified") or not evidence.get("chain_verified", True):
            changed = ", ".join(map(str, evidence.get("changed") or evidence.get("problems") or []))
            return f"unverified:seal mismatch {changed}".rstrip()
        try:
            attempts = await self.client.get_task_attempts(ref["task_id"])
            value = await self.client.get_task_result(ref["task_id"], ref["run_id"])
        except Exception:
            return "unavailable"
        if attempts.get("workflow_id") != ref["run_id"] or attempts.get("key") != ref["task_key"]:
            return "unverified:the task is not the recorded run's task"
        done = [a for a in attempts.get("attempts") or [] if a.get("status") == "completed"]
        if not done or int(done[-1]["attempt"]) != int(ref["attempt"]):
            return f"unverified:attempt {ref['attempt']} is not the attempt that produced the result"
        if canonical.digest(value) != ref["result_digest"]:
            return "unverified:result differs from the one Satzbau consumed"
        return "verified"

    async def checker(self, doc: Document, revision: Optional[str] = None) -> Callable[[Dict[str, Any]], str]:
        """A `check_execution` for `trace`: every execution reference of the
        revision checked once against Gleitzeit."""
        state = state_at(doc, revision or doc.ref(MAIN))
        refs = {}
        for c in state.claims.values():
            for v in c["versions"]:
                if v.get("execution"):
                    refs[canonical.digest(v["execution"])] = v["execution"]
        for e in state.evidence.values():
            if e.get("execution"):
                refs[canonical.digest(e["execution"])] = e["execution"]
        keys = list(refs)
        results = await asyncio.gather(*(self.execution_status(refs[k]) for k in keys))
        status = dict(zip(keys, results))
        return lambda ref: status.get(canonical.digest(dict(ref)), "not_checked")
