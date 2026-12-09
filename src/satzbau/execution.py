"""The Gleitzeit adapter: agent work runs as Gleitzeit runs.

Satzbau uses Gleitzeit through its public client only (D1) - submit, wait,
read tasks / attempts / results, replay, history with the seal check. Nothing
here re-implements what Gleitzeit records.

**A draft** is a run whose result task returns the contract below. Its inputs
are declared in the definition (Gleitzeit has no other arguments): the base
revision, the block's current text, the claims, and the sources' text - so
the run's records hold everything the draft depended on, and a draft against
a newer revision is a different input.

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
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import canonical, decisions
from .decisions import MAIN, Proposal, state_at
from .model import DocState, ExecutionRef, text_hash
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


def draft_inputs(state: DocState, base: str, block_key: str, sources: Mapping[str, str],
                 instruction: str) -> Dict[str, Any]:
    """The declared inputs of a draft: everything it may depend on."""
    block_id = state.block_by_key(block_key)
    if block_id is None:
        raise ExecutionError(f"no block {block_key!r}")
    claims = [{"claim": cl, "version": f"{cl}/v{len(c['versions'])}", "statement": c["versions"][-1]["statement"],
               "qualifiers": c["versions"][-1]["qualifiers"]}
              for cl, c in sorted(state.claims.items()) if not c["withdrawn"]]
    return {"document": state.document["id"], "base": base, "block": block_key,
            "current_text": state.blocks[block_id]["text"], "claims": claims, "instruction": instruction,
            "sources": [{"digest": d, "name": state.sources.get(d, {}).get("name", ""), "text": t}
                        for d, t in sorted(sources.items())]}


def draft_definition(inputs: Dict[str, Any], writer_code: str, name: str = "satzbau-draft",
                     timeout: int = 120) -> Dict[str, Any]:
    """A one-task definition: Python code (`inputs` -> `result`, the contract)."""
    return {"name": name, "description": f"Satzbau draft of {inputs['document']}/{inputs['block']}",
            "tasks": [{"name": RESULT_TASK, "type": "python", "timeout": timeout,
                       "params": {"inputs": inputs, "code": writer_code}}]}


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

    def __init__(self, client, labels: Tuple[str, ...] = ("satzbau",), wait_timeout: float = 300):
        self.client = client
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

    async def propose_run(self, doc: Document, run_id: str, base: str, sources: SourceStore,
                          source_names: Mapping[str, str], actor_id: str = "satzbau-writer",
                          reason: Optional[str] = None, task_key: str = RESULT_TASK) -> Proposal:
        """The proposal of a finished run's draft - one per attempt."""
        value, ref = await self.attempt_result(run_id, task_key)
        try:
            draft = Draft.model_validate(value)
        except ValidationError as e:
            raise ContractError(f"run {run_id}: the result is not a draft: {e}") from None
        state = state_at(doc, base)
        patch = to_patch(state, base, draft, ref, source_names, actor_id,
                         reason or f"Draft of {draft.block} (run {run_id})")
        try:
            apply(state, patch, lambda d: sources.get(d).decode("utf-8"))
        except PatchError as e:
            raise ContractError(f"run {run_id}: the draft does not apply: {e}") from None
        return decisions.propose(doc, patch, sources)

    async def draft(self, doc: Document, block_key: str, sources: SourceStore, source_digests: List[str],
                    writer_code: str, instruction: str = "", actor_id: str = "satzbau-writer") -> Proposal:
        """Run a draft of a block against the head and propose it."""
        base = decisions.head(doc)
        state = state_at(doc, base)
        texts = {d: sources.get(d).decode("utf-8") for d in source_digests}
        definition = draft_definition(draft_inputs(state, base, block_key, texts, instruction), writer_code)
        run_id = await self.submit(definition, state.document["id"])
        names = {d: state.sources.get(d, {}).get("name") or d[:15] for d in source_digests}
        return await self.propose_run(doc, run_id, base, sources, names, actor_id)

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
        base = decisions.head(doc)
        state = state_at(doc, base)
        old_inputs = old["inputs"]
        digests = source_digests if source_digests is not None else [s["digest"] for s in old_inputs["sources"]]
        texts = {d: sources.get(d).decode("utf-8") for d in digests}
        inputs = draft_inputs(state, base, old_inputs["block"], texts,
                              old_inputs["instruction"] if instruction is None else instruction)
        definition = draft_definition(inputs, old["code"])
        check_definition(definition)
        replay = await self.client.replay_workflow(run_id, workflow=definition)
        new_run = replay["workflow_id"]
        await self._finished(new_run)
        names = {d: state.sources.get(d, {}).get("name") or d[:15] for d in digests}
        return await self.propose_run(doc, new_run, base, sources, names, actor_id,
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
