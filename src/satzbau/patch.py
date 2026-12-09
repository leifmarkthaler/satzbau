"""Patches: what changes a document, as a list of operations.

A patch has a preallocated id (D8), a base revision, an actor, a reason and -
for agent work - the Gleitzeit execution that produced it. Operations apply
in order; an operation may use what an earlier one created (a claim added,
then bound). `apply` is pure: it returns the new state or raises `PatchError`
naming the operation; the input state is never changed.

Checks, beyond the shape of each operation:
- ids are new (never reused in the document) and of their kind;
- text changes and removals name the text they expect (`expected_text_hash`);
- quotes occur exactly once - in the block's text for bindings, in the
  source's text for evidence (D11); positions are never taken from a model;
- bindings and evidence go to the latest version of a claim that is not
  withdrawn; a claim revision names the version it revises;
- agent patches carry their execution reference - agent work comes from a
  Gleitzeit run, and the trace must be able to name it (D14).

The base revision is checked where patches are proposed and accepted
(decisions, step 4) - not here.
"""

from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from . import edits
from . import text as textmod
from .model import (_KEY, Actor, DocState, ExecutionRef, check_id, is_digest, normalize_statement,
                    parse_version, text_hash)


class PatchError(ValueError):
    def __init__(self, index: Optional[int], message: str):
        self.index = index
        super().__init__(message if index is None else f"operation {index}: {message}")


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AddBlock(_Op):
    op: Literal["add_block"]
    block: str
    key: str
    title: str = ""
    text: str = ""
    after: Optional[str] = None             # a block id; "^" = first; None = last


class RemoveBlock(_Op):
    op: Literal["remove_block"]
    block: str
    expected_text_hash: str


class MoveBlock(_Op):
    op: Literal["move_block"]
    block: str
    after: Optional[str] = None             # a block id; None = first


class NewBinding(_Op):
    binding: str
    claim_version: str
    quote: str


class SetText(_Op):
    op: Literal["set_text"]
    block: str
    text: str
    expected_text_hash: str
    imported: bool = False                  # pasted / of unknown origin
    bindings: List[NewBinding] = []


class Bind(_Op):
    op: Literal["bind"]
    binding: str
    block: str
    claim_version: str
    quote: str


class Unbind(_Op):
    op: Literal["unbind"]
    binding: str


class AddClaim(_Op):
    op: Literal["add_claim"]
    claim: str
    statement: str
    qualifiers: Dict[str, Any] = {}
    label: Optional[str] = None
    derived_from: Optional[str] = None      # a version of another document's claim, copied (4a)


class ReviseClaim(_Op):
    op: Literal["revise_claim"]
    claim: str
    version: int = Field(ge=1)              # the version revised - must be the latest
    statement: str
    qualifiers: Dict[str, Any] = {}


class WithdrawClaim(_Op):
    op: Literal["withdraw_claim"]
    claim: str


class AddSource(_Op):
    op: Literal["add_source"]
    source: str
    name: str
    media_type: str = "text/plain"


class AddEvidence(_Op):
    op: Literal["add_evidence"]
    evidence: str
    claim_version: str
    source: str
    quote: str
    relation: Literal["supports", "contradicts"]


class RelateClaims(_Op):
    op: Literal["relate_claims"]
    relation: str
    from_claim: str
    to_claim: str
    kind: Literal["duplicates", "conflicts_with"]


Operation = Annotated[Union[AddBlock, RemoveBlock, MoveBlock, SetText, Bind, Unbind, AddClaim, ReviseClaim,
                            WithdrawClaim, AddSource, AddEvidence, RelateClaims], Field(discriminator="op")]


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    base: Optional[str]                     # the revision (commit) it was made against; None = a new document
    actor: Actor
    reason: str = Field(min_length=1)
    execution: Optional[ExecutionRef] = None
    operations: List[Operation] = Field(min_length=1)

    @model_validator(mode="after")
    def _checks(self):
        check_id("patch", self.id)
        if self.actor.kind == "agent" and self.execution is None:
            raise ValueError("an agent's patch names the Gleitzeit execution that produced it")
        return self


OPERATIONS = TypeAdapter(List[Operation])

SourceText = Callable[[str], str]           # digest -> the source's text (raises KeyError if unavailable)


class ApplyResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    state: Any
    stale: List[str] = []                   # bindings that became stale
    ended: List[str] = []                   # bindings that ended (quote deleted, block removed, unbound)


def apply(state: DocState, patch: Patch, source_text: Optional[SourceText] = None) -> ApplyResult:
    s = state.copy()
    stale: List[str] = []
    ended: List[str] = []
    used = s.ids()
    execution = patch.execution.model_dump() if patch.execution else None

    def new(kind: str, value: str, i: int) -> None:
        try:
            check_id(kind, value)
        except ValueError as e:
            raise PatchError(i, str(e)) from None
        if value in used:
            raise PatchError(i, f"id {value} is in use already")
        used.add(value)

    def block(b: str, i: int) -> Dict[str, Any]:
        if b not in s.blocks:
            raise PatchError(i, f"no block {b}")
        return s.blocks[b]

    def bindable(ref: str, i: int) -> str:
        try:
            claim, n = parse_version(ref)
        except ValueError as e:
            raise PatchError(i, str(e)) from None
        if claim not in s.claims or not 1 <= n <= s.latest(claim):
            raise PatchError(i, f"no claim version {ref}")
        if s.claims[claim]["withdrawn"]:
            raise PatchError(i, f"claim {claim} is withdrawn")
        if n != s.latest(claim):
            raise PatchError(i, f"{ref} is not the latest version of {claim} (v{s.latest(claim)})")
        return ref

    def expect(b: str, h: str, i: int) -> None:
        if text_hash(block(b, i)["text"]) != h:
            raise PatchError(i, f"block {b}: its text is not the expected one (changed meanwhile)")

    def position(after: Optional[str], i: int, default_end: bool) -> int:
        if after is None:
            return len(s.order) if default_end else 0
        if after == "^":
            return 0
        if after not in s.order:
            raise PatchError(i, f"no block {after} to place after")
        return s.order.index(after) + 1

    def quote_in(text: str, quote: str, i: int, where: str):
        try:
            return textmod.locate(text, quote)
        except textmod.QuoteError as e:
            raise PatchError(i, f"{where}: {e}") from None

    for i, op in enumerate(patch.operations):
        if isinstance(op, AddBlock):
            new("block", op.block, i)
            if not _KEY.match(op.key):
                raise PatchError(i, f"not a block key: {op.key!r}")
            if s.block_by_key(op.key):
                raise PatchError(i, f"a block with key {op.key!r} exists")
            s.order.insert(position(op.after, i, default_end=True), op.block)
            s.blocks[op.block] = {"key": op.key, "title": op.title, "text": op.text,
                                  "authorship": edits.initial_authorship(
                                      op.text, patch.actor.origin, patch.actor.id, patch.id)}

        elif isinstance(op, RemoveBlock):
            expect(op.block, op.expected_text_hash, i)
            ended += [b["id"] for b in s.bindings.pop(op.block, [])]
            s.order.remove(op.block)
            del s.blocks[op.block]

        elif isinstance(op, MoveBlock):
            block(op.block, i)
            if op.after == op.block:
                raise PatchError(i, "a block cannot follow itself")
            s.order.remove(op.block)
            s.order.insert(position(op.after, i, default_end=False), op.block)

        elif isinstance(op, SetText):
            expect(op.block, op.expected_text_hash, i)
            blk = s.blocks[op.block]
            origin = "imported" if op.imported else patch.actor.origin
            out = edits.apply_text(blk["text"], op.text, blk["authorship"], s.bindings.get(op.block, []),
                                   origin, patch.actor.id, patch.id)
            blk["text"], blk["authorship"] = op.text, out["authorship"]
            if op.imported:
                for seg in blk["authorship"]:
                    if seg["patch"] == patch.id:
                        seg["basis"] = "imported"
            s.bindings[op.block] = out["bindings"]
            stale += out["stale"]
            ended += out["ended"]
            for nb in op.bindings:
                new("binding", nb.binding, i)
                quote_in(op.text, nb.quote, i, f"block {op.block}")
                s.bindings[op.block].append(edits.new_binding(
                    op.text, nb.quote, nb.binding, bindable(nb.claim_version, i), patch.id))

        elif isinstance(op, Bind):
            new("binding", op.binding, i)
            text = block(op.block, i)["text"]
            quote_in(text, op.quote, i, f"block {op.block}")
            s.bindings.setdefault(op.block, []).append(edits.new_binding(
                text, op.quote, op.binding, bindable(op.claim_version, i), patch.id))

        elif isinstance(op, Unbind):
            found = s.binding(op.binding)
            if not found:
                raise PatchError(i, f"no binding {op.binding}")
            s.bindings[found[0]] = [b for b in s.bindings[found[0]] if b["id"] != op.binding]
            ended.append(op.binding)

        elif isinstance(op, AddClaim):
            new("claim", op.claim, i)
            if not normalize_statement(op.statement):
                raise PatchError(i, "a claim states something")
            if op.label is not None:
                if not _KEY.match(op.label):
                    raise PatchError(i, f"not a label: {op.label!r}")
                if any(c["label"] == op.label for c in s.claims.values()):
                    raise PatchError(i, f"label {op.label!r} is in use")
            s.claims[op.claim] = {"label": op.label, "withdrawn": False, "versions": [
                {"statement": op.statement, "qualifiers": op.qualifiers, "derived_from": op.derived_from,
                 "patch": patch.id, "execution": execution}]}

        elif isinstance(op, ReviseClaim):
            if op.claim not in s.claims:
                raise PatchError(i, f"no claim {op.claim}")
            if s.claims[op.claim]["withdrawn"]:
                raise PatchError(i, f"claim {op.claim} is withdrawn")
            if op.version != s.latest(op.claim):
                raise PatchError(i, f"claim {op.claim} is at v{s.latest(op.claim)}, not v{op.version}")
            if not normalize_statement(op.statement):
                raise PatchError(i, "a claim states something")
            s.claims[op.claim]["versions"].append(
                {"statement": op.statement, "qualifiers": op.qualifiers,
                 "derived_from": f"{op.claim}/v{op.version}", "patch": patch.id, "execution": execution})

        elif isinstance(op, WithdrawClaim):
            if op.claim not in s.claims:
                raise PatchError(i, f"no claim {op.claim}")
            if s.claims[op.claim]["withdrawn"]:
                raise PatchError(i, f"claim {op.claim} is withdrawn already")
            s.claims[op.claim]["withdrawn"] = True

        elif isinstance(op, AddSource):
            if not is_digest(op.source):
                raise PatchError(i, f"not a source address: {op.source!r}")
            if op.source in s.sources:
                raise PatchError(i, f"source {op.source} is listed already")
            s.sources[op.source] = {"name": op.name, "media_type": op.media_type}

        elif isinstance(op, AddEvidence):
            new("evidence", op.evidence, i)
            ref = bindable(op.claim_version, i)
            if op.source not in s.sources:
                raise PatchError(i, f"source {op.source} is not listed (add_source first)")
            if not s.sources[op.source]["media_type"].startswith("text/"):
                raise PatchError(i, "0.1 locates quotes in text sources only (D17)")
            if source_text is None:
                raise PatchError(i, "evidence needs the source's text to locate its quote")
            try:
                content = source_text(op.source)
            except KeyError:
                raise PatchError(i, f"source {op.source} is not available") from None
            start, end = quote_in(content, op.quote, i, f"source {op.source}")
            s.evidence[op.evidence] = {"claim_version": ref, "source": op.source,
                                       "locator": {"start": start, "end": end}, "relation": op.relation,
                                       "patch": patch.id, "execution": execution}

        elif isinstance(op, RelateClaims):
            new("relation", op.relation, i)
            for c in (op.from_claim, op.to_claim):
                if c not in s.claims:
                    raise PatchError(i, f"no claim {c}")
            if op.from_claim == op.to_claim:
                raise PatchError(i, "a claim is not related to itself")
            pair = {op.from_claim, op.to_claim}
            if any({r["from"], r["to"]} == pair and r["relation"] == op.kind for r in s.relations.values()):
                raise PatchError(i, f"{op.kind} between these claims is recorded already")
            s.relations[op.relation] = {"from": op.from_claim, "to": op.to_claim, "relation": op.kind,
                                        "patch": patch.id}

    return ApplyResult(state=s, stale=stale, ended=ended)

