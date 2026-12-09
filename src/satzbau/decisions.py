"""Revisions, proposals and decisions on a document's repository.

- A **revision** is a commit on `refs/heads/main`; its tree is the document
  state (model.py). `commit` applies a patch directly (a person's edit).
- A **proposal** is a commit whose parent is its base revision, on
  `refs/proposals/<id>` - for agent work `refs/proposals/gz/<run>/<task>/<attempt>`,
  so the same producing attempt gives one proposal, however often it arrives.
- A **decision** has one authoritative record (D5):
  accepted = the accepting commit on `main` (parents `[base, proposal]`, the
  acceptor as author, trailer `Satzbau-Accepts`), written by compare-and-set;
  rejected / stale = a commit on `refs/meta/decisions` adding
  `decisions/<id>.json`, also by compare-and-set. Moving the proposal's ref
  to `refs/closed/` afterwards is cleanup: `recover` re-does it, and every
  write runs it first, so a crash between the two never leaves an open
  proposal that is decided.
- A retried decision returns the original one (`Decision.new` False); a
  decided proposal is never reopened; a proposal whose base is no longer
  `main` is stale - it is regenerated (Gleitzeit's replay, step 6), never merged.

Every write happens under the document lock (D21). The patch travels in the
commit's `Satzbau-Patch` trailer (canonical JSON, one line), so a proposal
can be re-applied with operations dropped.
"""

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from . import canonical
from .model import Actor, DocState
from .patch import (AddClaim, AddEvidence, Bind, Patch, RelateClaims, ReviseClaim, SetText, WithdrawClaim,
                    apply)
from .store import Document, SourceStore

MAIN = "refs/heads/main"
DECISIONS = "refs/meta/decisions"
OPEN = "refs/proposals/"
CLOSED = "refs/closed/"
SERVICE = "satzbau"

SourceText = Callable[[str], str]
_REF_SAFE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


class DecisionError(Exception):
    pass


class ProposalStale(DecisionError):
    """The proposal's base is no longer the head: it was recorded as stale."""


@dataclass
class Proposal:
    id: str                     # the patch id
    ref: str
    commit: str
    base: str
    open: bool
    new: bool = False


@dataclass
class Decision:
    proposal: str
    decision: str               # accepted | rejected | stale
    actor: str
    reason: str
    record: str                 # the accepting commit, or the decisions-log commit
    dropped: List[int] = field(default_factory=list)
    new: bool = False


def _source_text(sources: Union[SourceStore, SourceText, None]) -> Optional[SourceText]:
    if sources is None or callable(sources):
        return sources
    return lambda digest: sources.get(digest).decode("utf-8")


def _patch_trailers(patch: Patch, kind: str) -> Dict[str, str]:
    return {"Satzbau-Kind": kind, "Satzbau-Patch-Id": patch.id,
            "Satzbau-Patch": canonical.dumps(patch.model_dump(mode="json")).decode("utf-8")}


def patch_of(doc: Document, commit: str) -> Optional[Patch]:
    raw = doc.trailers(commit).get("Satzbau-Patch")
    return Patch.model_validate(json.loads(raw)) if raw else None


def state_at(doc: Document, commit: str) -> DocState:
    return DocState.from_files(doc.files(commit))


def repository_id(doc: Document) -> str:
    """The random id in the document's first commit."""
    return doc.trailers(doc.log(MAIN)[-1])["Satzbau-Repository"]


def head(doc: Document) -> str:
    h = doc.ref(MAIN)
    if not h:
        raise DecisionError("the document has no revision")
    return h


# ------------------------------------------------------------------ create / direct commit

def create(path: Union[str, Path], doc_id: str, title: str, actor: Actor, template: Optional[str] = None,
           when: Optional[int] = None) -> Document:
    """A new document repository with its first, empty revision. The first
    commit carries a random repository id: commits are content-addressed, so
    two documents created alike in the same second would otherwise share it."""
    doc = Document.create(path)
    state = DocState.new(doc_id, title, template)
    with doc.lock():
        c = doc.write_commit(state.to_files(), [], f"Create {doc_id}",
                             {"Satzbau-Kind": "create", "Satzbau-Repository": uuid.uuid4().hex},
                             actor=actor.id, when=when)
        if not doc.cas(MAIN, None, c):
            raise DecisionError("the repository has a revision already")
    return doc


def _on_main(doc: Document, patch_id: str) -> Optional[str]:
    for c in doc.log(MAIN):
        t = doc.trailers(c)
        if t.get("Satzbau-Patch-Id") == patch_id or t.get("Satzbau-Accepts") == patch_id:
            return c
    return None


def commit(doc: Document, patch: Patch, sources: Union[SourceStore, SourceText, None] = None,
           when: Optional[int] = None) -> str:
    """Apply a patch directly to `main` (a person's edit). Its base must be the
    head. Retrying the same patch returns the revision it made."""
    if patch.actor.kind == "agent":
        raise DecisionError("agent work is proposed, not committed directly")
    with doc.lock():
        recover(doc)
        done = _on_main(doc, patch.id)
        if done:
            accepted = doc.trailers(done).get("Satzbau-Accepts") == patch.id
            _check_retry(doc, doc.parents(done)[1] if accepted else done, patch)
            return done
        h = head(doc)
        if patch.base != h:
            raise DecisionError(f"patch {patch.id} is based on {patch.base}, the head is {h}")
        if find(doc, patch.id):                  # not on main (checked above) - but proposed already
            raise DecisionError(f"patch id {patch.id} is used already")
        state = apply(state_at(doc, h), patch, _source_text(sources)).state
        c = doc.write_commit(state.to_files(), [h], patch.reason.splitlines()[0],
                             _patch_trailers(patch, "edit"), actor=patch.actor.id, when=when)
        if not doc.cas(MAIN, h, c):
            raise DecisionError("main moved under the document lock")
        return c


def _same_patch(a: Patch, b: Patch) -> bool:
    return canonical.digest(a.model_dump(mode="json")) == canonical.digest(b.model_dump(mode="json"))


def _check_retry(doc: Document, stored_commit: str, patch: Patch) -> None:
    """A patch id seen before must come with the same patch - a retry, not
    another patch under a used id."""
    stored = patch_of(doc, stored_commit)
    if stored is None or not _same_patch(stored, patch):
        raise DecisionError(f"patch id {patch.id} is used already for another patch")


# ------------------------------------------------------------------ proposals

def proposal_ref(patch: Patch) -> str:
    """`refs/proposals/gz/<run>/<task>/<attempt>` for agent work, else `refs/proposals/<id>`."""
    e = patch.execution
    if e is None:
        return OPEN + patch.id
    parts = [e.run_id, e.task_id, str(e.attempt)]
    if not all(_REF_SAFE.match(p) for p in parts):
        raise DecisionError(f"execution ids cannot name a ref: {parts}")
    return OPEN + "gz/" + "/".join(parts)


def _as_proposal(doc: Document, ref: str, commit_id: str) -> Proposal:
    t = doc.trailers(commit_id)
    return Proposal(id=t["Satzbau-Patch-Id"], ref=ref, commit=commit_id,
                    base=doc.parents(commit_id)[0], open=ref.startswith(OPEN))


def proposals(doc: Document, include_closed: bool = False) -> List[Proposal]:
    out = [_as_proposal(doc, r, c) for r, c in doc.refs(OPEN).items()]
    if include_closed:
        out += [_as_proposal(doc, r, c) for r, c in doc.refs(CLOSED).items()]
    return out


def find(doc: Document, patch_id: str) -> Optional[Proposal]:
    """A proposal by its patch id - open or closed."""
    return next((p for p in proposals(doc, include_closed=True) if p.id == patch_id), None)


def propose(doc: Document, patch: Patch, sources: Union[SourceStore, SourceText, None] = None,
            when: Optional[int] = None) -> Proposal:
    """Record a proposal against its base revision. The same patch - or the
    same producing attempt - again returns the existing proposal, open or
    closed; it is never reopened."""
    if patch.base is None:
        raise DecisionError("a proposal names its base revision")
    ref = proposal_ref(patch)
    with doc.lock():
        recover(doc)
        existing = find(doc, patch.id)
        if existing:
            _check_retry(doc, existing.commit, patch)
            return existing
        for r in (ref, CLOSED + ref[len(OPEN):]):
            c = doc.ref(r)
            if c:
                if doc.trailers(c).get("Satzbau-Patch-Id") != patch.id:
                    raise DecisionError(f"{r} holds another patch from the same attempt")
                _check_retry(doc, c, patch)
                return _as_proposal(doc, r, c)
        if _on_main(doc, patch.id):
            raise DecisionError(f"patch id {patch.id} is used already")
        if patch.base not in doc.log(MAIN):
            raise DecisionError(f"base {patch.base} is not a revision of this document")
        state = apply(state_at(doc, patch.base), patch, _source_text(sources)).state
        c = doc.write_commit(state.to_files(), [patch.base], patch.reason.splitlines()[0],
                             _patch_trailers(patch, "proposal"), actor=patch.actor.id, when=when)
        if not doc.create_ref(ref, c):
            raise DecisionError(f"{ref} appeared under the document lock")
        return Proposal(id=patch.id, ref=ref, commit=c, base=patch.base, open=True, new=True)


# ------------------------------------------------------------------ decisions

def _decisions_files(doc: Document) -> Dict[str, bytes]:
    h = doc.ref(DECISIONS)
    return doc.files(h) if h else {}


def decision(doc: Document, patch_id: str) -> Optional[Decision]:
    """The decision on a proposal, if any - from its authoritative record."""
    c = next((c for c in doc.log(MAIN) if doc.trailers(c).get("Satzbau-Accepts") == patch_id), None)
    if c:
        t = doc.trailers(c)
        dropped = [int(i) for i in t.get("Satzbau-Dropped", "").split(",") if i]
        return Decision(patch_id, "accepted", t["Satzbau-Actor"], doc.summary(c), c, dropped)
    h = doc.ref(DECISIONS)
    raw = doc.read(h, f"decisions/{patch_id}.json") if h else None
    if raw is None:
        return None
    d = canonical.loads(raw)
    record = next(c for c in doc.log(DECISIONS) if doc.trailers(c).get("Satzbau-Proposal") == patch_id)
    return Decision(patch_id, d["decision"], d["actor"], d["reason"], record)


def _record(doc: Document, prop: Proposal, kind: str, actor: str, reason: str, when: Optional[int]) -> Decision:
    """A reject / stale decision: one commit on refs/meta/decisions (CAS)."""
    old = doc.ref(DECISIONS)
    files: Dict[str, Any] = dict(_decisions_files(doc))
    files[f"decisions/{prop.id}.json"] = {"proposal": prop.id, "decision": kind, "actor": actor,
                                          "reason": reason, "proposal_commit": prop.commit, "base": prop.base}
    c = doc.write_commit(files, [old] if old else [], f"{kind.capitalize()} {prop.id}",
                         {"Satzbau-Kind": kind, "Satzbau-Proposal": prop.id}, actor=actor, when=when)
    if not doc.cas(DECISIONS, old, c):
        raise DecisionError("the decisions log moved under the document lock")
    _checkpoint("after_decision_record")
    return Decision(prop.id, kind, actor, reason, c, new=True)


def _close(doc: Document, prop: Proposal) -> None:
    """Move a decided proposal's ref to refs/closed/ (idempotent)."""
    if not prop.ref.startswith(OPEN):
        return
    closed = CLOSED + prop.ref[len(OPEN):]
    doc.create_ref(closed, prop.commit)                  # False if done already
    _checkpoint("after_closed_ref")
    doc.delete_ref(prop.ref, prop.commit)


def recover(doc: Document) -> List[str]:
    """Close every open proposal that has a decision (after a crash between the
    record and the ref move). Needs the lock. The ids it closed."""
    done = []
    for p in proposals(doc):
        if decision(doc, p.id):
            _close(doc, p)
            done.append(p.id)
    return done


def _decided_or_open(doc: Document, patch_id: str) -> Union[Decision, Proposal]:
    """The decision already taken (to return it again), or the open proposal."""
    recover(doc)
    d = decision(doc, patch_id)
    if d:
        return d
    prop = find(doc, patch_id)
    if not prop:
        raise DecisionError(f"no proposal {patch_id}")
    return prop


def accept(doc: Document, patch_id: str, actor: Actor, reason: str, drop: Sequence[int] = (),
           sources: Union[SourceStore, SourceText, None] = None, when: Optional[int] = None) -> Decision:
    """Accept a proposal - whole or with operations dropped. Its base must be the
    head; otherwise it is recorded as stale and `ProposalStale` raised."""
    if actor.kind != "human":
        raise DecisionError("a proposal is accepted by a person")
    with doc.lock():
        prop = _decided_or_open(doc, patch_id)
        if isinstance(prop, Decision):
            return prop
        h = head(doc)
        if prop.base != h:
            d = _record(doc, prop, "stale", SERVICE, f"base {prop.base} is not the head {h}", when)
            _close(doc, prop)
            raise ProposalStale(f"proposal {patch_id} is stale: {d.reason}")
        patch = patch_of(doc, prop.commit)
        if patch is None:
            raise DecisionError(f"proposal {patch_id} carries no patch")
        kept = without(patch, drop)
        state = state_at(doc, h)
        if kept is not None:
            state = apply(state, kept, _source_text(sources)).state
        trailers = {"Satzbau-Kind": "accept", "Satzbau-Accepts": patch_id, "Satzbau-Actor": actor.id}
        if drop:
            trailers["Satzbau-Dropped"] = ",".join(str(i) for i in sorted(set(drop)))
        c = doc.write_commit(state.to_files(), [h, prop.commit], reason.splitlines()[0] or f"Accept {patch_id}",
                             trailers, actor=actor.id, when=when)
        if not doc.cas(MAIN, h, c):
            raise DecisionError("main moved under the document lock")
        _checkpoint("after_accept")
        _close(doc, prop)
        return Decision(patch_id, "accepted", actor.id, reason, c, sorted(set(drop)), new=True)


def reject(doc: Document, patch_id: str, actor: Actor, reason: str, when: Optional[int] = None) -> Decision:
    with doc.lock():
        prop = _decided_or_open(doc, patch_id)
        if isinstance(prop, Decision):
            return prop
        d = _record(doc, prop, "rejected", actor.id, reason, when)
        _close(doc, prop)
        return d


# ------------------------------------------------------------------ dropping operations

def without(patch: Patch, drop: Sequence[int]) -> Optional[Patch]:
    """The patch with operations dropped, and what depends on them: dropping
    `add_claim` drops every later operation and binding referring to that
    claim; dropping `revise_claim` drops what refers to the version it would
    have made (and later revisions of it). Other drops do not cascade - if the
    rest no longer applies, `apply` says why. None if nothing is left."""
    drop = set(drop)
    if any(not 0 <= i < len(patch.operations) for i in drop):
        raise DecisionError(f"no such operations to drop: {sorted(drop)}")
    gone_claims: set = set()                 # every version of these is gone
    gone_versions: set = set()               # "cl_x/v2"

    def gone(ref: str) -> bool:
        return ref in gone_versions or ref.split("/", 1)[0] in gone_claims

    ops = []
    for i, op in enumerate(patch.operations):
        if i in drop:
            if isinstance(op, AddClaim):
                gone_claims.add(op.claim)
            elif isinstance(op, ReviseClaim):
                gone_versions.add(f"{op.claim}/v{op.version + 1}")
            continue
        if isinstance(op, (AddClaim, ReviseClaim, WithdrawClaim)) and op.claim in gone_claims:
            continue
        if isinstance(op, ReviseClaim) and f"{op.claim}/v{op.version}" in gone_versions:
            gone_versions.add(f"{op.claim}/v{op.version + 1}")
            continue
        if isinstance(op, (Bind, AddEvidence)) and gone(op.claim_version):
            continue
        if isinstance(op, RelateClaims) and ({op.from_claim, op.to_claim} & gone_claims):
            continue
        if isinstance(op, SetText) and any(gone(b.claim_version) for b in op.bindings):
            op = op.model_copy(update={"bindings": [b for b in op.bindings if not gone(b.claim_version)]})
        ops.append(op)
    if not ops:
        return None
    return patch.model_copy(update={"operations": ops})


def _checkpoint(name: str) -> None:
    """A named point between two writes - tests make a crash happen here."""
