"""Approval and seal (D12, D13).

An **approval** is a person's review `approved` of one revision - recorded on
the reviews log like every review. The reviews-log commit that records it is
the **pinned review head**: the approval names both the document revision
and the state of the reviews at that moment.

The **manifest** (canonical JSON, schema 1) is computed from the repository:

    {"schema": 1, "document": <id>, "approval": {"review", "approver"},
     "revision": "git:<commit>", "tree": "git:<tree>",
     "content": "sha256:..."    over [[path, sha256 of the file's bytes], ...] of the revision,
     "review_head": "git:<commit>",
     "reviews": "sha256:..."    the same over the reviews log at the pinned head (the approval included),
     "sources": ["sha256:...", ...]}

Git's ids (SHA-1) are there to navigate; the guarantee comes from SHA-256 over
the actual bytes. The manifest is **sealed** by a one-task Gleitzeit run that
returns it as its result - Gleitzeit records it and seals the run (SHA-256,
anchored in its archive). The run's id is derived from the approval, so a
retry finds the run instead of sealing twice (from the repository's random id
and the approval - unique per repository). Afterwards a **receipt** -
`receipts/<approval>.json` on the reviews log, outside the manifest (the
manifest is pinned to the earlier head) - records the run, task, attempt and
the manifest's digest: nothing refers to itself.

**Verification** recomputes the manifest from the repository and compares
it with the receipt's digest, and asks Gleitzeit whether the run's seal
verifies and its result still has that digest. Checking only the Gleitzeit
seal is not enough: it says the run is intact, not that Satzbau's repository
still holds what was approved. Source bytes are checked separately where
they are available. The seal status - `pending | sealed | verified |
mismatch | unavailable` - is independent of the approval: an approval stays
an approval; whether its evidence still holds is reported beside it.

A seal establishes the integrity of recorded content - not clinical truth,
and not the approver's identity: every result of `verify` says
`identity: "declared, not checked"` until identities are checked (D19).
"""

import hashlib
from typing import Any, Dict, List, Optional

from dulwich.errors import ChecksumMismatch

from . import canonical
from .decisions import MAIN, DecisionError, repository_id, state_at
from .execution import GleitzeitAdapter
from .model import Actor, ExecutionRef, check_id
from .reviews import REVIEWS, Recorded, ReviewError, append, review
from .store import Document, SourceStore
from .store.sources import SourceCorrupt, SourceMissing

SCHEMA = 1
SEAL_TASK = "seal"


class ApprovalError(Exception):
    pass


def _files_digest(files: Dict[str, bytes]) -> str:
    """SHA-256 over the sorted [path, sha256(bytes)] pairs - the content, not git's ids."""
    pairs = [[path, canonical.sha256(data)] for path, data in sorted(files.items())]
    return canonical.digest(pairs)


def _approval_record(doc: Document, approval_id: str) -> Dict[str, Any]:
    head = doc.ref(REVIEWS)
    raw = doc.read(head, f"reviews/{approval_id}.json") if head else None
    if raw is None:
        raise ApprovalError(f"no approval {approval_id}")
    rec = canonical.loads(raw)
    if rec["target"]["type"] != "revision" or rec["decision"] != "approved":
        raise ApprovalError(f"{approval_id} is not an approval")
    return rec


def pinned_head(doc: Document, approval_id: str) -> str:
    """The reviews-log commit that recorded the approval."""
    for c in doc.log(REVIEWS):
        if doc.trailers(c).get("Satzbau-Review") == approval_id:
            return c
    raise ApprovalError(f"approval {approval_id} is not in the reviews log")


def manifest(doc: Document, approval_id: str) -> Dict[str, Any]:
    """The approval's manifest, recomputed from the repository as it is now."""
    rec = _approval_record(doc, approval_id)
    revision = rec["target"]["revision"]
    head = pinned_head(doc, approval_id)
    state = state_at(doc, revision)
    return {"schema": SCHEMA, "document": state.document["id"],
            "approval": {"review": approval_id, "approver": rec["reviewer"]},
            "revision": f"git:{revision}", "tree": f"git:{doc._commit(revision).tree.decode()}",
            "content": _files_digest(doc.files(revision)),
            "review_head": f"git:{head}", "reviews": _files_digest(doc.files(head)),
            "sources": sorted(state.sources)}


def approve(doc: Document, approval_id: str, revision: Optional[str], approver: Actor, reason: str = "",
            when: Optional[int] = None) -> Recorded:
    """A person approves a revision (default: the head)."""
    revision = revision or doc.ref(MAIN)
    if not revision:
        raise DecisionError("the document has no revision")
    return review(doc, approval_id, {"type": "revision", "revision": revision}, "approved", approver,
                  reason, when=when)


def seal_definition(m: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": "satzbau-approval",
            "description": f"Seal of approval {m['approval']['review']} of {m['document']}",
            "tasks": [{"name": SEAL_TASK, "type": "python", "timeout": 60,
                       "params": {"inputs": {"manifest": m}, "code": "result = inputs['manifest']"}}]}


def seal_run_id(doc: Document, approval_id: str) -> str:
    """The seal run's id: from the repository's random id and the approval -
    unique per repository (two documents may share a document id)."""
    suffix = hashlib.sha256(f"{repository_id(doc)}/{approval_id}".encode()).hexdigest()[:20]
    return f"satzbau-approval-{suffix}"


def receipt(doc: Document, approval_id: str) -> Optional[Dict[str, Any]]:
    head = doc.ref(REVIEWS)
    raw = doc.read(head, f"receipts/{approval_id}.json") if head else None
    return canonical.loads(raw) if raw else None


async def seal(doc: Document, approval_id: str, adapter: GleitzeitAdapter) -> Dict[str, Any]:
    """Seal an approval's manifest in a Gleitzeit run and record the receipt.
    Idempotent: an existing receipt is returned; an existing run is reused.
    The receipt records that sealing happened - it is **not** a verification:
    whether the seal still holds is `verify()`."""
    check_id("review", approval_id)
    done = receipt(doc, approval_id)
    if done:
        return done
    m = manifest(doc, approval_id)
    run_id = await adapter.submit(seal_definition(m), m["document"], run_id=seal_run_id(doc, approval_id),
                                  result_task=SEAL_TASK)
    value, ref = await adapter.attempt_result(run_id, SEAL_TASK)
    if canonical.digest(value) != canonical.digest(m):
        raise ApprovalError(f"run {run_id} sealed another manifest - the repository changed since it was sealed")
    body = {"approval": approval_id, "manifest_digest": canonical.digest(m), "execution": ref.model_dump()}
    rec = append(doc, f"receipts/{approval_id}.json", body, f"Receipt of {approval_id}",
                 {"Satzbau-Kind": "receipt", "Satzbau-Receipt": approval_id}, "satzbau", key="Satzbau-Receipt")
    return rec.review


async def verify(doc: Document, approval_id: str, adapter: Optional[GleitzeitAdapter],
                 sources: Optional[SourceStore] = None) -> Dict[str, Any]:
    """The approval and the state of its seal, from the repository as it is now."""
    problems: List[str] = []
    out: Dict[str, Any] = {"approval": approval_id, "approved": True}
    try:
        m = manifest(doc, approval_id)
    except ChecksumMismatch as e:
        return dict(out, seal="mismatch", problems=[f"repository objects do not match their ids: {e}"])
    except (ApprovalError, ReviewError, KeyError, ValueError) as e:
        return dict(out, approved=False, seal="unavailable", problems=[f"approval not reconstructable: {e}"])
    recomputed = canonical.digest(m)
    rec = _approval_record(doc, approval_id)
    out.update(revision=m["revision"], review_head=m["review_head"], recomputed_digest=recomputed,
               approver=rec["reviewer"],
               # the seal proves what was recorded, not who recorded it (D19)
               identity="checked" if rec.get("reviewer_checked") else "declared, not checked")
    if sources is not None:
        out["sources"] = {}
        for d in m["sources"]:
            try:
                sources.get(d)
                out["sources"][d] = "available"
            except SourceMissing:
                out["sources"][d] = "missing"
                problems.append(f"source {d} is missing (its bytes, not the approval)")
            except SourceCorrupt:
                out["sources"][d] = "changed"
                problems.append(f"source {d}: its bytes do not match the address")
    r = receipt(doc, approval_id)
    if r is None:
        return dict(out, seal="pending", problems=problems + ["not sealed yet"])
    out.update(manifest_digest=r["manifest_digest"], run=r["execution"]["run_id"])
    if recomputed != r["manifest_digest"]:
        problems.append("the repository no longer holds what was approved and sealed "
                        "(revision content or reviews up to the approval changed)")
        return dict(out, seal="mismatch", problems=problems)
    if adapter is None:
        return dict(out, seal="sealed", problems=problems + ["Gleitzeit not asked"])
    ref = ExecutionRef.model_validate(r["execution"])
    if ref.result_digest != r["manifest_digest"]:
        return dict(out, seal="mismatch", problems=problems + ["the receipt is inconsistent"])
    status = await adapter.execution_status(ref.model_dump())
    if status == "verified":
        return dict(out, seal="verified", problems=problems)
    if status == "unavailable":
        return dict(out, seal="unavailable", problems=problems + [f"run {ref.run_id} is not available"])
    if status == "unverified:not sealed yet":
        return dict(out, seal="sealed", problems=problems + ["Gleitzeit has not sealed the run yet"])
    return dict(out, seal="mismatch", problems=problems + [f"Gleitzeit: {status}"])
