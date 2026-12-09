"""Reviews: an append-only log on `refs/meta/reviews`, apart from `main` (D4).

A review does not change the document, so it never moves the head - and
never makes an open proposal stale. Each commit of the log adds one
`reviews/<id>.json`; the log's tree holds every review up to it, so the state
of knowledge at any point is one commit (a pinned trace, D15).

A review names exact things, so it never silently applies to changed content:

| target | decisions | applies |
|---|---|---|
| `{"type": "claim_version", "ref": "cl_x/v2"}` | supported, contradicted, insufficient, not_assessed | to that version only; a new version starts unreviewed |
| `{"type": "binding", "binding": "bd_1", "revision": <commit>}` | confirmed, rejected | from that revision on, while the binding stays current (a stale binding loses it) |
| `{"type": "evidence", "evidence": "ev_1"}` | available, unavailable (machine) | the source check of `check_evidence` |
| `{"type": "revision", "revision": <commit>}` | approved | that revision (the approval, step 7) |

`kind` comes from the reviewer: a person's review is `human`, anything else
`machine` - and a machine review never satisfies a human one.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from . import canonical
from .decisions import MAIN, DecisionError, head, state_at
from .model import Actor, check_id
from .store import Document, SourceStore
from .store.sources import SourceCorrupt, SourceMissing

REVIEWS = "refs/meta/reviews"

DECISIONS = {
    "claim_version": {"supported", "contradicted", "insufficient", "not_assessed"},
    "binding": {"confirmed", "rejected"},
    "evidence": {"available", "unavailable"},
    "revision": {"approved"},
}


class ReviewError(Exception):
    pass


@dataclass
class Recorded:
    review: Dict[str, Any]
    record: str                 # the reviews-log commit holding it
    new: bool


def reviews_head(doc: Document) -> Optional[str]:
    return doc.ref(REVIEWS)


def reviews(doc: Document, at: Optional[str] = "latest") -> List[Dict[str, Any]]:
    """Every review in the log - as of its head (`latest`) or of a pinned
    reviews-log commit. Ordered as recorded."""
    commit = reviews_head(doc) if at == "latest" else at
    if not commit:
        return []
    if commit not in doc.log(REVIEWS):
        raise ReviewError(f"{commit} is not a commit of the reviews log")
    out = [canonical.loads(raw) for path, raw in doc.files(commit).items() if path.startswith("reviews/")]
    return sorted(out, key=lambda r: (r["seq"], r["id"]))


def _check_target(doc: Document, target: Dict[str, Any], kind: str, decision: str) -> None:
    t = str(target.get("type"))
    if t not in DECISIONS:
        raise ReviewError(f"unknown review target {target!r}")
    if decision not in DECISIONS[t]:
        raise ReviewError(f"{t}: the decision is one of {sorted(DECISIONS[t])}, not {decision!r}")
    allowed = {"claim_version": {"type", "ref"}, "binding": {"type", "binding", "revision"},
               "evidence": {"type", "evidence"}, "revision": {"type", "revision"}}[t]
    if set(target) != allowed:
        raise ReviewError(f"a {t} target has exactly {sorted(allowed)}")
    state = state_at(doc, head(doc))
    if t == "claim_version":
        try:
            state.version(target["ref"])
        except (KeyError, ValueError):
            raise ReviewError(f"no claim version {target['ref']!r}") from None
    elif t == "binding":
        if target["revision"] not in doc.log(MAIN):
            raise ReviewError(f"{target['revision']} is not a revision of this document")
        if not state_at(doc, target["revision"]).binding(target["binding"]):
            raise ReviewError(f"no binding {target['binding']} at {target['revision']}")
    elif t == "evidence":
        if kind != "machine":
            raise ReviewError("an evidence check is a machine's")
        if target["evidence"] not in state.evidence:
            raise ReviewError(f"no evidence {target['evidence']}")
    elif t == "revision":
        if kind != "human":
            raise ReviewError("a revision is approved by a person")
        if target["revision"] not in doc.log(MAIN):
            raise ReviewError(f"{target['revision']} is not a revision of this document")


def review(doc: Document, review_id: str, target: Dict[str, Any], decision: str, reviewer: Actor,
           reason: str = "", when: Optional[int] = None) -> Recorded:
    """Record a review (one commit on the reviews log, CAS, under the lock).
    The same id again with the same content returns the recorded review."""
    check_id("review", review_id)
    kind = "human" if reviewer.kind == "human" else "machine"
    body = {"id": review_id, "target": target, "decision": decision, "kind": kind,
            "reviewer": reviewer.id, "reviewer_checked": reviewer.checked, "reason": reason}
    return append(doc, f"reviews/{review_id}.json", body, f"Review {review_id}: {decision}",
                  {"Satzbau-Kind": "review", "Satzbau-Review": review_id}, reviewer.id, when, numbered=True,
                  check=lambda: _check_target(doc, target, kind, decision))


def append(doc: Document, path: str, body: Dict[str, Any], summary: str, trailers: Dict[str, str],
           actor: str, when: Optional[int] = None, numbered: bool = False,
           key: str = "Satzbau-Review", check: Optional[Callable[[], None]] = None) -> Recorded:
    """Add one record to the reviews log (a commit, CAS, under the lock). The
    same path again with the same body returns the recorded one; another body
    under a used path is refused. `numbered`: the body gets `seq`, its place
    among the reviews. `key`: the trailer naming the record (to find its commit).
    `check`: validation run under the same lock as the write, so what it
    checked cannot change before the record is written."""
    with doc.lock():
        if check is not None:
            check()
        old = reviews_head(doc)
        files = doc.files(old) if old else {}
        if path in files:
            existing = canonical.loads(files[path])
            if {k: v for k, v in existing.items() if k != "seq"} != body:
                raise ReviewError(f"{path} is recorded already with other content")
            record = next(c for c in doc.log(REVIEWS) if doc.trailers(c).get(key) == trailers[key])
            return Recorded(existing, record, new=False)
        body = dict(body)
        if numbered:
            body["seq"] = sum(1 for p in files if p.startswith("reviews/")) + 1
        new_files: Dict[str, Any] = dict(files)
        new_files[path] = body
        c = doc.write_commit(new_files, [old] if old else [], summary, trailers, actor=actor, when=when)
        if not doc.cas(REVIEWS, old, c):
            raise DecisionError("the reviews log moved under the document lock")
        return Recorded(body, c, new=True)


def source_text(sources: SourceStore, digest: str) -> Optional[str]:
    """A source's text, or None if its bytes are gone or changed."""
    try:
        return sources.get(digest).decode("utf-8")
    except (SourceMissing, SourceCorrupt, UnicodeDecodeError):
        return None


def excerpt(sources: SourceStore, evidence: Dict[str, Any]) -> Optional[str]:
    """The evidence's excerpt, resolved from its source by the locator."""
    text = source_text(sources, evidence["source"])
    loc = evidence["locator"]
    if text is None or not 0 <= loc["start"] < loc["end"] <= len(text):
        return None
    return text[loc["start"]:loc["end"]]


def check_evidence(doc: Document, sources: SourceStore, evidence_id: str, review_id: str,
                   checker: Optional[Actor] = None, when: Optional[int] = None) -> Recorded:
    """The machine check of an evidence link: its source's bytes are there and
    match their address, and the locator lies within its text."""
    state = state_at(doc, head(doc))
    if evidence_id not in state.evidence:
        raise ReviewError(f"no evidence {evidence_id}")
    found = excerpt(sources, state.evidence[evidence_id]) is not None
    return review(doc, review_id, {"type": "evidence", "evidence": evidence_id},
                  "available" if found else "unavailable",
                  checker or Actor(id="satzbau-check", kind="service"),
                  "source bytes and locator checked", when=when)
