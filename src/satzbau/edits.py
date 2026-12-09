"""New block text: the edit script, authorship segments, binding mapping.

A block's new text is compared with its old text (`SequenceMatcher` on code
points, `autojunk=False`). Everything here is derived from that edit script.

Authorship (D9). Segments cover the text exactly, each
`{start, end, origin, actor, patch, basis}` with origin `human | agent |
imported | unknown`. Equal runs keep their segments (shifted); inserted and
replaced runs get the patch's actor. Whole-block replacement does not say
which characters someone kept and which they retyped - equal characters do
not prove their origin - so after a change every segment of the block is
`basis: inferred`. Only text written into an empty block is `explicit`.
Acceptance never changes authorship: segments name the proposer's patch.

Bindings (D10). A binding links a quote span to a claim version and records
its context (the containing sentence). Any change touching the context makes
the binding `stale` - unchanged wording never proves unchanged meaning (a
`nicht` before the quote). A binding whose quote is deleted entirely ends.
"""

from difflib import SequenceMatcher
from typing import Any, Dict, List, Sequence, Tuple

from . import text as textmod

Ops = Sequence[Tuple[str, int, int, int, int]]


def edit_script(old: str, new: str) -> Ops:
    return SequenceMatcher(None, old, new, autojunk=False).get_opcodes()


def map_position(ops: Ops, p: int, side: str) -> int:
    """Where old position `p` lands in the new text - independent of how the
    edit script orders its runs. Text inserted exactly at `p` lies outside a
    span: a span's start moves past it (`side="start"`), its end stays before
    it (`side="end"`). Inside a changed run: its new start or end."""
    for tag, i1, i2, j1, j2 in ops:
        if tag == "insert" and i1 == p:
            return j2 if side == "start" else j1
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal" and i1 <= p <= i2:
            return j1 + (p - i1)
    for tag, i1, i2, j1, j2 in ops:
        if tag != "equal" and i1 <= p < i2:
            return j1 if side == "start" else j2
    return ops[-1][4] if ops else 0


def touches(ops: Ops, start: int, end: int, closed_end: bool) -> bool:
    """Does any change touch old span [start, end)? An insertion at `start`
    joins the span; one at `end` only if the span is not a closed sentence."""
    for tag, i1, i2, *_ in ops:
        if tag == "equal":
            continue
        if i1 == i2:                                       # insertion at i1
            if start <= i1 < end or (i1 == end and not closed_end):
                return True
        elif i1 < end and i2 > start:
            return True
    return False


def _keep_equal(ops: Ops, start: int, end: int) -> bool:
    """Does anything of old [start, end) survive unchanged?"""
    return any(tag == "equal" and i1 < end and i2 > start for tag, i1, i2, *_ in ops)


def _merge(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for seg in segments:
        if seg["end"] <= seg["start"]:
            continue
        if out and out[-1]["end"] == seg["start"] and all(
                out[-1][k] == seg[k] for k in ("origin", "actor", "patch", "basis")):
            out[-1] = dict(out[-1], end=seg["end"])
        else:
            out.append(dict(seg))
    return out


def initial_authorship(text: str, origin: str, actor: str, patch: str) -> List[Dict[str, Any]]:
    """Text written into an empty block: explicitly the patch's."""
    return [] if not text else [{"start": 0, "end": len(text), "origin": origin, "actor": actor,
                                 "patch": patch, "basis": "explicit"}]


def map_authorship(old: str, new: str, segments: List[Dict[str, Any]], ops: Ops,
                   origin: str, actor: str, patch: str) -> List[Dict[str, Any]]:
    if old == new:
        return [dict(s) for s in segments]
    if not old:
        return initial_authorship(new, origin, actor, patch)
    out: List[Dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for seg in segments:
                s, e = max(seg["start"], i1), min(seg["end"], i2)
                if s < e:
                    out.append(dict(seg, start=j1 + (s - i1), end=j1 + (e - i1), basis=_carried(seg)))
        elif tag in ("insert", "replace"):
            out.append({"start": j1, "end": j2, "origin": origin, "actor": actor, "patch": patch,
                        "basis": "inferred"})
    merged = _merge(out)
    check_coverage(new, merged)
    return merged


def _carried(seg: Dict[str, Any]) -> str:
    return seg["basis"] if seg["basis"] in ("imported", "unknown") else "inferred"


def check_coverage(text: str, segments: List[Dict[str, Any]]) -> None:
    """Segments cover [0, len(text)) without gaps or overlaps."""
    pos = 0
    for seg in segments:
        if seg["start"] != pos or seg["end"] <= seg["start"]:
            raise AssertionError(f"authorship does not cover the text at {pos}: {segments}")
        pos = seg["end"]
    if pos != len(text):
        raise AssertionError(f"authorship ends at {pos}, the text at {len(text)}")


def _closed(text: str, end: int) -> bool:
    return end > 0 and text[end - 1] in ".!?\n"


def new_binding(text: str, quote: str, binding_id: str, claim_version: str, patch: str) -> Dict[str, Any]:
    start, end = textmod.locate(text, quote)
    cs, ce = textmod.context(text, start, end)
    return {"id": binding_id, "claim_version": claim_version, "start": start, "end": end,
            "context": [cs, ce], "status": "current", "patch": patch}


def map_bindings(old: str, new: str, bindings: List[Dict[str, Any]],
                 ops: Ops) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(bindings on the new text, ids that became stale, ids that ended)."""
    if old == new:
        return [dict(b) for b in bindings], [], []
    kept, stale, ended = [], [], []
    for b in bindings:
        if not _keep_equal(ops, b["start"], b["end"]):
            ended.append(b["id"])
            continue
        start, end = map_position(ops, b["start"], "start"), map_position(ops, b["end"], "end")
        if end <= start:
            ended.append(b["id"])
            continue
        cs, ce = b["context"]
        status = b["status"]
        if touches(ops, cs, ce, _closed(old, ce)) or touches(ops, b["start"], b["end"], False):
            if status != "stale":
                stale.append(b["id"])
            status = "stale"
        ncs, nce = textmod.context(new, start, end)
        kept.append(dict(b, start=start, end=end, context=[ncs, nce], status=status))
    return kept, stale, ended


def apply_text(old: str, new: str, segments: List[Dict[str, Any]], bindings: List[Dict[str, Any]],
               origin: str, actor: str, patch: str) -> Dict[str, Any]:
    ops = edit_script(old, new)
    kept, stale, ended = map_bindings(old, new, bindings, ops)
    return {"authorship": map_authorship(old, new, segments, ops, origin, actor, patch),
            "bindings": kept, "stale": stale, "ended": ended}
