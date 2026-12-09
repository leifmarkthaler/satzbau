"""Claim state, the claim inventory and the trace of a block - derived, never stored.

Everything is computed for one revision and one state of the reviews log:
`reviews="latest"` (today's knowledge about that exact content) or a pinned
reviews-log commit (the knowledge then) - never inferred from timestamps
(D15). What cannot be answered is said, never filled in: a missing source
gives `source_available: false` and no excerpt; executions are
`not_checked` unless a checker is given (step 6 asks Gleitzeit's seal); the
reasons are listed in `incomplete`.
"""

from typing import Any, Callable, Dict, List, Optional

from .decisions import MAIN, DecisionError, state_at
from .model import DocState, parse_version
from .reviews import REVIEWS, excerpt, reviews
from .store import Document, SourceStore

# execution reference -> "verified" | "unverified:<why>" | "unavailable"
ExecutionCheck = Callable[[Dict[str, Any]], str]

PROBLEMS = ["conflict", "contradicted", "withdrawn_but_bound", "stale_binding", "bound_to_older_version",
            "no_evidence", "unreviewed"]


def _reviews_of(all_reviews: List[Dict[str, Any]], type_: str, **match) -> List[Dict[str, Any]]:
    return [r for r in all_reviews if r["target"]["type"] == type_
            and all(r["target"].get(k) == v for k, v in match.items())]


def _human_view(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The latest human decision, every reviewer's latest, and whether they disagree."""
    latest: Dict[str, Dict[str, Any]] = {}
    for r in rs:
        if r["kind"] == "human":
            latest[r["reviewer"]] = r                       # in log order: the last wins
    humans = [r for r in rs if r["kind"] == "human"]
    decisions = {r["decision"] for r in latest.values()}
    return {"decision": humans[-1]["decision"] if humans else None,
            "by_reviewer": {k: v["decision"] for k, v in sorted(latest.items())},
            "disagreement": len(decisions) > 1,
            "machine": [r["decision"] for r in rs if r["kind"] == "machine"]}


def _patch_commits(doc: Document) -> Dict[str, str]:
    """patch id -> the commit that carries it (a direct edit, or the proposal an accept took)."""
    out = {}
    for c in doc.log(MAIN):
        t = doc.trailers(c)
        if "Satzbau-Patch-Id" in t:
            out[t["Satzbau-Patch-Id"]] = c
        if "Satzbau-Accepts" in t:
            out[t["Satzbau-Accepts"]] = doc.parents(c)[1]
    return out


def _binding_review(doc: Document, all_reviews, binding: Dict[str, Any], revision: str) -> Dict[str, Any]:
    """Reviews of a binding apply while it stays current, from their revision on."""
    if binding["status"] != "current":
        applicable = []
    else:
        history = set(doc.log(revision))
        applicable = [r for r in _reviews_of(all_reviews, "binding", binding=binding["id"])
                      if r["target"]["revision"] in history]
    return _human_view(applicable)


def claim_state(state: DocState, claim: str, all_reviews: List[Dict[str, Any]]) -> Dict[str, Any]:
    c = state.claims[claim]
    n = len(c["versions"])
    ref = f"{claim}/v{n}"
    ev = [e for e in state.evidence.values() if e["claim_version"] == ref]
    relations = {e["relation"] for e in ev}
    evidence = ("none" if not ev else "mixed" if relations == {"supports", "contradicts"}
                else "supporting" if relations == {"supports"} else "contradicting")
    bound = [b for items in state.bindings.values() for b in items if parse_version(b["claim_version"])[0] == claim]
    if c["withdrawn"] and bound:
        use = "withdrawn_but_bound"
    elif any(b["status"] == "stale" for b in bound):
        use = "stale_binding"
    elif any(b["claim_version"] != ref for b in bound):
        use = "bound_to_older_version"
    else:
        use = "bound" if bound else "unbound"
    review = _human_view(_reviews_of(all_reviews, "claim_version", ref=ref))
    rel = {"duplicates": [], "conflicts_with": []}
    for r in state.relations.values():
        if claim in (r["from"], r["to"]):
            rel[r["relation"]].append(r["to"] if r["from"] == claim else r["from"])
    problems = []
    if rel["conflicts_with"]:
        problems.append("conflict")
    if review["decision"] == "contradicted" or evidence in ("contradicting", "mixed"):
        problems.append("contradicted")
    if use in ("withdrawn_but_bound", "stale_binding", "bound_to_older_version"):
        problems.append(use)
    if evidence == "none" and not c["withdrawn"]:
        problems.append("no_evidence")
    if review["decision"] is None and not c["withdrawn"]:
        problems.append("unreviewed")
    return {"claim": claim, "label": c["label"], "version": ref, "statement": c["versions"][-1]["statement"],
            "withdrawn": c["withdrawn"], "evidence": evidence, "review": review["decision"],
            "reviewers": review["by_reviewer"], "disagreement": review["disagreement"], "use": use,
            "relations": rel, "problems": problems}


def _resolve(doc: Document, revision: Optional[str], reviews_at: Optional[str]):
    revision = revision or doc.ref(MAIN)
    if not revision or revision not in doc.log(MAIN):
        raise DecisionError(f"{revision} is not a revision of this document")
    pinned = doc.ref(REVIEWS) if reviews_at == "latest" else reviews_at
    return revision, pinned, reviews(doc, pinned) if pinned else []


def inventory(doc: Document, revision: Optional[str] = None, reviews_at: Optional[str] = "latest") -> Dict[str, Any]:
    """Every claim with its state, the ones with problems first."""
    revision, pinned, all_reviews = _resolve(doc, revision, reviews_at)
    state = state_at(doc, revision)
    claims = [claim_state(state, cl, all_reviews) for cl in state.claims]
    rank = lambda s: min([PROBLEMS.index(p) for p in s["problems"]] or [len(PROBLEMS)])
    return {"revision": revision, "reviews": pinned,
            "claims": sorted(claims, key=lambda s: (rank(s), s["claim"]))}


def trace(doc: Document, block_key: str, sources: SourceStore, revision: Optional[str] = None,
          reviews_at: Optional[str] = "latest", check_execution: Optional[ExecutionCheck] = None) -> Dict[str, Any]:
    """The five questions for one block: what it says, who wrote which part,
    which claims it expresses, what supports them, who checked them - and
    what produced them. Each answered or listed as incomplete."""
    revision, pinned, all_reviews = _resolve(doc, revision, reviews_at)
    state = state_at(doc, revision)
    block_id = state.block_by_key(block_key)
    if block_id is None:
        raise KeyError(f"no block {block_key!r} at {revision}")
    blk = state.blocks[block_id]
    commits = _patch_commits(doc)
    incomplete = ["actor identities not checked (declared, not verified - D19)"]
    if check_execution is None:
        incomplete.append("executions not checked")

    authorship = [dict(seg, commit=commits.get(seg["patch"])) for seg in blk["authorship"]]
    if any(seg["basis"] == "inferred" for seg in blk["authorship"]):
        incomplete.append("authorship partly inferred from text comparison (D9)")

    def execution_of(ref: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if ref is None:
            return None
        status = check_execution(ref) if check_execution else "not_checked"
        if check_execution and status != "verified":
            incomplete.append(f"execution {ref['run_id']}/{ref['task_key']}#{ref['attempt']}: {status}")
        return dict(ref, execution=status)

    claims = []
    for b in sorted(state.bindings.get(block_id, []), key=lambda x: (x["start"], x["id"])):
        claim = parse_version(b["claim_version"])[0]
        version = state.version(b["claim_version"])
        cstate = claim_state(state, claim, all_reviews)
        evidence = []
        for ev_id, e in sorted(state.evidence.items()):
            if e["claim_version"] != b["claim_version"]:
                continue
            text = excerpt(sources, e)
            if text is None:
                incomplete.append(f"source {e['source']} unavailable (evidence {ev_id})")
            evidence.append({"evidence": ev_id, "relation": e["relation"], "source": e["source"],
                             "source_name": state.sources.get(e["source"], {}).get("name"),
                             "locator": e["locator"], "excerpt": text, "source_available": text is not None,
                             "checks": [r["decision"] for r in _reviews_of(all_reviews, "evidence", evidence=ev_id)],
                             "produced_by": execution_of(e.get("execution"))})
        if b["status"] == "stale":
            incomplete.append(f"binding {b['id']} is stale - its sentence changed since it was made")
        if b["claim_version"] != cstate["version"]:
            incomplete.append(f"binding {b['id']} is bound to {b['claim_version']}, the claim is at {cstate['version']}")
        human = _human_view(_reviews_of(all_reviews, "claim_version", ref=b["claim_version"]))
        if human["decision"] is None:
            incomplete.append(f"{b['claim_version']} not reviewed by a person")
        claims.append({
            "binding": b["id"], "binding_status": b["status"], "span": [b["start"], b["end"]],
            "quote": blk["text"][b["start"]:b["end"]], "context": b["context"],
            "claim_version": b["claim_version"], "statement": version["statement"],
            "qualifiers": version["qualifiers"], "latest_version": cstate["version"],
            "withdrawn": state.claims[claim]["withdrawn"], "evidence": evidence,
            "review": {"decision": human["decision"], "by_reviewer": human["by_reviewer"],
                       "disagreement": human["disagreement"], "machine": human["machine"]},
            "binding_review": _binding_review(doc, all_reviews, b, revision),
            "produced_by": execution_of(version.get("execution")),
        })
    return {"block": block_key, "revision": revision, "reviews": pinned, "text": blk["text"],
            "authorship": authorship, "claims": claims, "incomplete": incomplete}
