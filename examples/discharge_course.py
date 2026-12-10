"""Satzbau end to end: the clinical course of a discharge letter.

Synthetic data only - a fictitious patient, sources written for this example.
The writer is deterministic Python (no model), so every run gives the same
letter and the example doubles as a test (tests/test_example.py).

    python examples/discharge_course.py [WORKDIR]
    # Gleitzeit: GLEITZEIT_API_URL (default http://127.0.0.1:8000), GLEITZEIT_API_TOKEN
    # how its workers reach this machine: SATZBAU_SOURCES_HOST (default 127.0.0.1;
    # host.docker.internal for a Gleitzeit in Docker Desktop)

The story:
 1. Two sources - a nursing report and a lab report - go into the source store.
 2. A physician creates the letter and its block "clinical_course".
 3. A draft runs in Gleitzeit: its sources are fetched from Satzbau's source
    endpoint by digest and become Gleitzeit files, verified before the writer
    starts; its result becomes a proposal - text, claims, evidence quotes, bindings.
 4. The physician accepts it, then edits one detail by hand: authorship is
    now part agent, part human; the binding in the edited sentence is stale.
 5. The trace answers what the text says, who wrote which part, which claims
    it expresses, what supports them, who checked them, which run produced
    them - the run checked against Gleitzeit's seal.
 6. The nursing report is corrected (mobilisation on day 2, not day 1). The
    draft is regenerated - Gleitzeit replays the run against the new head with
    the corrected source - and accepted; the outdated claim is withdrawn and
    its binding (carried as stale: the sentence changed in one character) removed.
 7. Claims are reviewed, the evidence checked, the revision approved and the
    approval sealed by a Gleitzeit run; verification recomputes the manifest.
 8. The document is exported as a git bundle and a JSON view, imported into
    a new repository - the approval verifies there too.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

from satzbau import approval, decisions, export
from satzbau.decisions import MAIN
from satzbau.execution import GleitzeitAdapter
from satzbau.model import Actor, text_hash
from satzbau.patch import Patch
from satzbau.reviews import check_evidence, review
from satzbau.sources_server import create_app, serve_in_thread
from satzbau.store import SourceStore
from satzbau.trace import inventory, trace

NURSING = ("Pflegebericht Station 3B, Patient P-0001 (fiktiv). "
           "Erstmobilisation am 1. postoperativen Tag an die Bettkante. "
           "Wunde reizlos, Verband trocken.")
NURSING_CORRECTED = ("Pflegebericht Station 3B, Patient P-0001 (fiktiv), korrigierte Fassung. "
                     "Erstmobilisation am 2. postoperativen Tag an die Bettkante. "
                     "Wunde reizlos, Verband trocken.")
LAB = "Laborbefund P-0001 (fiktiv): CRP am 3. postoperativen Tag 12 mg/l, rückläufig."

# The writer: a sentence and a claim for each fact it finds in the sources.
WRITER = '''
import os, re
text, claims = [], []

def add(sentence, statement, source, quote, qualifiers):
    text.append(sentence)
    claims.append({"statement": statement, "qualifiers": qualifiers, "quote": sentence.rstrip("."),
                   "evidence": [{"source": source["digest"], "quote": quote}]})

for s in inputs["sources"]:
    with open(os.path.join(input_dir, s["file"]), encoding="utf-8") as f:    # the staged Gleitzeit file
        content = f.read()
    m = re.search(r"Erstmobilisation am (\\d+)\\. postoperativen Tag", content)
    if m:
        day = int(m.group(1))
        add(f"Die Erstmobilisation erfolgte am {day}. postoperativen Tag.",
            f"Erstmobilisation am {day}. postoperativen Tag", s, m.group(0), {"day": day})
    if "Wunde reizlos" in content:
        add("Die Wunde war reizlos.", "Wunde reizlos", s, "Wunde reizlos", {})
    m = re.search(r"CRP am (\\d+)\\. postoperativen Tag (\\d+) mg/l, rückläufig", content)
    if m:
        add(f"Das CRP war rückläufig ({m.group(2)} mg/l).", f"CRP rückläufig, {m.group(2)} mg/l am Tag {m.group(1)}",
            s, m.group(0), {"crp_mg_l": int(m.group(2)), "day": int(m.group(1))})
result = {"block": inputs["block"], "text": " ".join(text), "claims": claims}
'''

PHYSICIAN = Actor(id="dr_example", kind="human")
SENIOR = Actor(id="dr_senior", kind="human")


def _patch(pid: str, base: str, ops, actor: Actor = PHYSICIAN, reason: str = "") -> Patch:
    return Patch.model_validate({"id": pid, "base": base, "actor": actor.model_dump(),
                                 "reason": reason or pid, "operations": ops})


async def run(workdir: Path, client, sources_host: str = "127.0.0.1") -> Dict[str, Any]:
    """The whole story; a summary of what happened. Satzbau's source endpoint
    is served on this machine (development mode, synthetic data);
    `sources_host` is how Gleitzeit's workers reach it (host.docker.internal
    for a Gleitzeit in Docker Desktop)."""
    workdir.mkdir(parents=True, exist_ok=True)
    sources = SourceStore(workdir / "sources")
    endpoint = serve_in_thread(create_app(sources, media_types=lambda d: "text/plain",
                                          development_unauthenticated=True))
    try:
        gz = GleitzeitAdapter(client, labels=("satzbau", "example"),
                              source_url=f"http://{sources_host}:{endpoint.port}")
        return await _story(workdir, gz, sources)
    finally:
        endpoint.stop()


async def _story(workdir: Path, gz: GleitzeitAdapter, sources: SourceStore) -> Dict[str, Any]:
    nursing, lab = sources.put(NURSING.encode()), sources.put(LAB.encode())
    out: Dict[str, Any] = {}

    # 2. the letter and its block
    doc = decisions.create(workdir / "letter.git", "letter_0001", "Entlassbrief (fiktiv)", PHYSICIAN)
    decisions.commit(doc, _patch("p_setup", doc.ref(MAIN), [
        {"op": "add_block", "block": "b_course", "key": "clinical_course", "title": "Verlauf"},
        {"op": "add_source", "source": nursing, "name": "pflegebericht.txt"},
        {"op": "add_source", "source": lab, "name": "labor.txt"}], reason="Brief angelegt"), sources)

    # 3. a draft in Gleitzeit -> a proposal; 4. accepted
    draft = await gz.draft(doc, "clinical_course", sources, [nursing, lab], WRITER)
    first_run = decisions.patch_of(doc, draft.commit).execution.run_id
    decisions.accept(doc, draft.id, PHYSICIAN, "Entwurf übernommen", sources=sources)

    # 4. a partial human edit: one detail in one sentence
    head = doc.ref(MAIN)
    text = decisions.state_at(doc, head).blocks["b_course"]["text"]
    edited = text.replace("Die Wunde war reizlos.", "Die Wunde war bei Entlassung reizlos.")
    decisions.commit(doc, _patch("p_edit", head, [
        {"op": "set_text", "block": "b_course", "text": edited, "expected_text_hash": text_hash(text)}],
        reason="Präzisiert"), sources)

    # 5. the trace, executions checked against Gleitzeit
    t = trace(doc, "clinical_course", sources, check_execution=await gz.checker(doc))
    out["after_edit"] = {
        "text": t["text"],
        "authorship": [(t["text"][a["start"]:a["end"]], a["origin"]) for a in t["authorship"]],
        "bindings": {c["statement"]: c["binding_status"] for c in t["claims"]},
        "executions": sorted({c["produced_by"]["execution"] for c in t["claims"]}),
    }

    # 6. the nursing report is corrected -> regenerate by replay, accept, withdraw the outdated claim
    corrected = sources.put(NURSING_CORRECTED.encode())
    decisions.commit(doc, _patch("p_source", doc.ref(MAIN), [
        {"op": "add_source", "source": corrected, "name": "pflegebericht-korrigiert.txt"}],
        reason="Korrigierter Pflegebericht"), sources)
    again = await gz.regenerate(doc, first_run, sources, source_digests=[corrected, lab])
    second_run = decisions.patch_of(doc, again.commit).execution.run_id
    decisions.accept(doc, again.id, PHYSICIAN, "Neu erzeugt nach Korrektur", sources=sources)
    state = decisions.state_at(doc, doc.ref(MAIN))
    outdated = state.find_claim("Erstmobilisation am 1. postoperativen Tag", {"day": 1})
    if outdated:
        # the regenerated sentence differs in one character, so the old claim's binding was
        # carried as stale, not ended - the inventory would show it as withdrawn-but-bound
        stale = [b["id"] for items in state.bindings.values() for b in items
                 if b["claim_version"].startswith(outdated + "/")]
        decisions.commit(doc, _patch("p_withdraw", doc.ref(MAIN),
                                     [{"op": "unbind", "binding": b} for b in stale]
                                     + [{"op": "withdraw_claim", "claim": outdated}],
                                     reason="Durch korrigierten Bericht überholt"), sources)
    out["regenerated"] = {"first_run": first_run, "replay_run": second_run,
                          "text": decisions.state_at(doc, doc.ref(MAIN)).blocks["b_course"]["text"],
                          "outdated_claim_withdrawn": outdated is not None}

    # 7. reviews, evidence checks, approval, seal, verification
    rev = doc.ref(MAIN)
    state = decisions.state_at(doc, rev)
    for i, (cl, c) in enumerate(sorted(state.claims.items())):
        if not c["withdrawn"]:
            review(doc, f"rv_claim{i}", {"type": "claim_version", "ref": f"{cl}/v{len(c['versions'])}"},
                   "supported", SENIOR, "mit den Quellen abgeglichen")
    for i, ev in enumerate(sorted(state.evidence)):
        if state.claims[state.evidence[ev]["claim_version"].split("/")[0]]["withdrawn"]:
            continue
        check_evidence(doc, sources, ev, f"rv_ev{i}")
    approval.approve(doc, "rv_approval", rev, SENIOR, "Verlauf freigegeben")
    receipt = await approval.seal(doc, "rv_approval", gz)
    out["inventory"] = [(c["statement"], c["review"], c["use"], c["problems"]) for c in inventory(doc)["claims"]]
    out["approval"] = await _verified(doc, gz, sources)
    out["seal_run"] = receipt["execution"]["run_id"]

    # 8. export, import elsewhere, verify there
    export.export_bundle(doc, workdir / "letter.bundle")
    export.write_json(export.export_json(doc, sources, check_execution=await gz.checker(doc)), workdir / "letter.json")
    copy = export.import_bundle(workdir / "letter.bundle", workdir / "imported.git")
    out["imported_approval"] = await _verified(copy, gz, sources)
    out["final_trace"] = trace(doc, "clinical_course", sources, check_execution=await gz.checker(doc))
    return out


async def _verified(doc, gz, sources, timeout: float = 30) -> Dict[str, Any]:
    """Gleitzeit seals a run once it has finished - wait for it."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        v = await approval.verify(doc, "rv_approval", gz, sources)
        if v["seal"] != "sealed" or loop.time() > deadline:
            return v
        await asyncio.sleep(0.5)


async def main(workdir: Path) -> None:
    from gleitzeit.client import GleitzeitClient
    url = os.environ.get("GLEITZEIT_API_URL", "http://127.0.0.1:8000")
    async with GleitzeitClient(url, api_key=os.environ.get("GLEITZEIT_API_TOKEN")) as client:
        out = await run(workdir, client, os.environ.get("SATZBAU_SOURCES_HOST", "127.0.0.1"))
    t = out.pop("final_trace")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("\nFinal text:", t["text"])
    print("Incomplete:", *t["incomplete"], sep="\n  - ")
    print(f"\nRepository, bundle and JSON view in {workdir}")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "satzbau-example")))
