"""Step 9 - the end-to-end example, run as a test against Gleitzeit in Docker.
Deterministic: the same story gives the same letter and the same states."""

import asyncio
import importlib.util
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "discharge_course.py"


def _load():
    spec = importlib.util.spec_from_file_location("discharge_course", EXAMPLE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discharge_course_end_to_end(gleitzeit_server, tmp_path):
    from gleitzeit.client import GleitzeitClient
    url, token = gleitzeit_server
    example = _load()

    async def go():
        async with GleitzeitClient(url, api_key=token) as client:
            return await example.run(tmp_path / "work", client, sources_host="host.docker.internal")
    out = asyncio.run(go())

    edit = out["after_edit"]
    assert edit["text"] == ("Die Erstmobilisation erfolgte am 1. postoperativen Tag. Die Wunde war bei Entlassung "
                            "reizlos. Das CRP war rückläufig (12 mg/l).")
    assert ("bei Entlassung ", "human") in edit["authorship"]                 # the person's words
    assert {o for _, o in edit["authorship"]} == {"agent", "human"}
    assert edit["bindings"] == {"Erstmobilisation am 1. postoperativen Tag": "current",
                                "Wunde reizlos": "stale",                     # its sentence was edited
                                "CRP rückläufig, 12 mg/l am Tag 3": "current"}
    assert edit["executions"] == ["verified"]                                 # checked against Gleitzeit's seal

    regen = out["regenerated"]
    assert regen["replay_run"] != regen["first_run"] and regen["outdated_claim_withdrawn"]
    assert regen["text"].startswith("Die Erstmobilisation erfolgte am 2. postoperativen Tag.")

    statements = {s: (review, use, problems) for s, review, use, problems in out["inventory"]}
    assert statements["Erstmobilisation am 2. postoperativen Tag"] == ("supported", "bound", [])
    assert statements["Erstmobilisation am 1. postoperativen Tag"][1] == "unbound"      # withdrawn, kept

    assert out["approval"]["seal"] == "verified" and out["approval"]["problems"] == []
    assert out["imported_approval"]["seal"] == "verified"
    assert out["imported_approval"]["recomputed_digest"] == out["approval"]["recomputed_digest"]

    final = out["final_trace"]
    assert all(c["produced_by"]["execution"] == "verified" for c in final["claims"])
    assert all(e["excerpt"] for c in final["claims"] for e in c["evidence"])
    assert all(c["review"]["decision"] == "supported" for c in final["claims"])
    for f in ("letter.git", "letter.bundle", "letter.json", "imported.git"):
        assert (tmp_path / "work" / f).exists()
