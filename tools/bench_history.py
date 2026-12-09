"""How Satzbau scales with a document's history (D27): times of an edit, a
proposal with its acceptance, a trace and the inventory after N revisions.

    python tools/bench_history.py 100 300 1000
"""
import sys, time, shutil, tempfile
from pathlib import Path
from satzbau import decisions
from satzbau.decisions import MAIN
from satzbau.model import Actor, text_hash
from satzbau.patch import Patch
from satzbau.store import SourceStore
from satzbau.trace import trace, inventory

A = Actor(id="dr_a", kind="human")
def mk(pid, base, ops, actor=None, **kw):
    return Patch.model_validate(dict({"id": pid, "base": base, "actor": actor or A.model_dump(), "reason": pid, "operations": ops}, **kw))

def run(n):
    d = Path(tempfile.mkdtemp())
    sources = SourceStore(d / "s")
    doc = decisions.create(d / "doc.git", "doc_01", "x", A)
    decisions.commit(doc, mk("p_setup", doc.ref(MAIN), [{"op": "add_block", "block": "b_c", "key": "course"},
        {"op": "add_claim", "claim": "cl_1", "statement": "Fakt"}]))
    text = ""
    t0 = time.perf_counter(); last = []
    for i in range(n):
        new = f"Satz {i}. Fakt bleibt."
        ts = time.perf_counter()
        decisions.commit(doc, mk(f"p_{i}", doc.ref(MAIN), [{"op": "set_text", "block": "b_c", "text": new, "expected_text_hash": text_hash(text)}]))
        last.append(time.perf_counter() - ts)
        text = new
    total = time.perf_counter() - t0
    # one proposal + accept at the end
    ts = time.perf_counter()
    p = decisions.propose(doc, mk("p_prop", doc.ref(MAIN), [{"op": "set_text", "block": "b_c", "text": "Fakt bleibt.", "expected_text_hash": text_hash(text)}],
                          actor={"id": "w", "kind": "agent"}, execution={"run_id": "r", "task_key": "draft", "task_id": "t", "attempt": 1, "result_digest": "sha256:" + "0"*64}))
    decisions.accept(doc, p.id, A, "ok")
    pa = time.perf_counter() - ts
    ts = time.perf_counter(); trace(doc, "course", sources); tr = time.perf_counter() - ts
    ts = time.perf_counter(); inventory(doc); inv = time.perf_counter() - ts
    print(f"n={n:6d}  all commits {total:7.1f}s  last commit {sum(last[-10:])/10*1000:7.1f} ms  "
          f"propose+accept {pa*1000:7.1f} ms  trace {tr*1000:7.1f} ms  inventory {inv*1000:6.1f} ms", flush=True)
    shutil.rmtree(d)

for n in map(int, sys.argv[1:]):
    run(n)
