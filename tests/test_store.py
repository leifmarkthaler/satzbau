"""Step 1 - the store: document repository, lock, CAS, crash recovery, sources."""

import json
import subprocess
import sys
import textwrap
import time

import pytest

from satzbau import canonical
from satzbau.store import (Document, DocumentBusy, DocumentError, InvalidDigest, InvalidPath,
                           LockRequired, SourceCorrupt, SourceMissing, SourceStore, parse_trailers)

MAIN = "refs/heads/main"


@pytest.fixture
def doc(tmp_path):
    d = Document.create(tmp_path / "doc.git")
    yield d
    d.close()


def _commit(doc, files=None, parents=(), summary="c", **kw):
    return doc.write_commit(files or {"a.json": {"x": 1}}, list(parents), summary, **kw)


def _cmd(code: str, args) -> list:
    return [sys.executable, "-c", textwrap.dedent(code), *args]


def _run(code: str, *args: str) -> subprocess.CompletedProcess:
    """Run `code` in a separate Python process (argv[1:] = args) to its end."""
    return subprocess.run(_cmd(code, args), capture_output=True, text=True, timeout=60)


def _spawn(code: str, *args: str) -> subprocess.Popen:
    """Start `code` in a separate Python process; stdout/stderr as text pipes."""
    return subprocess.Popen(_cmd(code, args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


# ---------------------------------------------------------------- canonical

def test_canonical_is_rfc8785():
    assert canonical.dumps({"b": 1, "a": [1.0, "ü", "😀"]}) == '{"a":[1,"ü","😀"],"b":1}'.encode()
    assert canonical.digest({"a": 1}) == canonical.digest({"a": 1.0})
    with pytest.raises(Exception):
        canonical.dumps(float("nan"))


# ---------------------------------------------------------------- objects

def test_tree_round_trip_nested_and_bytes(doc):
    files = {"document.json": {"title": "Verlauf", "blocks": ["b1"]},
             "blocks/b1.json": {"text": "Aufnahme am 3. März."},
             "raw/note.txt": "Ä\n".encode()}
    c = _commit(doc, files)
    got = doc.files(c)
    assert got["blocks/b1.json"] == canonical.dumps(files["blocks/b1.json"])
    assert got["raw/note.txt"] == "Ä\n".encode()
    assert doc.read_json(c, "document.json") == files["document.json"]
    assert doc.read(c, "missing.json") is None
    assert doc.read(c, "blocks") is None            # a directory is not a file


@pytest.mark.parametrize("path", ["", "/a", "a/../b", "../a", "a//b", ".git/x", "a/.", "x.lock", "a b"])
def test_invalid_paths_refused(doc, path):
    with pytest.raises(InvalidPath):
        _commit(doc, {path: {}})


def test_file_and_directory_of_the_same_name_refused(doc):
    with pytest.raises(InvalidPath):
        _commit(doc, {"a": {}, "a/b": {}})


def test_trailers_round_trip(doc):
    c = _commit(doc, summary="Accept p-7", trailers={"Satzbau-Patch": "p-7", "Satzbau-Kind": "accept"})
    assert doc.trailers(c) == {"Satzbau-Kind": "accept", "Satzbau-Patch": "p-7"}
    assert doc.summary(c) == "Accept p-7"
    assert parse_trailers(b"one line only\n") == {}
    with pytest.raises(DocumentError):
        _commit(doc, trailers={"Satzbau-Patch": "a\nForged: yes"})
    with pytest.raises(DocumentError):
        _commit(doc, summary="two\nlines")


def test_commit_needs_existing_parents(doc):
    with pytest.raises(DocumentError):
        _commit(doc, parents=["0" * 40])


def test_log_follows_first_parents(doc):
    a = _commit(doc)
    b = _commit(doc, parents=[a])
    with doc.lock():
        assert doc.cas(MAIN, None, b)
    assert doc.log(MAIN) == [b, a]


# ---------------------------------------------------------------- refs

def test_ref_writes_need_the_lock(doc):
    c = _commit(doc)
    with pytest.raises(LockRequired):
        doc.cas(MAIN, None, c)
    with pytest.raises(LockRequired):
        doc.create_ref("refs/proposals/p-1", c)


def test_cas_semantics(doc):
    a, b, x = _commit(doc), _commit(doc, summary="b"), _commit(doc, summary="x")
    with doc.lock():
        assert doc.cas(MAIN, None, a)
        assert not doc.cas(MAIN, None, b)           # exists already
        assert not doc.cas(MAIN, x, b)              # points elsewhere
        assert doc.cas(MAIN, a, b)
        assert doc.create_ref("refs/proposals/p-1", a)
        assert not doc.create_ref("refs/proposals/p-1", b)
    assert doc.ref(MAIN) == b
    assert doc.refs("refs/proposals") == {"refs/proposals/p-1": a}


def test_cas_refuses_unknown_commits_and_bad_names(doc):
    with doc.lock():
        with pytest.raises(DocumentError):
            doc.cas(MAIN, None, "1" * 40)
        c = _commit(doc)
        for bad in ["heads/main", "refs/../x", "refs/a.lock", "refs/a//b", "refs/"]:
            with pytest.raises(DocumentError):
                doc.cas(bad, None, c)


def test_lock_is_exclusive_and_times_out(tmp_path, doc):
    holder = _spawn("""
        import sys, time
        from satzbau.store import Document
        d = Document(sys.argv[1])
        with d.lock():
            print("held", flush=True)
            time.sleep(3)
    """, str(doc.path))
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "held"
    started = time.monotonic()
    with pytest.raises(DocumentBusy):
        with doc.lock(timeout=0.3):
            pass
    assert time.monotonic() - started < 2
    holder.wait(timeout=10)
    with doc.lock(timeout=5):                        # free again
        pass


def test_lock_is_not_reentrant_on_one_object(doc):
    with doc.lock():
        with pytest.raises(DocumentError):
            with doc.lock():
                pass


RACE = """
    import sys, time, json
    from pathlib import Path
    from satzbau.store import Document
    path, base, mode, n = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    d = Document(path)
    mine = d.write_commit({"who.json": {"n": int(n)}}, [base] if base != "-" else [], "racer " + n)
    go = Path(path) / "go"
    while not go.exists():
        time.sleep(0.001)
    with d.lock(timeout=60):
        if mode == "cas":
            won = d.cas("refs/heads/main", base, mine)
        else:
            won = d.create_ref("refs/proposals/p-1", mine)
    print(json.dumps({"won": won, "commit": mine}))
"""


@pytest.mark.parametrize("mode", ["cas", "create"])
def test_racing_processes_one_winner(doc, mode):
    base = _commit(doc, summary="base")
    with doc.lock():
        assert doc.cas(MAIN, None, base)
    procs = [_spawn(RACE, str(doc.path), base, mode, str(i)) for i in range(16)]
    time.sleep(0.5)
    (doc.path / "go").touch()
    results = []
    for p in procs:
        out, err = p.communicate(timeout=60)
        assert p.returncode == 0, err
        results.append(json.loads(out))
    winners = [r for r in results if r["won"]]
    assert len(winners) == 1
    ref = MAIN if mode == "cas" else "refs/proposals/p-1"
    assert doc.ref(ref) == winners[0]["commit"]


# ---------------------------------------------------------------- crashes

def test_writer_killed_holding_the_lock_does_not_block(doc):
    """A process dies inside `lock()` (SIGKILL): the OS releases the flock."""
    _run("""
        import os, sys
        from satzbau.store import Document
        d = Document(sys.argv[1])
        with d.lock():
            os._exit(9)
    """, str(doc.path))
    with doc.lock(timeout=2):
        pass


def test_stale_ref_lock_from_a_dead_writer_is_recovered(doc):
    """Killed between creating `main.lock` and renaming it: Dulwich alone would
    refuse the ref forever (FileLocked) - under the document lock it is stale."""
    a = _commit(doc)
    b = _commit(doc, parents=[a])
    with doc.lock():
        assert doc.cas(MAIN, None, a)
    (doc.path / "refs" / "heads" / "main.lock").write_bytes(b"half-written")
    (doc.path / "refs" / "proposals").mkdir(parents=True, exist_ok=True)
    (doc.path / "refs" / "proposals" / "p-2.lock").write_bytes(b"")
    with doc.lock():
        assert doc.cas(MAIN, a, b)
        assert doc.create_ref("refs/proposals/p-2", a)
    assert doc.ref(MAIN) == b
    assert not (doc.path / "refs" / "heads" / "main.lock").exists()


def test_killed_after_objects_before_ref_leaves_the_ref(doc):
    """Objects written, process killed before the ref moves: the ref is
    unchanged, the orphan commit harmless; a retry moves it."""
    a = _commit(doc)
    with doc.lock():
        assert doc.cas(MAIN, None, a)
    r = _run("""
        import os, sys
        from satzbau.store import Document
        d = Document(sys.argv[1])
        c = d.write_commit({"a.json": {"x": 2}}, [sys.argv[2]], "orphan")
        print(c, flush=True)
        with d.lock():
            os._exit(9)
    """, str(doc.path), a)
    orphan = r.stdout.strip()
    assert doc.ref(MAIN) == a
    assert doc.read_json(orphan, "a.json") == {"x": 2}
    with doc.lock():
        assert doc.cas(MAIN, a, orphan)


def test_reopen_sees_written_state(tmp_path):
    d = Document.create(tmp_path / "d.git")
    c = _commit(d)
    with d.lock():
        d.cas(MAIN, None, c)
    d.close()
    assert Document(tmp_path / "d.git").ref(MAIN) == c
    with pytest.raises(DocumentError):
        Document.create(tmp_path / "d.git")
    with pytest.raises(DocumentError):
        Document(tmp_path / "nothing")


# ---------------------------------------------------------------- sources

def test_sources_round_trip_and_idempotent(tmp_path):
    s = SourceStore(tmp_path / "src")
    data = "Labor: CRP 12 mg/l".encode()
    d = s.put(data)
    assert d == canonical.sha256(data)
    assert s.put(data) == d
    assert s.get(d) == data and s.has(d)
    assert not list((tmp_path / "src").rglob(".tmp-*"))


@pytest.mark.parametrize("bad", ["sha256:../../etc/passwd", "sha256:" + "A" * 64, "sha256:" + "a" * 63,
                                 "md5:" + "a" * 64, "a" * 64, "", None])
def test_sources_refuse_bad_addresses(tmp_path, bad):
    s = SourceStore(tmp_path / "src")
    for op in (s.get, s.has, s.delete):
        with pytest.raises(InvalidDigest):
            op(bad)


def test_sources_detect_changed_bytes_and_delete(tmp_path):
    s = SourceStore(tmp_path / "src")
    d = s.put(b"original")
    s._path(d).write_bytes(b"changed")
    with pytest.raises(SourceCorrupt):
        s.get(d)
    assert s.delete(d) and not s.delete(d)
    with pytest.raises(SourceMissing):
        s.get(d)
