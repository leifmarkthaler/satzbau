"""One document = one bare git repository (Dulwich).

- Files are written as canonical JSON (or given bytes) into a tree; a commit
  carries its metadata as trailers (`Satzbau-Patch: p-...`).
- Every ref write happens under the document's lock (`with doc.lock():`), an
  `flock` on a file in the repository. The operating system releases it when
  its process dies, so a crashed writer never blocks the document.
- Ref writes are compare-and-set (`cas`) or create-only (`create_ref`). Dulwich
  writes a ref through `<ref>.lock`; a process killed between creating and
  renaming it leaves that file, and Dulwich then refuses the ref for good
  (FileLocked). Since all writers hold the document lock, a `.lock` file found
  while holding it is from a dead writer: it is removed and the write retried
  once (decision log D21).
- Reads need no lock: a ref is replaced by a rename, a reader sees the old or
  the new commit.
"""

import errno
import fcntl
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Union

from dulwich.file import FileLocked
from dulwich.objects import Blob, Commit, Tree
from dulwich.repo import Repo

from .. import canonical

LOCK_FILE = "satzbau.lock"
FILE_MODE = 0o100644

_SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
_TRAILER_KEY = re.compile(r"^[A-Za-z][A-Za-z0-9-]*$")
_REF = re.compile(r"^refs/[A-Za-z0-9_][A-Za-z0-9_./-]*$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


class DocumentError(Exception):
    pass


class DocumentBusy(DocumentError):
    """The document's lock was not free within the timeout."""


class LockRequired(DocumentError):
    """A ref write outside `with doc.lock():`."""


class InvalidPath(DocumentError):
    pass


def _check_path(path: str) -> List[str]:
    parts = path.split("/")
    if not path or any(not _SEGMENT.match(p) or p in (".", "..") or p.endswith(".lock") for p in parts):
        raise InvalidPath(f"not a document path: {path!r}")
    return parts


def _check_ref(ref: str) -> bytes:
    if not _REF.match(ref) or ".." in ref or "//" in ref or ref.endswith((".lock", "/")):
        raise DocumentError(f"not a ref name: {ref!r}")
    return ref.encode()


def _check_id(commit_id: str) -> bytes:
    if not isinstance(commit_id, str) or not _HEX40.match(commit_id):
        raise DocumentError(f"not a commit id: {commit_id!r}")
    return commit_id.encode()


def format_message(summary: str, trailers: Mapping[str, str]) -> bytes:
    """`summary`, a blank line, then one `Key: value` line per trailer (sorted)."""
    if "\n" in summary or not summary.strip():
        raise DocumentError("a commit summary is one non-empty line")
    lines = [summary.strip()]
    if trailers:
        lines.append("")
        for key in sorted(trailers):
            value = str(trailers[key])
            if not _TRAILER_KEY.match(key) or "\n" in value or "\r" in value:
                raise DocumentError(f"invalid trailer {key!r}: {value!r}")
            lines.append(f"{key}: {value}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def parse_trailers(message: bytes) -> Dict[str, str]:
    """The trailers of a commit message written by `format_message`."""
    text = message.decode("utf-8")
    paragraphs = text.strip("\n").split("\n\n")
    if len(paragraphs) < 2:
        return {}
    out = {}
    for line in paragraphs[-1].split("\n"):
        key, sep, value = line.partition(": ")
        if not sep or not _TRAILER_KEY.match(key):
            return {}                       # not a trailer block
        out[key] = value
    return out


class Document:
    """A document's repository. `Document.create(path)` / `Document(path)`."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        try:
            self.repo = Repo(str(self.path))
        except Exception as e:
            raise DocumentError(f"no document repository at {self.path}: {e}") from None
        if not self.repo.bare:
            raise DocumentError(f"{self.path} is not a bare repository")
        self._lock_fd: Optional[int] = None

    @classmethod
    def create(cls, path: Union[str, Path]) -> "Document":
        path = Path(path)
        if path.exists() and any(path.iterdir()):
            raise DocumentError(f"{path} exists and is not empty")
        path.mkdir(parents=True, exist_ok=True)
        repo = Repo.init_bare(str(path))
        repo.refs.set_symbolic_ref(b"HEAD", b"refs/heads/main")    # git tools read the document's main
        repo.close()
        return cls(path)

    def close(self) -> None:
        self.repo.close()

    # ------------------------------------------------------------------ lock

    @contextmanager
    def lock(self, timeout: float = 30.0) -> Iterator["Document"]:
        """The document's lock (exclusive, across processes). Not reentrant."""
        if self._lock_fd is not None:
            raise DocumentError("the document lock is held already by this object")
        fd = os.open(self.path / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
        deadline = time.monotonic() + timeout
        delay = 0.005
        try:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as e:
                    if e.errno not in (errno.EAGAIN, errno.EACCES):
                        raise
                    if time.monotonic() >= deadline:
                        raise DocumentBusy(f"document {self.path} is locked by another writer") from None
                    time.sleep(delay)
                    delay = min(delay * 2, 0.1)
        except BaseException:
            os.close(fd)
            raise
        self._lock_fd = fd
        try:
            yield self
        finally:
            self._lock_fd = None
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    @property
    def locked(self) -> bool:
        return self._lock_fd is not None

    def _require_lock(self) -> None:
        if self._lock_fd is None:
            raise LockRequired("ref writes need `with doc.lock():`")

    # ------------------------------------------------------------------ refs

    def ref(self, ref: str) -> Optional[str]:
        """The commit a ref points at, or None."""
        name = _check_ref(ref)
        try:
            return self.repo.refs[name].decode()
        except KeyError:
            return None

    def refs(self, prefix: str) -> Dict[str, str]:
        """{ref name: commit} of every ref under `prefix` (e.g. `refs/proposals/`)."""
        base = _check_ref(prefix.rstrip("/")) + b"/"
        return {(base + k).decode(): v.decode() for k, v in self.repo.refs.as_dict(base).items()}

    def _ref_write(self, fn, *args) -> bool:
        self._require_lock()
        for attempt in (1, 2):
            try:
                return bool(fn(*args))
            except FileLocked as e:
                # only a dead writer leaves it while we hold the document lock (D21)
                stale = e.args[1] if len(e.args) > 1 else None
                if attempt == 2 or not stale:
                    raise
                try:
                    os.unlink(stale if isinstance(stale, (str, bytes)) else str(stale))
                except FileNotFoundError:
                    pass
        return False

    def cas(self, ref: str, old: Optional[str], new: str) -> bool:
        """Point `ref` at `new` if it points at `old` now (`old=None`: if it
        does not exist). True if moved; False if it pointed elsewhere."""
        name = _check_ref(ref)
        target = _check_id(new)
        if target not in self.repo.object_store:
            raise DocumentError(f"no commit {new}")
        if old is None:
            return self._ref_write(self.repo.refs.add_if_new, name, target)
        return self._ref_write(self.repo.refs.set_if_equals, name, _check_id(old), target)

    def create_ref(self, ref: str, new: str) -> bool:
        """Create `ref` at `new` unless it exists. True if created."""
        return self.cas(ref, None, new)

    def delete_ref(self, ref: str, old: str) -> bool:
        """Remove `ref` if it points at `old`. True if removed."""
        name = _check_ref(ref)
        if self.ref(ref) != old:
            return False
        return self._ref_write(self.repo.refs.remove_if_equals, name, _check_id(old))

    # ------------------------------------------------------------------ objects

    def _write_tree(self, files: Mapping[str, Union[bytes, Any]]) -> bytes:
        root: Dict[str, Any] = {}
        for path, value in files.items():
            parts = _check_path(path)
            node = root
            for p in parts[:-1]:
                node = node.setdefault(p, {})
                if not isinstance(node, dict):
                    raise InvalidPath(f"{path!r}: a parent is a file")
            if parts[-1] in node:
                raise InvalidPath(f"{path!r}: given twice or is a directory")
            node[parts[-1]] = value if isinstance(value, bytes) else canonical.dumps(value)

        store = self.repo.object_store

        def build(node: Dict[str, Any]) -> bytes:
            tree = Tree()
            for name, value in node.items():
                if isinstance(value, dict):
                    tree.add(name.encode(), 0o040000, build(value))
                else:
                    blob = Blob.from_string(value)
                    store.add_object(blob)
                    tree.add(name.encode(), FILE_MODE, blob.id)
            store.add_object(tree)
            return tree.id

        return build(root)

    def write_commit(self, files: Mapping[str, Union[bytes, Any]], parents: Sequence[str],
                     summary: str, trailers: Optional[Mapping[str, str]] = None,
                     actor: str = "satzbau", when: Optional[int] = None) -> str:
        """Write the objects of a commit holding exactly `files` (a value that is
        not bytes is stored as canonical JSON). Moves no ref."""
        commit = Commit()
        commit.tree = self._write_tree(files)
        commit.parents = [_check_id(p) for p in parents]
        for p in commit.parents:
            if p not in self.repo.object_store:
                raise DocumentError(f"no parent commit {p.decode()}")
        if "<" in actor or ">" in actor or "\n" in actor or not actor.strip():
            raise DocumentError(f"invalid actor {actor!r}")
        ident = f"{actor.strip()} <{actor.strip()}@satzbau>".encode()
        commit.author = commit.committer = ident
        commit.author_time = commit.commit_time = int(time.time() if when is None else when)
        commit.author_timezone = commit.commit_timezone = 0
        commit.encoding = b"UTF-8"
        commit.message = format_message(summary, trailers or {})
        self.repo.object_store.add_object(commit)
        return commit.id.decode()

    def _commit(self, commit_id: str) -> Commit:
        try:
            obj = self.repo.object_store[_check_id(commit_id)]
        except KeyError:
            raise DocumentError(f"no commit {commit_id}") from None
        if not isinstance(obj, Commit):
            raise DocumentError(f"{commit_id} is not a commit")
        return obj

    def parents(self, commit_id: str) -> List[str]:
        return [p.decode() for p in self._commit(commit_id).parents]

    def trailers(self, commit_id: str) -> Dict[str, str]:
        return parse_trailers(self._commit(commit_id).message)

    def summary(self, commit_id: str) -> str:
        return self._commit(commit_id).message.decode("utf-8").split("\n", 1)[0]

    def files(self, commit_id: str) -> Dict[str, bytes]:
        """{path: bytes} of every file in a commit."""
        store = self.repo.object_store
        out: Dict[str, bytes] = {}
        for entry in store.iter_tree_contents(self._commit(commit_id).tree):
            out[entry.path.decode()] = store[entry.sha].as_raw_string()
        return out

    def read(self, commit_id: str, path: str) -> Optional[bytes]:
        """One file of a commit, or None."""
        _check_path(path)
        store = self.repo.object_store
        tree = store[self._commit(commit_id).tree]
        for part in path.split("/"):
            try:
                _, sha = tree[part.encode()]
            except KeyError:
                return None
            tree = store[sha]
        return tree.as_raw_string() if isinstance(tree, Blob) else None

    def read_json(self, commit_id: str, path: str) -> Any:
        data = self.read(commit_id, path)
        return None if data is None else canonical.loads(data)

    def log(self, ref_or_commit: str, first_parent: bool = True) -> List[str]:
        """Commits from a ref or commit back to the root (first parents by default)."""
        start = ref_or_commit if _HEX40.match(ref_or_commit) else self.ref(ref_or_commit)
        out: List[str] = []
        current = start
        while current:
            out.append(current)
            parents = self.parents(current)
            if not parents:
                break
            if not first_parent and len(parents) > 1:
                raise DocumentError("only first-parent logs are supported")
            current = parents[0]
        return out
