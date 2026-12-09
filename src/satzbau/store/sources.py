"""Sources outside git, by the SHA-256 of their bytes (decision log D3).

Filesystem backend for 0.1: `<root>/sha256/<2 hex>/<62 hex>`. The address is
validated as exactly 64 lowercase hex digits before it becomes a path, so a
digest cannot name anything outside the store. Writes are atomic (a temporary
file in the same directory, fsync, rename); reads check the bytes against the
address. Deleting a source removes its bytes only (D16) - git keeps the digest.
"""

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Union

from ..canonical import DIGEST_PREFIX

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


class InvalidDigest(ValueError):
    pass


class SourceMissing(KeyError):
    pass


class SourceCorrupt(Exception):
    """The stored bytes do not match their address."""


class SourceStore:
    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)
        (self.root / "sha256").mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        if not isinstance(digest, str) or not _DIGEST.match(digest):
            raise InvalidDigest(f"not a source address: {digest!r}")
        hexdigest = digest[len(DIGEST_PREFIX):]
        return self.root / "sha256" / hexdigest[:2] / hexdigest[2:]

    def put(self, data: bytes) -> str:
        """Store bytes; their address. Storing the same bytes again changes nothing."""
        if not isinstance(data, bytes):
            raise TypeError("a source is bytes")
        digest = DIGEST_PREFIX + hashlib.sha256(data).hexdigest()
        path = self._path(digest)
        if path.exists():
            return digest
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise
        return digest

    def get(self, digest: str) -> bytes:
        path = self._path(digest)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise SourceMissing(digest) from None
        if DIGEST_PREFIX + hashlib.sha256(data).hexdigest() != digest:
            raise SourceCorrupt(f"source {digest}: its bytes do not match the address")
        return data

    def has(self, digest: str) -> bool:
        return self._path(digest).exists()

    def delete(self, digest: str) -> bool:
        """Remove a source's bytes. True if it was there."""
        try:
            self._path(digest).unlink()
            return True
        except FileNotFoundError:
            return False
