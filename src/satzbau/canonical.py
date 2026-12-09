"""Canonical JSON (RFC 8785) and SHA-256 digests.

One encoding for everything Satzbau stores or seals: the same value always
gives the same bytes, so its digest can be recomputed by anyone. The public
`rfc8785` package does the encoding - Satzbau does not import Gleitzeit's
internal canonical module (decision log D1).
"""

import hashlib
import json
from typing import Any

import rfc8785

DIGEST_PREFIX = "sha256:"


def dumps(value: Any) -> bytes:
    """The RFC 8785 bytes of a JSON value. NaN, infinities and integers that
    are not exact doubles are refused (rfc8785 raises)."""
    return rfc8785.dumps(value)


def loads(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


def sha256(data: bytes) -> str:
    """`sha256:<64 hex>` of bytes."""
    return DIGEST_PREFIX + hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    """`sha256:<64 hex>` of a value's canonical JSON."""
    return sha256(dumps(value))
