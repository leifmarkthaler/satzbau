"""The source endpoint: digest validation, verified bytes, fail-closed
authorization, nothing but the one route."""

import pytest
from fastapi.testclient import TestClient

from satzbau.sources_server import Unauthorized, create_app
from satzbau.store import SourceStore

TEXT = "Pflegebericht: Wunde reizlos.".encode()


@pytest.fixture
def store(tmp_path):
    return SourceStore(tmp_path / "sources")


def client(store, **kw):
    kw.setdefault("development_unauthenticated", True)
    return TestClient(create_app(store, media_types=lambda d: "text/plain", **kw), follow_redirects=False)


def test_serves_a_source_by_its_digest(store):
    digest = store.put(TEXT)
    r = client(store).get(f"/v1/sources/{digest}")
    assert r.status_code == 200 and r.content == TEXT
    assert r.headers["content-type"].startswith("text/plain") and r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path, status", [
    ("/v1/sources/sha256:" + "0" * 64, 404),                  # unknown
    ("/v1/sources/sha256:" + "A" * 64, 400),                  # not lowercase hex
    ("/v1/sources/sha256:abc", 400),                          # too short
    ("/v1/sources/sha256:..%2F..%2Fsecrets", 404),            # traversal: does not even match the route
    ("/v1/sources/md5:" + "0" * 32, 400),
    ("/v1/sources/", 404),                                    # no listing
    ("/v1/sources", 404),
    ("/docs", 404), ("/openapi.json", 404),                   # nothing else
])
def test_refuses_everything_else(store, path, status):
    r = client(store).get(path)
    assert r.status_code == status and not r.is_redirect


def test_corrupt_bytes_are_never_served(store):
    digest = store.put(TEXT)
    store._path(digest).write_bytes(b"other bytes")
    r = client(store).get(f"/v1/sources/{digest}")
    assert r.status_code == 500 and b"other" not in r.content


def test_deleted_source_is_404(store):
    digest = store.put(TEXT)
    store.delete(digest)
    assert client(store).get(f"/v1/sources/{digest}").status_code == 404


def test_fails_closed_without_an_authorizer(store):
    with pytest.raises(Unauthorized):
        create_app(store)
    digest = store.put(TEXT)
    deny = client(store, authorizer=lambda request, d: False, development_unauthenticated=False)
    assert deny.get(f"/v1/sources/{digest}").status_code == 403
    seen = []
    allow = client(store, authorizer=lambda request, d: seen.append(d) or True, development_unauthenticated=False)
    assert allow.get(f"/v1/sources/{digest}").status_code == 200 and seen == [digest]
