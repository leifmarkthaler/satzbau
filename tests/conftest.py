"""A Gleitzeit of the tests' own, in Docker - for the adapter tests (step 6+).

Two containers on a network of their own: Redis and `gleitzeit serve` from
the Gleitzeit image (default `gleitzeit:0.5.5`, the version Satzbau is tested
with; SATZBAU_GLEITZEIT_IMAGE to change it). Nothing is shared with the host's
Gleitzeit: no Redis, no `~/.gleitzeit`, no processes the host can see (Gleitzeit's
own commands look for its processes by name and for the compose project
`gleitzeit` - neither matches). Every container and the network is named
`satzbau-test-<random>`, labelled `satzbau.test`, and removed afterwards. The API
is published on 127.0.0.1 only, on a free port; no UI.

Without Docker or the image the tests that need it are skipped. To use a
running Gleitzeit instead: SATZBAU_GLEITZEIT_URL and SATZBAU_GLEITZEIT_TOKEN.
"""

import os
import secrets
import shutil
import socket
import subprocess
import time
import urllib.request

import pytest

IMAGE = os.environ.get("SATZBAU_GLEITZEIT_IMAGE", "gleitzeit:0.5.5")
REDIS_IMAGE = "redis:7-alpine"
LABEL = "satzbau.test"


def _docker(*args: str, check: bool = True) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=120)
    if check and r.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _up(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health/live", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


@pytest.fixture(scope="session")
def gleitzeit_server():
    if os.environ.get("SATZBAU_GLEITZEIT_URL"):
        yield os.environ["SATZBAU_GLEITZEIT_URL"], os.environ.get("SATZBAU_GLEITZEIT_TOKEN", "")
        return
    if not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        pytest.skip("Docker is not available")
    for image in (IMAGE, REDIS_IMAGE):
        if not _docker("images", "-q", image, check=False):
            pytest.skip(f"Docker image {image} is not there (build Gleitzeit's image or set SATZBAU_GLEITZEIT_IMAGE)")
    name = f"satzbau-test-{secrets.token_hex(4)}"
    token = secrets.token_hex(16)
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    labels = ["--label", f"{LABEL}=1"]
    try:
        _docker("network", "create", *labels, name)
        _docker("run", "-d", "--name", f"{name}-redis", "--network", name, "--network-alias", "redis",
                *labels, REDIS_IMAGE)
        _docker("run", "-d", "--name", f"{name}-gleitzeit", "--network", name, *labels, "--init",
                "--add-host", "host.docker.internal:host-gateway",          # reaches the test source endpoint
                "-e", "REDIS_URL=redis://redis:6379", "-e", f"GLEITZEIT_API_TOKEN={token}",
                "-e", "GLEITZEIT_LABELS=test", "-e", "GLEITZEIT_NODE_ID=satzbau-test",
                "-p", f"127.0.0.1:{port}:8000", IMAGE, "gleitzeit", "serve", "--api-host", "0.0.0.0", "--no-ui")
        deadline = time.monotonic() + 90
        while not _up(url):
            state = _docker("inspect", "-f", "{{.State.Status}}", f"{name}-gleitzeit", check=False)
            if state != "running" or time.monotonic() > deadline:
                logs = _docker("logs", "--tail", "30", f"{name}-gleitzeit", check=False)
                raise RuntimeError(f"gleitzeit did not start ({state}):\n{logs}")
            time.sleep(0.5)
        time.sleep(3)                                          # the workers register
        yield url, token
    finally:
        for suffix in ("gleitzeit", "redis"):
            _docker("rm", "-f", f"{name}-{suffix}", check=False)
        _docker("network", "rm", name, check=False)


# where the Gleitzeit under test reaches a source endpoint served on this machine
SOURCES_HOST = os.environ.get("SATZBAU_SOURCES_HOST", "host.docker.internal")


@pytest.fixture
def serve_sources():
    """Serve a source store to the Gleitzeit under test: serve(store) -> base URL
    as Gleitzeit reaches it. Development mode (no authorization) - synthetic
    test data, bound to 127.0.0.1, stopped after the test."""
    from satzbau.sources_server import create_app, serve_in_thread
    running = []

    def serve(store, media_type="text/plain", app=None):
        app = app or create_app(store, media_types=lambda d: media_type, development_unauthenticated=True)
        r = serve_in_thread(app)
        running.append(r)
        return f"http://{SOURCES_HOST}:{r.port}"
    yield serve
    for r in running:
        r.stop()
