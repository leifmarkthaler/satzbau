"""Export: the whole document as a git bundle, and a JSON view of it.

**The bundle** is a standard git bundle of every ref of the document -
`main`, open and closed proposals, the decisions and the reviews logs - so
nothing of its history is lost and plain `git` can verify, clone and read it
(`git bundle verify`, `git clone`, `git fsck`): the history can be checked
without Satzbau. Importing it into a new repository restores exactly those
refs over the same objects; trace, inventory and approval manifests come out
the same, byte for byte. Sources are not in the bundle (D3) - export them
separately if the receiver may have them.

**The JSON view** is a report, not an import format: the head's state, the
inventory, the trace of every block, the proposals with their decisions, the
reviews and receipts. It contains excerpts of the sources when they are
available - it shows document content; treat it like the document.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from dulwich.bundle import create_bundle_from_repo, read_bundle, write_bundle

from . import canonical
from .decisions import MAIN, decision, proposals, repository_id, state_at
from .reviews import REVIEWS, reviews
from .store import Document, DocumentError, SourceStore
from .trace import ExecutionCheck, inventory, trace

PREFIXES = ("refs/heads/", "refs/proposals/", "refs/closed/", "refs/meta/")


class ExportError(Exception):
    pass


def document_refs(doc: Document) -> Dict[str, str]:
    """Every ref the document consists of."""
    out: Dict[str, str] = {}
    for prefix in PREFIXES:
        out.update(doc.refs(prefix))
    return dict(sorted(out.items()))


def export_bundle(doc: Document, path: Union[str, Path]) -> Dict[str, str]:
    """Write the document as a git bundle; the refs it holds."""
    refs = document_refs(doc)
    if MAIN not in refs:
        raise ExportError("the document has no revision")
    bundle = create_bundle_from_repo(doc.repo, refs=[r.encode() for r in refs])
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write_bundle(f, bundle)
    tmp.replace(path)
    return refs


def import_bundle(path: Union[str, Path], target: Union[str, Path]) -> Document:
    """A new document repository from a bundle. The target must not exist."""
    with open(path, "rb") as f:
        bundle = read_bundle(f)
        if bundle.prerequisites:
            raise ExportError("the bundle is incremental (has prerequisites) - not a whole document")
        refs = {name.decode(): sha.decode() for name, sha in bundle.references.items()}
        if MAIN not in refs or not all(r.startswith(PREFIXES) for r in refs):
            raise ExportError(f"not a Satzbau document bundle: refs {sorted(refs)}")
        doc = Document.create(target)
        bundle.store_objects(doc.repo.object_store)
    missing = [r for r, sha in refs.items() if sha.encode() not in doc.repo.object_store]
    if missing:
        raise ExportError(f"the bundle lacks the commits of {missing}")
    with doc.lock():
        for ref, sha in refs.items():
            if not doc.create_ref(ref, sha):
                raise DocumentError(f"{ref} exists in the new repository")
    repository_id(doc)                       # the first commit carries it - or this is no document
    for revision in doc.log(MAIN):           # every revision loads and is consistent (DocState.validate)
        try:
            state_at(doc, revision)
        except (ValueError, KeyError) as e:
            raise ExportError(f"revision {revision} of the bundle is not a valid document state: {e}") from None
    return doc


def export_json(doc: Document, sources: SourceStore, check_execution: Optional[ExecutionCheck] = None) -> Dict[str, Any]:
    """A readable view of the document (a report - not an import format)."""
    head = doc.ref(MAIN)
    if not head:
        raise ExportError("the document has no revision")
    state = state_at(doc, head)
    blocks = [state.blocks[b]["key"] for b in state.order]
    props: List[Dict[str, Any]] = []
    for p in sorted(proposals(doc, include_closed=True), key=lambda p: p.id):
        d = decision(doc, p.id)
        props.append({"proposal": p.id, "commit": p.commit, "base": p.base, "open": p.open,
                      "decision": None if d is None else {"decision": d.decision, "actor": d.actor,
                                                          "reason": d.reason, "record": d.record,
                                                          "dropped": d.dropped}})
    rh = doc.ref(REVIEWS)
    receipts = ([canonical.loads(raw) for path, raw in sorted(doc.files(rh).items()) if path.startswith("receipts/")]
                if rh else [])
    return {"format": "satzbau-export", "schema": 1,
            "document": state.document, "repository": repository_id(doc),
            "head": head, "refs": document_refs(doc), "revisions": doc.log(MAIN),
            "state": {path: value for path, value in sorted(state.to_files().items())},
            "inventory": inventory(doc, head)["claims"],
            "traces": [trace(doc, key, sources, head, check_execution=check_execution) for key in blocks],
            "proposals": props, "reviews": reviews(doc), "receipts": receipts}


def write_json(view: Dict[str, Any], path: Union[str, Path]) -> None:
    """The JSON view as canonical JSON (the same view gives the same bytes)."""
    Path(path).write_bytes(canonical.dumps(view))
