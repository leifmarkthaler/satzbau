"""A document's state at one revision, and how it is laid out in a git tree.

The state is plain data; `to_files` / `from_files` give the tree of a
revision (canonical JSON, so equal states give equal trees):

    document.json              {"id", "title", "template", "schema"}
    blocks/order.json          ["b_...", ...]
    blocks/<b>.json            {"key", "title", "text", "text_hash", "authorship"}
    bindings/<b>.json          [{"id", "claim_version", "start", "end", "context", "status", "patch"}]
    claims/<cl>/claim.json     {"label", "withdrawn"}
    claims/<cl>/v<n>.json      {"statement", "qualifiers", "derived_from", "patch", "execution"}
    evidence/<ev>.json         {"claim_version", "source", "locator", "relation", "patch", "execution"}
    relations/<rl>.json        {"from", "to", "relation", "patch"}
    sources.json               {"sha256:...": {"name", "media_type"}}

Evidence holds no copied excerpt: it is resolved from the source by its
locator, so deleting a source's bytes removes its text from every trace (D16).

Agent work arrives with an `ExecutionRef` - the Gleitzeit run, task and
attempt that produced it and the digest of the value Satzbau consumed
(`result_digest` = Gleitzeit's own value digest, D14). It is stored with every
claim version and evidence link it produced, so a trace names the run
without walking history.
"""

import copy
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import canonical

SCHEMA = 1

_ID = {
    "block": re.compile(r"^b_[a-z0-9]{1,32}$"),
    "claim": re.compile(r"^cl_[a-z0-9]{1,32}$"),
    "binding": re.compile(r"^bd_[a-z0-9]{1,32}$"),
    "evidence": re.compile(r"^ev_[a-z0-9]{1,32}$"),
    "relation": re.compile(r"^rl_[a-z0-9]{1,32}$"),
    "patch": re.compile(r"^p_[a-z0-9]{1,32}$"),
    "review": re.compile(r"^rv_[a-z0-9]{1,32}$"),
}
_PREFIX = {"block": "b_", "claim": "cl_", "binding": "bd_", "evidence": "ev_", "relation": "rl_", "patch": "p_",
           "review": "rv_"}
_VERSION_REF = re.compile(r"^(cl_[a-z0-9]{1,32})/v([1-9][0-9]*)$")
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


def new_id(kind: str) -> str:
    """A fresh id (`b_`, `cl_`, `bd_`, `ev_`, `rl_`, `p_` + 12 hex). Ids are
    allocated when a patch is built, never derived from a commit (D8)."""
    return _PREFIX[kind] + uuid.uuid4().hex[:12]


def check_id(kind: str, value: str) -> str:
    if not isinstance(value, str) or not _ID[kind].match(value):
        raise ValueError(f"not a {kind} id: {value!r}")
    return value


def parse_version(ref: str):
    """`cl_x/v2` -> ("cl_x", 2)."""
    m = _VERSION_REF.match(ref) if isinstance(ref, str) else None
    if not m:
        raise ValueError(f"not a claim version: {ref!r}")
    return m.group(1), int(m.group(2))


def is_digest(value: Any) -> bool:
    return isinstance(value, str) and bool(_DIGEST.match(value))


def text_hash(text: str) -> str:
    return canonical.sha256(text.encode("utf-8"))


def normalize_statement(statement: str) -> str:
    return " ".join(statement.split())


class ExecutionRef(BaseModel):
    """What produced agent work: a Gleitzeit run's task attempt (D14)."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_id: str = Field(min_length=1)
    task_key: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    result_digest: str

    @field_validator("result_digest")
    @classmethod
    def _digest(cls, v: str) -> str:
        if not _DIGEST.match(v):
            raise ValueError("result_digest is sha256:<64 hex> (Gleitzeit's value digest)")
        return v


class Actor(BaseModel):
    """Who a patch is from. Declared, not checked, until identities exist
    (Gleitzeit 0.6.0, D19) - `checked` stays False in 0.1."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[A-Za-z0-9_.@-]{1,64}$")
    kind: Literal["human", "agent", "service"]
    checked: bool = False

    @field_validator("checked")
    @classmethod
    def _not_self_declared(cls, v: bool) -> bool:
        # Nothing checks identities yet (D19): an actor that declares itself
        # checked would make an approval look identity-checked. Refused until
        # Satzbau checks identities itself (with Gleitzeit's identities).
        if v:
            raise ValueError("identities are not checked yet - an actor cannot declare itself checked")
        return v

    @property
    def origin(self) -> str:
        return {"human": "human", "agent": "agent", "service": "unknown"}[self.kind]


@dataclass
class DocState:
    document: Dict[str, Any]
    order: List[str] = field(default_factory=list)
    blocks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    bindings: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    claims: Dict[str, Dict[str, Any]] = field(default_factory=dict)       # {label, withdrawn, versions: [...]}
    evidence: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    relations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    sources: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def new(cls, doc_id: str, title: str, template: Optional[str] = None) -> "DocState":
        if not re.match(r"^[A-Za-z0-9_-]{1,64}$", doc_id or ""):
            raise ValueError(f"not a document id: {doc_id!r}")
        return cls(document={"id": doc_id, "title": title, "template": template, "schema": SCHEMA})

    def copy(self) -> "DocState":
        return copy.deepcopy(self)

    # -------------------------------------------------------------- queries

    def latest(self, claim: str) -> int:
        return len(self.claims[claim]["versions"])

    def version(self, ref: str) -> Dict[str, Any]:
        claim, n = parse_version(ref)
        if claim not in self.claims or not 1 <= n <= self.latest(claim):
            raise KeyError(ref)
        return self.claims[claim]["versions"][n - 1]

    def block_by_key(self, key: str) -> Optional[str]:
        return next((b for b, blk in self.blocks.items() if blk["key"] == key), None)

    def find_claim(self, statement: str, qualifiers: Mapping[str, Any]) -> Optional[str]:
        """The claim whose latest version says the same - equal statement (after
        whitespace normalisation) AND equal qualifiers (D11). Not withdrawn."""
        wanted = (normalize_statement(statement), canonical.dumps(dict(qualifiers)))
        for cl, c in self.claims.items():
            v = c["versions"][-1]
            if not c["withdrawn"] and (normalize_statement(v["statement"]),
                                       canonical.dumps(v["qualifiers"])) == wanted:
                return cl
        return None

    def binding(self, binding_id: str):
        for block, items in self.bindings.items():
            for b in items:
                if b["id"] == binding_id:
                    return block, b
        return None

    def ids(self) -> set:
        """Every id in use (blocks, claims, bindings, evidence, relations)."""
        out = set(self.blocks) | set(self.claims) | set(self.evidence) | set(self.relations)
        out |= {b["id"] for items in self.bindings.values() for b in items}
        return out

    # -------------------------------------------------------------- tree

    def to_files(self) -> Dict[str, Any]:
        files: Dict[str, Any] = {"document.json": self.document, "blocks/order.json": self.order,
                                 "sources.json": self.sources}
        for b, blk in self.blocks.items():
            files[f"blocks/{b}.json"] = dict(blk, text_hash=text_hash(blk["text"]))
            if self.bindings.get(b):
                files[f"bindings/{b}.json"] = sorted(self.bindings[b], key=lambda x: (x["start"], x["id"]))
        for cl, c in self.claims.items():
            files[f"claims/{cl}/claim.json"] = {"label": c["label"], "withdrawn": c["withdrawn"]}
            for n, v in enumerate(c["versions"], 1):
                files[f"claims/{cl}/v{n}.json"] = v
        for ev, e in self.evidence.items():
            files[f"evidence/{ev}.json"] = e
        for rl, r in self.relations.items():
            files[f"relations/{rl}.json"] = r
        return files

    @classmethod
    def from_files(cls, files: Mapping[str, bytes]) -> "DocState":
        data = {path: canonical.loads(raw) for path, raw in files.items()}
        state = cls(document=data["document.json"], order=data.get("blocks/order.json", []),
                    sources=data.get("sources.json", {}))
        if state.document.get("schema") != SCHEMA:
            raise ValueError(f"document schema {state.document.get('schema')} is not {SCHEMA}")
        versions: Dict[str, Dict[int, Any]] = {}
        for path, value in data.items():
            parts = path[:-len(".json")].split("/")
            if parts[0] == "blocks" and parts[1] != "order":
                state.blocks[parts[1]] = {k: v for k, v in value.items() if k != "text_hash"}
                if value["text_hash"] != text_hash(value["text"]):
                    raise ValueError(f"block {parts[1]}: text_hash does not match its text")
            elif parts[0] == "bindings":
                state.bindings[parts[1]] = value
            elif parts[0] == "claims" and parts[2] == "claim":
                state.claims.setdefault(parts[1], {"versions": []}).update(value)
            elif parts[0] == "claims":
                versions.setdefault(parts[1], {})[int(parts[2][1:])] = value
            elif parts[0] == "evidence":
                state.evidence[parts[1]] = value
            elif parts[0] == "relations":
                state.relations[parts[1]] = value
        for cl, vs in versions.items():
            if sorted(vs) != list(range(1, len(vs) + 1)):
                raise ValueError(f"claim {cl}: versions are not 1..n")
            state.claims[cl]["versions"] = [vs[n] for n in sorted(vs)]
        state.validate()
        return state

    def validate(self) -> None:
        """Every invariant `apply` keeps, checked on a state from elsewhere (a
        loaded or imported revision): ids of their kind and unique, block order,
        authorship covering each text, bindings inside their text and pointing
        to existing claim versions, evidence to existing claim versions and
        listed sources, relations to existing claims. ValueError names the first
        violation."""
        def bad(msg: str) -> None:
            raise ValueError(f"inconsistent document state: {msg}")
        from .edits import check_coverage
        if sorted(self.order) != sorted(self.blocks) or len(set(self.order)) != len(self.order):
            bad("blocks/order.json does not list exactly the blocks")
        seen: set = set()

        def unique(kind: str, value: str) -> None:
            try:
                check_id(kind, value)
            except ValueError as e:
                bad(str(e))
            if value in seen:
                bad(f"id {value} is used twice")
            seen.add(value)
        keys = [blk["key"] for blk in self.blocks.values()]
        if len(set(keys)) != len(keys):
            bad("two blocks share a key")
        for b, blk in self.blocks.items():
            unique("block", b)
            try:
                check_coverage(blk["text"], blk["authorship"])
            except AssertionError as e:
                bad(f"block {b}: {e}")
        for cl, c in self.claims.items():
            unique("claim", cl)
            if not c["versions"]:
                bad(f"claim {cl} has no version")
        for b, items in self.bindings.items():
            if b not in self.blocks:
                bad(f"bindings of a block that does not exist: {b}")
            n = len(self.blocks[b]["text"])
            for x in items:
                unique("binding", x["id"])
                if not (0 <= x["start"] < x["end"] <= n and 0 <= x["context"][0] <= x["start"]
                        and x["end"] <= x["context"][1] <= n):
                    bad(f"binding {x['id']}: its span or context lies outside block {b}'s text")
                if x["status"] not in ("current", "stale"):
                    bad(f"binding {x['id']}: unknown status {x['status']!r}")
                try:
                    self.version(x["claim_version"])
                except (KeyError, ValueError):
                    bad(f"binding {x['id']}: no claim version {x['claim_version']}")
        for ev, e in self.evidence.items():
            unique("evidence", ev)
            try:
                self.version(e["claim_version"])
            except (KeyError, ValueError):
                bad(f"evidence {ev}: no claim version {e['claim_version']}")
            if e["source"] not in self.sources:
                bad(f"evidence {ev}: source {e['source']} is not listed")
            loc = e["locator"]
            if not 0 <= loc["start"] < loc["end"]:
                bad(f"evidence {ev}: empty or negative locator")
        for d in self.sources:
            if not is_digest(d):
                bad(f"not a source address: {d!r}")
        for rl, r in self.relations.items():
            unique("relation", rl)
            if r["from"] not in self.claims or r["to"] not in self.claims or r["from"] == r["to"]:
                bad(f"relation {rl}: its claims do not exist or are one")
