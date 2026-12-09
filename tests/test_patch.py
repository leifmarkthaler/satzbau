"""Step 2 - model and patches: operations, their checks, the tree of a revision."""

import pytest
from pydantic import ValidationError

from satzbau import canonical
from satzbau.model import DocState, ExecutionRef, text_hash
from satzbau.patch import Patch, PatchError, apply
from satzbau.store import Document, SourceStore

HUMAN = {"id": "dr_a", "kind": "human"}
AGENT = {"id": "clinical_writer", "kind": "agent"}
SOURCE = "Verlauf: Erstmobilisation am 1. postoperativen Tag. CRP 12 mg/l.".encode()


def execution(**kw):
    return dict({"run_id": "workflow-1", "task_key": "draft", "task_id": "t-1", "attempt": 1,
                 "result_digest": canonical.digest({"text": "..."})}, **kw)


def patch(ops, pid="p_1", actor=HUMAN, **kw):
    return Patch.model_validate(dict({"id": pid, "base": None, "actor": actor, "reason": "test",
                                      "operations": ops}, **kw))


@pytest.fixture
def sources(tmp_path):
    store = SourceStore(tmp_path / "sources")
    digest = store.put(SOURCE)
    return store, digest


def text_of(store):
    return lambda d: store.get(d).decode("utf-8")


def build(sources):
    store, digest = sources
    state = DocState.new("doc_01", "Entlassbrief")
    text = "Die Erstmobilisation erfolgte am 1. postoperativen Tag. Entzündungswerte rückläufig."
    p = patch([
        {"op": "add_block", "block": "b_course", "key": "clinical_course", "title": "Verlauf"},
        {"op": "add_source", "source": digest, "name": "verlauf.txt"},
        {"op": "add_claim", "claim": "cl_mob", "label": "mobilisation",
         "statement": "Erstmobilisation am 1. postoperativen Tag", "qualifiers": {"day": 1}},
        {"op": "add_evidence", "evidence": "ev_1", "claim_version": "cl_mob/v1", "source": digest,
         "quote": "Erstmobilisation am 1. postoperativen Tag", "relation": "supports"},
        {"op": "set_text", "block": "b_course", "text": text, "expected_text_hash": text_hash(""),
         "bindings": [{"binding": "bd_1", "claim_version": "cl_mob/v1",
                       "quote": "Erstmobilisation erfolgte am 1. postoperativen Tag"}]},
    ], actor=AGENT, execution=execution())
    return apply(state, patch_obj := p, text_of(store)).state, patch_obj


def test_a_document_is_built_by_one_agent_patch(sources):
    state, p = build(sources)
    blk = state.blocks["b_course"]
    assert blk["authorship"] == [{"start": 0, "end": len(blk["text"]), "origin": "agent",
                                  "actor": "clinical_writer", "patch": "p_1", "basis": "explicit"}]
    (b,) = state.bindings["b_course"]
    assert blk["text"][b["start"]:b["end"]] == "Erstmobilisation erfolgte am 1. postoperativen Tag"
    ev = state.evidence["ev_1"]
    assert SOURCE.decode()[ev["locator"]["start"]:ev["locator"]["end"]] == "Erstmobilisation am 1. postoperativen Tag"
    # the Gleitzeit execution travels with what it produced (D14)
    assert state.claims["cl_mob"]["versions"][0]["execution"] == p.execution.model_dump()
    assert ev["execution"]["run_id"] == "workflow-1"


def test_apply_is_pure():
    state = DocState.new("doc_01", "x")
    before = state.copy()
    apply(state, patch([{"op": "add_block", "block": "b_1", "key": "a"}]))
    assert state == before


def test_tree_round_trip_and_equal_states_give_equal_trees(tmp_path, sources):
    state, _ = build(sources)
    doc = Document.create(tmp_path / "d.git")
    c1 = doc.write_commit(state.to_files(), [], "r1")
    assert DocState.from_files(doc.files(c1)) == state
    c2 = doc.write_commit(DocState.from_files(doc.files(c1)).to_files(), [], "r1")
    assert doc._commit(c1).tree == doc._commit(c2).tree


def test_changed_text_on_disk_is_detected(sources):
    state, _ = build(sources)
    files = {k: canonical.dumps(v) for k, v in state.to_files().items()}
    blk = canonical.loads(files["blocks/b_course.json"])
    blk["text"] = blk["text"].replace("1.", "2.")
    files["blocks/b_course.json"] = canonical.dumps(blk)
    with pytest.raises(ValueError, match="text_hash"):
        DocState.from_files(files)


def test_human_correction_after_agent_draft(sources):
    state, _ = build(sources)
    text = state.blocks["b_course"]["text"]
    out = apply(state, patch([
        {"op": "revise_claim", "claim": "cl_mob", "version": 1,
         "statement": "Erstmobilisation am 2. postoperativen Tag", "qualifiers": {"day": 2}},
        {"op": "set_text", "block": "b_course", "text": text.replace("am 1.", "am 2."),
         "expected_text_hash": text_hash(text),
         "bindings": [{"binding": "bd_2", "claim_version": "cl_mob/v2",
                       "quote": "Erstmobilisation erfolgte am 2. postoperativen Tag"}]},
        {"op": "unbind", "binding": "bd_1"},
    ], pid="p_2"))
    s = out.state
    assert out.stale == ["bd_1"] and out.ended == ["bd_1"]
    assert [b["id"] for b in s.bindings["b_course"]] == ["bd_2"]
    assert s.claims["cl_mob"]["versions"][1]["derived_from"] == "cl_mob/v1"
    assert s.claims["cl_mob"]["versions"][1]["execution"] is None      # a person's revision
    assert [seg["origin"] for seg in s.blocks["b_course"]["authorship"]] == ["agent", "human", "agent"]


@pytest.mark.parametrize("ops, message", [
    ([{"op": "add_block", "block": "b_course", "key": "x"}], "in use"),
    ([{"op": "add_block", "block": "b_2", "key": "clinical_course"}], "key"),
    ([{"op": "add_block", "block": "block2", "key": "x"}], "not a block id"),
    ([{"op": "set_text", "block": "b_course", "text": "x", "expected_text_hash": text_hash("")}], "expected"),
    ([{"op": "remove_block", "block": "b_course", "expected_text_hash": text_hash("")}], "expected"),
    ([{"op": "bind", "binding": "bd_9", "block": "b_course", "claim_version": "cl_mob/v1", "quote": "ti"}],
     "times"),
    ([{"op": "bind", "binding": "bd_9", "block": "b_course", "claim_version": "cl_mob/v1", "quote": "Fieber"}],
     "not found"),
    ([{"op": "bind", "binding": "bd_9", "block": "b_course", "claim_version": "cl_mob/v7", "quote": "rückläufig"}],
     "no claim version"),
    ([{"op": "revise_claim", "claim": "cl_mob", "version": 2, "statement": "x"}], "v1, not v2"),
    ([{"op": "add_claim", "claim": "cl_2", "label": "mobilisation", "statement": "x"}], "label"),
    ([{"op": "add_claim", "claim": "cl_2", "statement": "   "}], "states"),
    ([{"op": "relate_claims", "relation": "rl_1", "from_claim": "cl_mob", "to_claim": "cl_mob",
       "kind": "duplicates"}], "itself"),
    ([{"op": "add_evidence", "evidence": "ev_2", "claim_version": "cl_mob/v1", "source": "sha256:" + "0" * 64,
       "quote": "x", "relation": "supports"}], "not listed"),
    ([{"op": "add_source", "source": "sha256:../x", "name": "x"}], "address"),
    ([{"op": "move_block", "block": "b_course", "after": "b_course"}], "itself"),
])
def test_invalid_operations_are_refused(sources, ops, message):
    state, _ = build(sources)
    with pytest.raises(PatchError, match=message) as e:
        apply(state, patch(ops, pid="p_9"), text_of(sources[0]))
    assert e.value.index == 0


def test_binding_to_an_older_or_withdrawn_claim_is_refused(sources):
    state, _ = build(sources)
    state = apply(state, patch([{"op": "revise_claim", "claim": "cl_mob", "version": 1, "statement": "v2"}],
                               pid="p_2")).state
    bind = {"op": "bind", "binding": "bd_9", "block": "b_course", "quote": "rückläufig"}
    with pytest.raises(PatchError, match="not the latest"):
        apply(state, patch([dict(bind, claim_version="cl_mob/v1")], pid="p_3"))
    state = apply(state, patch([{"op": "withdraw_claim", "claim": "cl_mob"}], pid="p_3")).state
    with pytest.raises(PatchError, match="withdrawn"):
        apply(state, patch([dict(bind, claim_version="cl_mob/v2")], pid="p_4"))


def test_evidence_quote_must_occur_once_in_the_source(tmp_path):
    store = SourceStore(tmp_path / "s")
    digest = store.put("CRP 12. CRP 12.".encode())
    state = DocState.new("doc_01", "x")
    ops = [{"op": "add_source", "source": digest, "name": "lab.txt"},
           {"op": "add_claim", "claim": "cl_1", "statement": "CRP 12"},
           {"op": "add_evidence", "evidence": "ev_1", "claim_version": "cl_1/v1", "source": digest,
            "quote": "CRP 12", "relation": "supports"}]
    with pytest.raises(PatchError, match="2 times"):
        apply(state, patch(ops), text_of(store))
    store.delete(digest)
    with pytest.raises(PatchError, match="not available"):
        apply(state, patch(ops), lambda d: (_ for _ in ()).throw(KeyError(d)))


def test_ids_are_never_reused_even_after_removal(sources):
    state, _ = build(sources)
    text = state.blocks["b_course"]["text"]
    state = apply(state, patch([{"op": "unbind", "binding": "bd_1"}], pid="p_2")).state
    with pytest.raises(PatchError, match="in use"):
        apply(state, patch([{"op": "add_claim", "claim": "cl_mob", "statement": "x"}], pid="p_3"))
    out = apply(state, patch([{"op": "remove_block", "block": "b_course", "expected_text_hash": text_hash(text)}],
                             pid="p_3"))
    assert "b_course" not in out.state.blocks and out.state.order == []


def test_agent_patches_name_their_gleitzeit_execution():
    with pytest.raises(ValidationError, match="Gleitzeit execution"):
        patch([{"op": "add_block", "block": "b_1", "key": "a"}], actor=AGENT)
    with pytest.raises(ValidationError):
        ExecutionRef.model_validate(execution(result_digest="md5:abc"))
    with pytest.raises(ValidationError):
        ExecutionRef.model_validate(execution(attempt=0))


def test_unknown_fields_and_operations_are_refused():
    with pytest.raises(ValidationError):
        patch([{"op": "add_block", "block": "b_1", "key": "a", "position": 3}])
    with pytest.raises(ValidationError):
        patch([{"op": "merge", "block": "b_1"}])
    with pytest.raises(ValidationError):
        patch([])


def test_find_claim_needs_equal_statement_and_qualifiers(sources):
    state, _ = build(sources)
    assert state.find_claim("Erstmobilisation  am 1. postoperativen   Tag", {"day": 1}) == "cl_mob"
    assert state.find_claim("Erstmobilisation am 1. postoperativen Tag", {"day": 2}) is None
    assert state.find_claim("Erstmobilisation am 1. postoperativen Tag", {}) is None


def test_result_digest_is_gleitzeits_value_digest():
    """D14: Satzbau's digest of a consumed value equals Gleitzeit's own, so an
    execution reference can be checked against Gleitzeit's records."""
    from gleitzeit.core.evidence import value_digest
    for value in [{"text": "Verlauf ü 😀", "claims": [{"statement": "x", "qualifiers": {"day": 1}}]},
                  [1.0, 2.5e-7, None, True], "plain"]:
        assert canonical.digest(value) == value_digest(value)


@pytest.mark.parametrize("forge, message", [
    (lambda f: f["bindings/b_course.json"][0].update(claim_version="cl_gone/v1"), "no claim version"),
    (lambda f: f["bindings/b_course.json"][0].update(end=10_000), "outside"),
    (lambda f: f["evidence/ev_1.json"].update(source="sha256:" + "0" * 64), "not listed"),
    (lambda f: f["blocks/b_course.json"]["authorship"].pop(), "authorship"),
    (lambda f: f["blocks/order.json"].append("b_course"), "order"),
    (lambda f: f.update({"relations/rl_9.json": {"from": "cl_mob", "to": "cl_none", "relation": "duplicates",
                                                 "patch": "p_1"}}), "relation"),
])
def test_loading_refuses_an_inconsistent_state(sources, forge, message):
    """A tampered or foreign revision is checked on load, not trusted because
    it parses (external review: from_files did not check cross-references)."""
    state, _ = build(sources)
    files = {k: canonical.loads(canonical.dumps(v)) for k, v in state.to_files().items()}
    forge(files)
    with pytest.raises(ValueError, match=message):
        DocState.from_files({k: canonical.dumps(v) for k, v in files.items()})


def test_an_actor_cannot_declare_itself_checked():
    """Second external review: `checked=True` from the caller made verify
    report a checked identity. Nothing checks identities yet (D19)."""
    with pytest.raises(ValidationError, match="cannot declare itself checked"):
        patch([{"op": "add_block", "block": "b_1", "key": "a"}], actor={"id": "dr_a", "kind": "human", "checked": True})
