"""Steps 2/3 - quotes, sentence context, authorship segments, binding mapping."""

import random

import pytest

from satzbau import edits
from satzbau.text import QuoteAmbiguous, QuoteNotFound, context, locate, sentences


# ---------------------------------------------------------------- quotes

def test_locate_once_in_code_points():
    text = "🙂 Mobilisation am 1. Tag."
    assert locate(text, "Mobilisation") == (2, 14)          # the emoji is one code point
    with pytest.raises(QuoteAmbiguous):
        locate("Schmerz links, Schmerz rechts", "Schmerz")
    with pytest.raises(QuoteNotFound):
        locate("Schmerz", "schmerz")                         # literal, case-sensitive
    with pytest.raises(QuoteNotFound):
        locate("x", "  ")


def test_overlapping_occurrences_are_ambiguous():
    with pytest.raises(QuoteAmbiguous):
        locate("aaa", "aa")


def test_quote_never_cuts_a_character_apart():
    nfd = "Café geschlossen"                              # e + combining acute
    with pytest.raises(QuoteNotFound):
        locate(nfd, "Cafe")                                  # would end before the accent
    assert locate(nfd, "Café") == (0, 5)
    with pytest.raises(QuoteNotFound):
        locate(nfd, "Café")                                  # NFC is other text: no normalisation
    family = "Familie: 👨‍👩‍👧 anwesend"
    with pytest.raises(QuoteNotFound):
        locate(family, "👨")                                 # part of a ZWJ sequence
    thumbs = "ok 👍🏽 und 👍"
    assert locate(thumbs, "👍🏽") == (3, 5)
    assert locate(thumbs, "👍") == (10, 11)                  # the bare one only; the toned one is not cut


# ---------------------------------------------------------------- sentences

def test_sentences_take_only_reliable_boundaries():
    text = "Dr. Meier sah den Pat. am 3. März. Mobilisation erfolgte z. B. mit Hilfe. Gut!"
    spans = [text[a:b] for a, b in sentences(text)]
    assert spans == ["Dr. Meier sah den Pat. am 3. März.", "Mobilisation erfolgte z. B. mit Hilfe.", "Gut!"]


def test_line_breaks_separate_and_context_falls_back_to_the_block():
    text = "Befund: unauffällig\nTherapie: keine"
    assert [text[a:b] for a, b in sentences(text)] == ["Befund: unauffällig", "Therapie: keine"]
    one = "keine Satzgrenze hier"
    assert context(one, 6, 16) == (0, len(one))


# ---------------------------------------------------------------- authorship

def _seg(text, origin="agent", actor="writer", patch="p_1"):
    return edits.initial_authorship(text, origin, actor, patch)


def test_partial_human_edit_keeps_the_agents_untouched_text():
    old = "Die Mobilisation erfolgte am 1. Tag. Schmerzen gering."
    new = "Die Mobilisation erfolgte am 2. Tag. Schmerzen gering."
    out = edits.apply_text(old, new, _seg(old), [], "human", "dr_a", "p_2")
    segs = out["authorship"]
    edits.check_coverage(new, segs)
    human = [new[s["start"]:s["end"]] for s in segs if s["origin"] == "human"]
    assert human == ["2"]
    agent = "".join(new[s["start"]:s["end"]] for s in segs if s["origin"] == "agent")
    assert agent == new.replace("2", "", 1)
    assert {s["basis"] for s in segs} == {"inferred"}         # D9: after a change it is inferred


def test_written_into_an_empty_block_is_explicit():
    out = edits.apply_text("", "Neu.", [], [], "human", "dr_a", "p_1")
    assert out["authorship"] == [{"start": 0, "end": 4, "origin": "human", "actor": "dr_a",
                                  "patch": "p_1", "basis": "explicit"}]


def test_authorship_covers_the_text_under_random_edits():
    rng = random.Random(7)
    alphabet = "abc äöü😀́. "
    text = "".join(rng.choice(alphabet) for _ in range(40))
    segs = _seg(text)
    for step in range(200):
        chars = list(text)
        for _ in range(rng.randint(1, 4)):
            pos = rng.randint(0, len(chars))
            if chars and rng.random() < 0.5:
                del chars[min(pos, len(chars) - 1)]
            else:
                chars.insert(pos, rng.choice(alphabet))
        new = "".join(chars)
        segs = edits.apply_text(text, new, segs, [], rng.choice(["human", "agent"]), "a", f"p_{step}")["authorship"]
        edits.check_coverage(new, segs)
        text = new


# ---------------------------------------------------------------- bindings

def _bind(text, quote):
    return edits.new_binding(text, quote, "bd_1", "cl_1/v1", "p_1")


def test_negation_inserted_before_the_quote_makes_the_binding_stale():
    old = "Der Patient ist mobilisiert. Wunde trocken."
    new = "Der Patient ist nicht mobilisiert. Wunde trocken."
    out = edits.apply_text(old, new, _seg(old), [_bind(old, "mobilisiert")], "human", "dr_a", "p_2")
    (b,) = out["bindings"]
    assert out["stale"] == ["bd_1"] and b["status"] == "stale"
    assert new[b["start"]:b["end"]] == "mobilisiert"           # the quote itself is unchanged


def test_edit_in_another_sentence_carries_the_binding():
    old = "Wunde trocken. Der Patient ist mobilisiert."
    new = "Wunde reizlos und trocken. Der Patient ist mobilisiert."
    out = edits.apply_text(old, new, _seg(old), [_bind(old, "mobilisiert")], "human", "dr_a", "p_2")
    (b,) = out["bindings"]
    assert out["stale"] == [] and b["status"] == "current"
    assert new[b["start"]:b["end"]] == "mobilisiert"
    assert new[b["context"][0]:b["context"][1]] == "Der Patient ist mobilisiert."


def test_a_new_sentence_after_a_closed_sentence_does_not_touch_it():
    old = "Der Patient ist mobilisiert."
    new = "Der Patient ist mobilisiert. Entlassung morgen."
    out = edits.apply_text(old, new, _seg(old), [_bind(old, "mobilisiert")], "human", "dr_a", "p_2")
    assert out["bindings"][0]["status"] == "current"


def test_appending_to_an_unclosed_sentence_touches_it():
    old = "Patient mobilisiert"
    new = "Patient mobilisiert, aber nur im Bett"
    out = edits.apply_text(old, new, _seg(old), [_bind(old, "mobilisiert")], "human", "dr_a", "p_2")
    assert out["bindings"][0]["status"] == "stale"


def test_deleting_the_quote_ends_the_binding():
    old = "Fieber am 2. Tag. Mobilisiert."
    new = "Mobilisiert."
    out = edits.apply_text(old, new, _seg(old), [_bind(old, "Fieber am 2. Tag")], "human", "dr_a", "p_2")
    assert out["ended"] == ["bd_1"] and out["bindings"] == []


def test_unchanged_text_changes_nothing():
    text = "Gleich."
    b = _bind(text, "Gleich")
    out = edits.apply_text(text, text, _seg(text), [b], "human", "dr_a", "p_2")
    assert out["bindings"] == [b] and out["stale"] == [] and out["authorship"] == _seg(text)


# ---------------------------------------------------------------- adversarial (external review, 2026-12-10)

@pytest.mark.parametrize("old, new, quote", [
    ("Der Patient ist mobilisiert.", "Der Patient ist nicht mobilisiert.", "mobilisiert"),
    ("x Fraktur", "x keine Fraktur", "Fraktur"),
    ("Fraktur L1 heilt.", "Fraktur L1 heilt nicht.", "Fraktur L1 heilt"),
    ("Befund: Fraktur L1.", "Befund: keine Fraktur L1.", "Fraktur L1"),
])
def test_text_inserted_at_a_quote_boundary_stays_outside_the_quote(old, new, quote):
    """map_position used the first matching run of the edit script: text
    inserted exactly at a quote's start was pulled into the quote ("nicht
    mobilisiert" for a claim "mobilisiert"). The binding is stale either way -
    its quote must still be exactly the quote."""
    out = edits.apply_text(old, new, _seg(old), [_bind(old, quote)], "human", "dr_a", "p_2")
    (b,) = out["bindings"]
    assert new[b["start"]:b["end"]] == quote and b["status"] == "stale"


SENTENCES = ["Die Wunde war reizlos.", "Die Wunde war reizlos.", "Mobilisation am 1. Tag.",
             "Kein Fieber.", "Kein Fieber.", "CRP 12 mg/l.", "Café geschlossen.", "Familie 👨‍👩‍👧 da.",
             "Café offen.", "Dr. Meier sah den Pat. am 3. März."]


def _mutate(rng, sentences):
    s = list(sentences)
    kind = rng.choice(["insert", "delete", "swap", "duplicate", "negate", "word"])
    if kind == "insert":
        s.insert(rng.randint(0, len(s)), rng.choice(SENTENCES))
    elif kind == "delete" and len(s) > 1:
        del s[rng.randrange(len(s))]
    elif kind == "swap" and len(s) > 1:
        i, j = rng.sample(range(len(s)), 2)
        s[i], s[j] = s[j], s[i]
    elif kind == "duplicate":
        i = rng.randrange(len(s))
        s.insert(i, s[i])
    elif kind == "negate":
        i = rng.randrange(len(s))
        s[i] = "Nicht: " + s[i]
    else:
        i = rng.randrange(len(s))
        words = s[i].split(" ")
        words.insert(rng.randint(0, len(words)), rng.choice(["keine", "nicht", "kaum", "😀"]))
        s[i] = " ".join(words)
    return s


def test_bindings_under_repeated_and_reordered_text():
    """Adversarial edits on text full of repeated statements. Whatever the
    edit script aligns: a binding that stays current has its quote and its
    sentence unchanged; a binding whose quote characters were not touched
    keeps exactly its quote; authorship covers the text."""
    rng = random.Random(11)
    checked = []
    for round_ in range(300):
        sentences = [rng.choice(SENTENCES) for _ in range(rng.randint(2, 6))]
        old = " ".join(sentences)
        unique = [q for q in {s.rstrip(".") for s in sentences} if len(textmod_occurrences(old, q)) == 1]
        if not unique:
            continue
        quote = rng.choice(unique)
        b = _bind(old, quote)
        new = " ".join(_mutate(rng, sentences))
        ops = edits.edit_script(old, new)
        out = edits.apply_text(old, new, _seg(old), [b], "human", "dr_a", f"p_{round_}")
        edits.check_coverage(new, out["authorship"])
        if not out["bindings"]:
            continue
        (nb,) = out["bindings"]
        cs, ce = b["context"]
        if nb["status"] == "current":
            assert new[nb["start"]:nb["end"]] == quote, (old, new)
            ncs, nce = edits.map_position(ops, cs, "start"), edits.map_position(ops, ce, "end")
            assert new[ncs:nce] == old[cs:ce], (old, new)
        inside = [o for o in ops if o[0] != "equal" and (
            (o[0] == "insert" and b["start"] < o[1] < b["end"]) or
            (o[0] != "insert" and o[1] < b["end"] and o[2] > b["start"]))]
        if not inside:                       # the quote's own characters are unchanged (edges may get insertions)
            assert new[nb["start"]:nb["end"]] == quote, (old, new, ops)
            checked.append(nb["status"])
    assert checked.count("stale") > 20 and checked.count("current") > 20     # both cases were exercised


def textmod_occurrences(text, quote):
    from satzbau.text import occurrences
    return occurrences(text, quote)
