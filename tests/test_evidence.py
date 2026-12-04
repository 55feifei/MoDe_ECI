from math import sqrt

import numpy as np
import pytest
from transformers import AutoTokenizer

from mode_eci.evidence import EvidencePlan, EvidenceSelector, EvidenceSentence
from mode_eci.prompts import InputBuilder, pack_evidence, register_tokens


def make_query(texts, first, second):
    sentences = []
    for i, text in enumerate(texts):
        tokens = text.split()
        sentences.append({"id": 10 + 7 * i, "tokens": tokens, "token_ids": [1000 * i + j for j in range(len(tokens))]})
    query = {"pair_id": "pair", "doc_id": "document", "sentences": sentences}
    for name, (order, word) in zip(("e1", "e2"), (first, second)):
        sentence = sentences[order]
        query[name] = {"sentence_id": sentence["id"], "text": word,
                       "token_ids": [sentence["token_ids"][sentence["tokens"].index(word)]]}
    return query


class FixedEncoder:
    def __init__(self, vectors=None):
        self.vectors = vectors or {}
        self.batches = []

    def encode(self, texts):
        self.batches.append(list(texts))
        return np.array([self.vectors.get(text, (0, 0, 1)) for text in texts], dtype=np.float32)


def test_evidence_scans_full_document_ranks_both_events_and_reuses_embeddings():
    texts = ["Fire moved families to safety .", "People discussed the weather .",
             "Because winds rose , a fire spread .", "Large flames rose nearby .",
             "Residents fled while crews stayed behind ."]
    query = make_query(texts, (2, "fire"), (4, "fled"))
    encoder = FixedEncoder({
        "fire . " + texts[2]: (1, 0, 0),
        "fled . " + texts[4]: (0, 1, 0),
        texts[0]: (0.4, 0.6, sqrt(0.48)),
        texts[3]: (0.8, 0, 0.6),
    })
    selector = EvidenceSelector(encoder)
    first, repeated = selector.plans([query, dict(query, label=2)])
    assert first == repeated
    assert first.fallback is None
    assert [candidate.sentence_id for candidate in first.candidates] == [10, 31]
    assert first.candidates[0].event_scores == pytest.approx((0.49, 0.51))
    assert first.candidates[0].score == pytest.approx(0.502)
    assert first.candidates[1].covered_events == {0}
    assert list(selector.plans([query])) == [first]
    assert len(encoder.batches) == 1 and len(encoder.batches[0]) == len(set(encoder.batches[0]))
    body, coverage = pack_evidence(query, first, lambda text: True)
    assert body.splitlines() == [texts[0], "Because winds rose , a <E1> fire </E1> spread .",
                                 texts[3], "Residents <E2> fled </E2> while crews stayed behind ."]
    assert coverage["retained_sentence_ids"] == [10, 24, 31, 38]


def test_shared_target_sentence_is_kept_in_full_before_other_evidence():
    text = "Although crews reinforced the banks , rising water flooded the depot ."
    extra = "Other crews remained nearby ."
    query = make_query([text, extra], (0, "flooded"), (0, "depot"))
    encoder = FixedEncoder()
    plan, = EvidenceSelector(encoder).plans([query])
    assert encoder.batches == [[f"flooded . {text}", f"depot . {text}", extra]]
    assert plan.targets == {10: frozenset(range(len(text.split())))}
    assert [candidate.sentence_id for candidate in plan.candidates] == [17]

    expected = "Although crews reinforced the banks , rising water <E1> flooded </E1> the <E2> depot </E2> ."
    body, coverage = pack_evidence(query, plan, lambda body: len(body.split()) <= len(expected.split()))
    assert body == expected
    assert coverage["retained_sentence_ids"] == [10]
    assert coverage["context_evidence"]["budget_skipped_ids"] == [17]
    assert not coverage["context_evidence"]["target_clauses_truncated"]


@pytest.mark.parametrize("targets,policy,order,retained", [
    ((0, 4), "between", [17, 31, 24], [17, 31]),
    ((2, 2), "nearest", [17, 31, 10, 38], [17, 31]),
    ((2, 3), "between", [], []),
])
def test_no_evidence_uses_position_based_fallback(targets, policy, order, retained):
    texts = ["A0 B0 .", "A1 B1 .", "A2 B2 .", "A3 B3 .", "A4 B4 ."]
    query = make_query(texts, (targets[0], f"A{targets[0]}"), (targets[1], f"B{targets[1]}"))
    encoder = FixedEncoder({
        query["e1"]["text"] + " . " + texts[targets[0]]: (1, 0, 0),
        query["e2"]["text"] + " . " + texts[targets[1]]: (0, 1, 0),
    })
    plan, = EvidenceSelector(encoder).plans([query])
    assert plan.fallback == policy and [c.sentence_id for c in plan.candidates] == order
    _, coverage = pack_evidence(query, plan, lambda body: len(body.split()) <= (13 if targets[0] == targets[1] else 16))
    assert coverage["context_evidence"]["retained_evidence_ids"] == retained
    assert coverage["context_evidence"]["ranked"] == []


def test_packing_prioritizes_the_uncovered_event_and_skips_oversized_sentences():
    query = make_query(["fire", " ".join(["extra"] * 20), "first cue", "another cue", "other event", "fled"],
                       (0, "fire"), (5, "fled"))
    plan = EvidencePlan({10: frozenset([0]), 45: frozenset([0])}, [
        EvidenceSentence(17, tuple(range(20)), (0.8, 0.8)),
        EvidenceSentence(24, (0, 1), (0.8, 0.1)),
        EvidenceSentence(31, (0, 1), (0.7, 0.1)),
        EvidenceSentence(38, (0, 1), (0.1, 0.5)),
    ], None)
    body, coverage = pack_evidence(query, plan, lambda text: len(text.split()) <= 10)
    evidence = coverage["context_evidence"]
    assert evidence["retained_evidence_ids"] == [24, 38]
    assert evidence["budget_skipped_ids"] == [17, 31]
    assert evidence["fallback"] is None and len(evidence["ranked"]) == 4
    assert body.splitlines() == ["<E1> fire </E1>", "first cue", "other event", "<E2> fled </E2>"]


def test_long_target_sentence_retains_every_marked_token_in_the_actual_model_input(assets):
    config, _ = assets
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])
    register_tokens(tokenizer)
    query = make_query(["the " * 70 + "explosion the fire " + "the " * 70, "extra evidence ."],
                       (0, "explosion"), (0, "fire"))
    query["e1"]["token_ids"].append(query["e2"]["token_ids"][0])
    plan, = EvidenceSelector(FixedEncoder()).plans([query])
    builder = InputBuilder([tokenizer], "bert_mlm", dict(config["input"], c_context="evidence", max_length=40))
    row = builder.build(query, "C", {}, evidence=plan)
    assert len(row["encoded"]["input_ids"]) <= 40
    assert sum(row["encoded"]["event1_mask"]) == 2 and sum(row["encoded"]["event2_mask"]) == 1
    assert row["coverage"]["retained_sentence_ids"] == [10]
    assert row["coverage"]["context_evidence"]["budget_skipped_ids"] == [17]
    assert row["coverage"]["context_evidence"]["target_clauses_truncated"]
