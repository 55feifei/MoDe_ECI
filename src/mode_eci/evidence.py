"""从查询原文为 C 专家选择事件证据。"""

from dataclasses import dataclass
from itertools import chain

import numpy as np

from .features import contains_event_phrase

EVIDENCE_THRESHOLD = 0.33


@dataclass(frozen=True)
class EvidenceSentence:
    sentence_id: int
    positions: tuple[int, ...]
    event_scores: tuple[float, float] | None = None

    @property
    def score(self):
        if self.event_scores is None:
            return None
        return 0.6 * max(self.event_scores) + 0.4 * min(self.event_scores)

    @property
    def covered_events(self):
        return {i for i, score in enumerate(self.event_scores or ()) if score >= EVIDENCE_THRESHOLD}


@dataclass(frozen=True)
class EvidencePlan:
    targets: dict[int, frozenset[int]]
    candidates: list[EvidenceSentence]
    fallback: str | None


class EvidenceSelector:
    def __init__(self, encoder):
        self.encoder = encoder
        self.sentence_texts = {}
        self.vectors = {}

    def _sentence_text(self, query, sentence):
        key = (query["doc_id"], sentence["id"])
        if key not in self.sentence_texts:
            self.sentence_texts[key] = " ".join(sentence["tokens"])
        return self.sentence_texts[key]

    def _anchors(self, query):
        sentences = {sentence["id"]: sentence for sentence in query["sentences"]}
        targets, anchors = {}, []
        for event in (query["e1"], query["e2"]):
            sid = event["sentence_id"]
            sentence = sentences[sid]
            span = set(event["token_ids"])
            if not span or not span.issubset(sentence["token_ids"]):
                raise ValueError(f"Missing target event tokens in {query['pair_id']}")
            if sid not in targets:
                targets[sid] = frozenset(range(len(sentence["tokens"])))
            anchors.append(f"{event['text']} . {self._sentence_text(query, sentence)}")
        return targets, anchors

    def _candidate_sentences(self, query, targets):
        for sentence in query["sentences"]:
            if sentence["id"] in targets:
                continue
            text = self._sentence_text(query, sentence)
            if text.strip():
                yield sentence, text

    @staticmethod
    def _fallback(query, targets):
        sentences = query["sentences"]
        bounds = [i for i, sentence in enumerate(sentences) if sentence["id"] in targets]
        left, right = bounds[0], bounds[-1]
        if left == right:
            order = sorted((i for i in range(len(sentences)) if i != left), key=lambda i: (abs(i - left), i))
            policy = "nearest"
        else:
            order = sorted(range(left + 1, right), key=lambda i: (min(i - left, right - i), i))
            policy = "between"
        candidates = [EvidenceSentence(sentences[i]["id"], tuple(range(len(sentences[i]["tokens"]))))
                      for i in order if sentences[i]["tokens"]]
        return EvidencePlan(targets, candidates, policy)

    def _plan(self, query):
        targets, anchors = self._anchors(query)
        candidates = list(self._candidate_sentences(query, targets))
        ranked = []
        if candidates:
            anchor_vectors = np.stack([self.vectors[text] for text in anchors])
            sentence_vectors = np.stack([self.vectors[text] for _, text in candidates])
            similarity = np.clip(sentence_vectors @ anchor_vectors.T, -1, 1).astype(float)
            phrases = [query[event]["text"] for event in ("e1", "e2")]
            for (sentence, _), cosines in zip(candidates, similarity):
                tokens = sentence["tokens"]
                event_scores = tuple(0.85 * float(cosine) + 0.15 * contains_event_phrase(tokens, phrase)
                                     for cosine, phrase in zip(cosines, phrases))
                if max(event_scores) >= EVIDENCE_THRESHOLD:
                    ranked.append(EvidenceSentence(sentence["id"], tuple(range(len(tokens))), event_scores))
        if not ranked:
            return self._fallback(query, targets)
        ranked.sort(key=lambda item: -item.score)
        return EvidencePlan(targets, ranked, None)

    def plans(self, queries):
        """批量编码未见文本，再按原查询顺序生成证据计划。"""
        pending = {}
        for query in queries:
            targets, anchors = self._anchors(query)
            for text in chain(anchors, (text for _, text in self._candidate_sentences(query, targets))):
                if text not in self.vectors:
                    pending[text] = None
        if pending:
            self.vectors.update(zip(pending, self.encoder.encode(list(pending)), strict=True))
        for query in queries:
            yield self._plan(query)
