"""从查询原文为 C 专家选择事件证据。"""

from dataclasses import dataclass
from itertools import chain, groupby

import numpy as np

from .features import contains_event_phrase

EVIDENCE_THRESHOLD = 0.33
CLAUSE_DEPS = {"acl", "advcl", "ccomp", "csubj", "csubjpass", "parataxis", "relcl", "xcomp"}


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


def _clause_head(token):
    return (token.dep_ == "ROOT" or token.dep_ in CLAUSE_DEPS
            or (token.dep_ == "conj" and token.pos_ in {"VERB", "AUX"}))


def target_clause(doc, event_positions, sentence_length):
    if len(doc) != sentence_length or not doc.has_annotation("DEP", require_complete=True):
        return frozenset(range(sentence_length))
    heads = set()
    for position in event_positions:
        token = doc[position]
        head = next((ancestor for ancestor in chain((token,), token.ancestors) if _clause_head(ancestor)), None)
        if head is None:
            return frozenset(range(sentence_length))
        heads.add(head.i)
    kept = set(event_positions)
    pending = [doc[i] for i in heads]
    while pending:
        token = pending.pop()
        kept.add(token.i)
        pending.extend(child for child in token.children if not _clause_head(child))
    return frozenset(kept)


class EvidenceSelector:
    def __init__(self, parse, encoder):
        self.parse = parse
        self.encoder = encoder
        self.clauses = {}
        self.fragments = {}
        self.vectors = {}

    def _anchors(self, query):
        sentences = {sentence["id"]: sentence for sentence in query["sentences"]}
        targets, anchors = {}, []
        for event in (query["e1"], query["e2"]):
            sid = event["sentence_id"]
            sentence = sentences[sid]
            span = frozenset(event["token_ids"])
            key = (query["doc_id"], sid, span)
            if key not in self.clauses:
                positions = [i for i, tid in enumerate(sentence["token_ids"]) if tid in span]
                if not span or len(positions) != len(span):
                    raise ValueError(f"Missing target event tokens in {query['pair_id']}")
                self.clauses[key] = target_clause(self.parse(query, sentence), positions, len(sentence["tokens"]))
            clause = self.clauses[key]
            targets[sid] = targets.get(sid, frozenset()) | clause
            clause_text = " ".join(sentence["tokens"][i] for i in sorted(clause))
            anchors.append(f"{event['text']} . {clause_text}")
        return targets, anchors

    def _fragments(self, query, targets):
        for sentence in query["sentences"]:
            sid = sentence["id"]
            excluded = targets.get(sid)
            key = (query["doc_id"], sid, excluded)
            if key not in self.fragments:
                tokens = sentence["tokens"]
                positions = tuple(i for i in range(len(tokens)) if excluded is None or i not in excluded)
                # 省略片段的两侧分别匹配，避免拼接后产生原文没有的完整短语。
                parts = [tuple(tokens[i] for _, i in part) for _, part in
                         groupby(enumerate(positions), key=lambda pair: pair[1] - pair[0])]
                text = " ... ".join(" ".join(part) for part in parts)
                self.fragments[key] = positions, parts, text
            positions, parts, text = self.fragments[key]
            if text.strip():
                yield sid, positions, parts, text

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
        fragments = list(self._fragments(query, targets))
        ranked = []
        if fragments:
            anchor_vectors = np.stack([self.vectors[text] for text in anchors])
            sentence_vectors = np.stack([self.vectors[text] for _, _, _, text in fragments])
            similarity = np.clip(sentence_vectors @ anchor_vectors.T, -1, 1).astype(float)
            phrases = [query[event]["text"] for event in ("e1", "e2")]
            for (sid, positions, parts, _), cosines in zip(fragments, similarity):
                event_scores = tuple(0.85 * float(cosine) + 0.15 * any(contains_event_phrase(part, phrase) for part in parts)
                                     for cosine, phrase in zip(cosines, phrases))
                if max(event_scores) >= EVIDENCE_THRESHOLD:
                    ranked.append(EvidenceSentence(sid, positions, event_scores))
        if not ranked:
            return self._fallback(query, targets)
        ranked.sort(key=lambda item: -item.score)
        return EvidencePlan(targets, ranked, None)

    def plans(self, queries):
        """批量编码未见文本，再按原查询顺序生成证据计划。"""
        pending = {}
        for query in queries:
            targets, anchors = self._anchors(query)
            for text in chain(anchors, (text for _, _, _, text in self._fragments(query, targets))):
                if text not in self.vectors:
                    pending[text] = None
        if pending:
            self.vectors.update(zip(pending, self.encoder.encode(list(pending)), strict=True))
        for query in queries:
            yield self._plan(query)
