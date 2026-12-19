"""Interpretable hybrid ranking with sparse vectors and implicit feedback."""

import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from math import log, sqrt
from typing import Literal

from .data import Interaction, Item

Strategy = Literal["hybrid", "content", "collaborative", "popularity"]
STRATEGIES: tuple[Strategy, ...] = ("hybrid", "content", "collaborative", "popularity")
SparseVector = dict[str, float]
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _normalize(vector: Mapping[str, float]) -> SparseVector:
    length = sqrt(sum(weight * weight for weight in vector.values()))
    return {token: weight / length for token, weight in vector.items()} if length else {}


def embed_catalog(catalog: Mapping[str, Item]) -> dict[str, SparseVector]:
    """Encode catalogue text as smoothed, L2-normalized TF-IDF vectors."""
    term_counts = {
        item_id: Counter(WORD.findall(f"{item.title} {item.description}".casefold()))
        for item_id, item in sorted(catalog.items())
    }
    doc_freq = Counter(token for terms in term_counts.values() for token in terms)
    return {
        item_id: _normalize(
            {
                token: (1 + log(count)) * (1 + log((1 + len(catalog)) / (1 + doc_freq[token])))
                for token, count in terms.items()
            }
        )
        for item_id, terms in term_counts.items()
    }


def _dot(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum((weight * right.get(token, 0.0) for token, weight in left.items()), 0.0)


@dataclass(frozen=True)
class Recommendation:
    item_id: str
    title: str
    score: float
    content_score: float
    collaborative_score: float
    popularity_count: int


class HybridRecommender:
    """Score unseen items using content similarity and item-item collaborative cosine."""

    def __init__(
        self,
        catalog: Mapping[str, Item],
        events: Iterable[Interaction],
        *,
        content_weight: float = 0.55,
    ) -> None:
        if not catalog:
            raise ValueError("catalog must contain at least one item")
        if not 0 <= content_weight <= 1:
            raise ValueError("content_weight must be between zero and one")
        self.catalog = dict(catalog)
        self.content_weight = content_weight
        self.embeddings = embed_catalog(self.catalog)
        histories: dict[str, set[str]] = defaultdict(set)
        audiences: dict[str, set[str]] = defaultdict(set)
        for event in events:
            if event.item_id not in self.catalog:
                raise ValueError(f"interaction references unknown item: {event.item_id}")
            histories[event.user_id].add(event.item_id)
            audiences[event.item_id].add(event.user_id)
        self._histories = {user: frozenset(items) for user, items in histories.items()}
        self._audiences = {item: frozenset(users) for item, users in audiences.items()}

    def seen(self, user_id: str) -> frozenset[str]:
        return self._histories.get(user_id, frozenset())

    def _content_profile(self, liked: Collection[str]) -> SparseVector:
        totals: dict[str, float] = defaultdict(float)
        for item_id in sorted(liked):
            for token, weight in self.embeddings[item_id].items():
                totals[token] += weight
        return _normalize(totals)

    def _collaborative_score(self, item_id: str, liked: Collection[str]) -> float:
        audience = self._audiences.get(item_id)
        if not audience or not liked:
            return 0.0
        score = 0.0
        for liked_id in sorted(liked):
            other = self._audiences.get(liked_id)
            if other:
                score += len(audience & other) / sqrt(len(audience) * len(other))
        return score / len(liked)

    def recommend(
        self,
        user_id: str,
        *,
        k: int = 5,
        strategy: Strategy = "hybrid",
        seed_items: Iterable[str] = (),
    ) -> list[Recommendation]:
        if type(k) is not int or not 1 <= k <= 100:
            raise ValueError("k must be an integer between 1 and 100")
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown ranking strategy: {strategy}")
        liked = self.seen(user_id) | frozenset(seed_items)
        if unknown := liked - self.catalog.keys():
            raise ValueError(f"unknown seed item: {sorted(unknown)[0]}")
        profile = self._content_profile(liked) if strategy in {"content", "hybrid"} else {}

        candidates = []
        for item_id, item in self.catalog.items():
            if item_id in liked:
                continue
            content = _dot(profile, self.embeddings[item_id])
            collaborative = (
                self._collaborative_score(item_id, liked)
                if strategy in {"collaborative", "hybrid"}
                else 0.0
            )
            popularity = len(self._audiences.get(item_id, ()))
            if strategy == "hybrid":
                score = self.content_weight * content + (1 - self.content_weight) * collaborative
            elif strategy == "content":
                score = content
            elif strategy == "collaborative":
                score = collaborative
            else:
                score = float(popularity)
            candidates.append(
                Recommendation(item_id, item.title, score, content, collaborative, popularity)
            )
        candidates.sort(key=lambda item: (-item.score, -item.popularity_count, item.item_id))
        return candidates[:k]
