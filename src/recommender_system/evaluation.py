"""Offline ranking metrics on a global chronological split."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import log2

from .data import Interaction, Item
from .model import STRATEGIES, HybridRecommender

MAX_EVALUATION_WORK = 5_000_000
MAX_EVALUATION_EVENTS = 100_000


@dataclass(frozen=True)
class RankingMetrics:
    users: int
    hit_rate: float | None
    recall: float | None
    ndcg: float | None
    mrr: float | None
    catalog_coverage: float | None


def ranking_metrics(
    ranked: Mapping[str, list[str]], targets: Mapping[str, set[str]], *, k: int, catalog_size: int
) -> RankingMetrics:
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer between 1 and 100")
    if type(catalog_size) is not int or catalog_size < 1:
        raise ValueError("catalog_size must be a positive integer")
    if any(not relevant for relevant in targets.values()):
        raise ValueError("every target user must have at least one relevant item")
    if not targets:
        return RankingMetrics(0, None, None, None, None, None)
    hits = recall = ndcg = reciprocal_rank = 0.0
    recommended = set()
    for user_id, relevant in targets.items():
        if user_id not in ranked:
            raise ValueError("rankings must contain every target user")
        results = ranked[user_id][:k]
        if len(set(results)) != len(results):
            raise ValueError("rankings must not contain duplicate items")
        recommended.update(results)
        positions = [rank for rank, item_id in enumerate(results, 1) if item_id in relevant]
        hits += bool(positions)
        recall += len(positions) / len(relevant)
        ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        ndcg += sum(1 / log2(rank + 1) for rank in positions) / ideal_dcg
        reciprocal_rank += 1 / positions[0] if positions else 0
    n = len(targets)
    return RankingMetrics(
        n, hits / n, recall / n, ndcg / n, reciprocal_rank / n, len(recommended) / catalog_size
    )


def evaluate(
    catalog: Mapping[str, Item], events: Iterable[Interaction], *, cutoff: datetime, k: int
) -> dict:
    if not catalog:
        raise ValueError("catalog must contain at least one item")
    if cutoff.utcoffset() is None:
        raise ValueError("cutoff must have an explicit UTC offset")
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer between 1 and 100")

    training = []
    held_out = []
    for count, event in enumerate(events, start=1):
        if count > MAX_EVALUATION_EVENTS:
            raise ValueError("evaluation exceeds the 100,000 event limit")
        if event.item_id not in catalog:
            raise ValueError(f"interaction references unknown item: {event.item_id}")
        if event.timestamp.utcoffset() is None:
            raise ValueError("timestamps must include an explicit UTC offset")
        (training if event.timestamp < cutoff else held_out).append(event)

    model = HybridRecommender(catalog, training)
    targets: dict[str, set[str]] = defaultdict(set)
    for event in held_out:
        if event.item_id not in model.seen(event.user_id):
            targets[event.user_id].add(event.item_id)
    if not targets:
        raise ValueError("the holdout contains no new interactions at this cutoff")

    # Upper bound the dominant per-candidate item-history comparisons.
    work = sum(
        (len(catalog) - len(model.seen(user))) * max(1, len(model.seen(user))) for user in targets
    )
    if work > MAX_EVALUATION_WORK:
        raise ValueError(
            f"evaluation exceeds the {MAX_EVALUATION_WORK:,} candidate-history work limit"
        )

    cohorts = {
        "all": dict(targets),
        "warm": {user: items for user, items in targets.items() if model.seen(user)},
        "cold": {user: items for user, items in targets.items() if not model.seen(user)},
    }
    metrics = {}
    for strategy in STRATEGIES:
        ranked = {
            user: [item.item_id for item in model.recommend(user, k=k, strategy=strategy)]
            for user in targets
        }
        metrics[strategy] = {
            cohort: ranking_metrics(ranked, members, k=k, catalog_size=len(catalog))
            for cohort, members in cohorts.items()
        }
    return {
        "cutoff": cutoff.isoformat(),
        "k": k,
        "catalog_items": len(catalog),
        "training_events": len(training),
        "held_out_events": len(held_out),
        "unique_relevant_pairs": sum(map(len, targets.values())),
        "strategies": metrics,
    }
