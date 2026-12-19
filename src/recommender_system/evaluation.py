"""Offline ranking metrics on a global chronological split."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import log2

from .data import Interaction, Item
from .model import STRATEGIES, HybridRecommender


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
    if not targets:
        return RankingMetrics(0, None, None, None, None, None)
    hits = recall = ndcg = reciprocal_rank = 0.0
    recommended = set()
    for user_id, relevant in targets.items():
        results = ranked[user_id][:k]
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
    if cutoff.utcoffset() is None:
        raise ValueError("cutoff must have an explicit UTC offset")
    if not 1 <= k <= 100:
        raise ValueError("k must be between 1 and 100")

    training = []
    held_out = []
    for event in events:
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
