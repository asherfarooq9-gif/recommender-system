import csv
from math import log2

import pytest

from recommender_system.data import (
    Interaction,
    Item,
    load_catalog,
    load_interactions,
    parse_timestamp,
)
from recommender_system.evaluation import evaluate, ranking_metrics
from recommender_system.model import HybridRecommender, embed_catalog

CUTOFF = parse_timestamp("2025-03-01T00:00:00Z")
PRE = parse_timestamp("2025-02-04T00:00:00Z")


@pytest.fixture
def catalog():
    return {
        "tent": Item("tent", "Shelter", "camp camping tent"),
        "lantern": Item("lantern", "Light", "camp camping light"),
        "pad": Item("pad", "Sleeping pad", "camp camping tent"),
        "mug": Item("mug", "Mug", "coffee brew"),
    }


def test_embedding_has_content_signal(catalog):
    vector = embed_catalog(catalog)["tent"]
    assert sum(weight**2 for weight in vector.values()) == pytest.approx(1.0)
    assert set(vector) == {"shelter", "camp", "camping", "tent"}


def test_hybrid_components_and_seen_exclusion(catalog):
    model = HybridRecommender(
        catalog,
        [
            Interaction("a", "tent", PRE),
            Interaction("b", "tent", PRE),
            Interaction("b", "lantern", PRE),
            Interaction("b", "lantern", PRE),
        ],
    )
    ranking = model.recommend("a")
    assert ranking[0].item_id == "lantern"
    assert ranking[0].collaborative_score == pytest.approx(2**-0.5)
    assert ranking[0].popularity_count == 1
    assert ranking[0].score == pytest.approx(
        0.55 * ranking[0].content_score + 0.45 * ranking[0].collaborative_score
    )
    assert [item.item_id for item in ranking] == ["lantern", "pad", "mug"]
    content = model.recommend("a", strategy="content")[0]
    assert content.item_id == "pad"
    assert content.popularity_count == 0


def test_cold_start_with_and_without_seeds(catalog):
    model = HybridRecommender(catalog, [Interaction("reader", "mug", PRE)])
    assert model.recommend("new")[0].item_id == "mug"
    assert model.recommend("new", seed_items=["tent"])[0].item_id == "pad"
    assert "tent" not in {item.item_id for item in model.recommend("new", seed_items=["tent"])}
    with pytest.raises(ValueError, match="unknown seed"):
        model.recommend("new", seed_items=["unknown"])


def test_evaluation_fits_only_training_events(catalog):
    events = [
        Interaction("warm", "tent", PRE),
        Interaction("warm", "tent", CUTOFF),
        Interaction("warm", "pad", CUTOFF),
        Interaction("warm", "pad", CUTOFF),
        Interaction("cold", "mug", CUTOFF),
        Interaction("cold", "lantern", CUTOFF),
    ]
    report = evaluate(catalog, events, cutoff=CUTOFF, k=1)
    assert report["training_events"] == 1
    assert report["held_out_events"] == 5
    assert report["unique_relevant_pairs"] == 3
    assert report["strategies"]["hybrid"]["warm"].recall == 1.0
    assert report["strategies"]["hybrid"]["cold"].recall == 0.0
    assert report["strategies"]["popularity"]["cold"].hit_rate == 0.0
    with pytest.raises(ValueError, match="no new interactions"):
        evaluate(catalog, events[:2], cutoff=CUTOFF, k=1)


def test_metrics_use_rank_and_all_relevant_items():
    result = ranking_metrics(
        {"a": ["irrelevant", "relevant"], "b": ["miss"]},
        {"a": {"relevant", "also-relevant"}, "b": {"target"}},
        k=2,
        catalog_size=6,
    )
    assert result.users == 2
    assert result.hit_rate == 0.5
    assert result.recall == 0.25
    assert result.ndcg == pytest.approx(0.5 / (1 + log2(3)))
    assert result.mrr == 0.25
    assert result.catalog_coverage == 0.5
    assert ranking_metrics({}, {}, k=1, catalog_size=6).recall is None


def test_read_csv_validates_catalog_and_interaction_contract(tmp_path):
    catalog_path = tmp_path / "catalog.csv"
    catalog_path.write_text("item_id,title,description\na,A,Read this\n", encoding="utf-8")
    catalog = load_catalog(catalog_path)
    events_path = tmp_path / "events.csv"
    events_path.write_text(
        "user_id,item_id,timestamp\na,a,2025-02-04T00:00:00Z\n", encoding="utf-8"
    )
    assert load_interactions(events_path, catalog) == [Interaction("a", "a", PRE)]
    with events_path.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["a", "other", "2025-02-04T00:00:00Z"])
    with pytest.raises(ValueError, match="unknown item"):
        load_interactions(events_path, catalog)
    with pytest.raises(ValueError, match="explicit UTC offset"):
        parse_timestamp("2025-02-04T00:00:00")


def test_cli_runs_packaged_synthetic_evaluation(monkeypatch, capsys):
    import json

    from recommender_system.cli import main

    monkeypatch.setattr("sys.argv", ["recommend", "evaluate"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["dataset"] == "synthetic_demo"
    assert report["training_events"] > 0
    assert report["strategies"]["hybrid"]["warm"]["users"] > 0
    assert report["strategies"]["popularity"]["cold"]["users"] > 0


@pytest.mark.parametrize("k", [True, 1.5, 0, 101])
def test_invalid_k_fails_early(catalog, k):
    with pytest.raises(ValueError, match="k must be an integer"):
        HybridRecommender(catalog, []).recommend("user", k=k)
    with pytest.raises(ValueError, match="k must be an integer"):
        evaluate(catalog, [], cutoff=CUTOFF, k=k)


def test_metrics_reject_invalid_rankings():
    with pytest.raises(ValueError, match="duplicate"):
        ranking_metrics({"a": ["x", "x"]}, {"a": {"x"}}, k=2, catalog_size=2)
    with pytest.raises(ValueError, match="at least one relevant"):
        ranking_metrics({"a": []}, {"a": set()}, k=1, catalog_size=1)
    with pytest.raises(ValueError, match="positive integer"):
        ranking_metrics({}, {}, k=1, catalog_size=0)
    with pytest.raises(ValueError, match="every target user"):
        ranking_metrics({}, {"a": {"x"}}, k=1, catalog_size=1)


def test_evaluation_work_limit_checked_before_ranking(catalog, monkeypatch):
    monkeypatch.setattr("recommender_system.evaluation.MAX_EVALUATION_WORK", 2)
    events = [Interaction("warm", "tent", PRE), Interaction("warm", "pad", CUTOFF)]
    with pytest.raises(ValueError, match="candidate-history work limit"):
        evaluate(catalog, events, cutoff=CUTOFF, k=1)


def test_evaluation_event_limit(catalog, monkeypatch):
    monkeypatch.setattr("recommender_system.evaluation.MAX_EVALUATION_EVENTS", 1)
    events = [Interaction("warm", "tent", PRE), Interaction("warm", "pad", CUTOFF)]
    with pytest.raises(ValueError, match="event limit"):
        evaluate(catalog, events, cutoff=CUTOFF, k=1)
