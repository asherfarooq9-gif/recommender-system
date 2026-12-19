# Hybrid recommender system

A reproducible item recommender for implicit feedback. It combines sparse TF-IDF catalogue embeddings with item-to-item collaborative similarities. A global chronological holdout compares the hybrid with content, collaborative, and popularity baselines, including separate results for users with and without training history.

## Run the demo

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). The packaged demo and tests use synthetic records. The application performs no network calls.

```sh
uv sync --locked
uv run recommend rank --user alex --before 2025-03-01T00:00:00Z --k 3
uv run recommend rank --user new-user --seed-item grinder --k 3
uv run recommend evaluate --cutoff 2025-03-01T00:00:00Z --k 3
```

The CLI returns JSON with the dataset type. A recommendation entry includes its item ID, title, combined score, content and collaborative components, and training popularity count. An evaluation includes split sizes and metrics for every strategy and cohort. All metric values are computed when you run the command.

## Bring your own data

Supply a UTF-8 catalogue CSV with `item_id,title,description` and an event CSV with `user_id,item_id,timestamp`. Give timestamps a UTC offset, such as `2025-03-01T00:00:00Z`. Use a catalogue snapshot that was available at the evaluation cutoff so future metadata cannot enter training.

```sh
uv run recommend --catalog ./catalog.csv --events ./events.csv \
  evaluate --cutoff 2025-03-01T00:00:00Z --k 5
```

The CLI supports a maximum of 10,000 catalogue items and 100,000 events. Evaluation also caps the estimated per-strategy candidate and history comparisons at 5,000,000 and rejects larger jobs before ranking. This is an operation-count guard, and actual runtime depends on audience sizes and text. Use a representative smaller holdout or a scalable ranking engine for larger jobs. It validates item references and unique catalogue IDs. Use historical data only when serving a time-specific recommendation with `rank --before`.

## Ranking and evaluation

- **Content** encodes each title and description as a normalized TF-IDF vector. It compares each item with the normalized mean direction of the user's consumed and seeded items. New catalogue items can receive a score from their text.
- **Collaborative** averages item-to-item cosine similarities across the user's history. Each item is represented by the set of its distinct training users. Repeated events contribute one binary interaction per user and item.
- **Hybrid** uses a fixed weight of 0.55 for content and 0.45 for collaborative similarity. Each strategy excludes prior items and explicit seeds. Score ties use unique training user count, then item ID. A user with no history or seeds receives the popularity ranking.
- **Evaluation** trains on events strictly before the cutoff and holds out events at or after it. Only distinct, previously unseen user-item pairs count as relevant. Each strategy ranks the full eligible catalogue without sampled negatives. The report shows macro-averaged Hit Rate, Recall, NDCG, and MRR at K, and the share of catalogue items recommended across users. An empty cohort produces null metrics.

The synthetic data demonstrates behaviour and scoring mechanics. A real assessment needs historical catalogue snapshots, a separate validation period for weight tuning, and representative held-out data. Logged clicks also reflect availability and prior exposure. Popularity-based cold start can suppress long-tail coverage. Sparse lexical features miss semantic similarity between unfamiliar terms. The in-memory full-catalogue ranker is intended for small datasets.

## Checks

```sh
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked bandit -r src -q
```

See [interview notes](docs/interview-notes.md) for the main design tradeoffs and discussion prompts.

See the [local verification report](docs/verification.md) for the recorded checks.
