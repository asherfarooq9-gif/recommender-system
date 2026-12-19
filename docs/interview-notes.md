# Interview notes

## Walk through the system

Explain the data model first. Catalogue text becomes sparse TF-IDF item embeddings. Implicit events form binary audience vectors and user histories. Each item's ranking score blends cosine similarity to a user's text profile with average item-to-item collaborative similarity. The ranker removes seen items and produces component scores so the recommendation can be explained.

Run the warm-history example and the explicit cold-start seed example. Point out what happens when a new item has useful text and zero interactions, and how a new user without seeds falls back to popularity.

## Explain the evaluation

The cutoff is global. No event at or after that boundary can affect the training audiences, histories, or popularity. A user can appear only in the future and still be evaluated in the cold cohort. The catalogue and its text need to be from the pre-cutoff snapshot. Deduplication keeps repeated engagement from inflating target counts. Excluding repeat consumption fits the objective of recommending new items.

Compare Recall and NDCG when there are multiple relevant items. Recall says how many were surfaced. NDCG discounts relevant items at lower ranks. MRR describes the first relevant rank. Coverage says how much of the catalogue the strategy surfaces. Discuss why a synthetic run can demonstrate correctness while leaving real-world ranking quality unmeasured.

## Defend the choices

- The offline sparse embedding is reproducible, inspectable and cheap for the sample. A dense model could improve semantic matching, but its version and the data available at the cutoff must be tracked.
- The fixed blend is transparent. Choose a weight on a validation window, then freeze it and compare against the baselines on a later test window.
- Historical clicks are implicit, exposure-biased positives. Missing interactions can mean the item was never visible. An online test would need accurate exposure logging, guardrail metrics, and explicit allocation.
- This implementation scores the full catalogue at query time. At higher volume, generate candidates with nearest-neighbour and co-watch indexes, merge them with a popularity pool, and apply the same observed ranking and eligibility checks to the candidate set.
- Keep raw interaction IDs out of public reports, define retention and deletion requirements, and estimate the sample size needed before making deployment claims.

## CV wording

Built a hybrid item recommender that combines TF-IDF content embeddings and collaborative filtering, with chronological offline evaluation against three baselines and separate cold-start metrics.
