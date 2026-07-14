# Scientific-Idea Representation Fidelity Rubric

Status: frozen evaluation contract v1; final evaluation has not run.

This document is the promotion gate between the P1 experiment and any P2
sidecar or graph work. Existing P1 results are development evidence, not a pass
under this contract.

## Representation contract

An idea representation is the versioned tuple:

```text
(128-D learned summary, typed claim cards, evidence relations,
 source provenance, corpus version, model version, evaluation version)
```

The vector is an indexable summary. It is never treated as the complete idea or
as evidence. Definitions, mechanisms, evidence, limitations, extensions, open
questions, disagreements, and their provenance remain in the observation
bundle.

Each claim card must have one of the six existing observation types and a
source-backed relation of `supports`, `contradicts`, `qualifies`, or `neutral`.
Contradiction is a relation, not a seventh observation type. Repeated wording
from the same underlying source is one item of evidence, not independent
corroboration. Results must identify the artifact, corpus digest, model
configuration, evaluation protocol, source revision, and card locator used.

The current `ideas.json` now contains the complete typed observation bundle and
content-addresses its corpus, model, and protocol; `evaluation.json` holds the
matching audit and diagnostics. It remains an experiment artifact because the
frozen development diagnostic fails identity, evidence-discovery, coverage,
and source-addition gates.

## Prioritized use cases

| Priority | Use case | User-visible success |
| --- | --- | --- |
| 1 | Retrieve an idea from an unseen description | Correct idea ranks above close alternatives without title or ID leakage. |
| 2 | Explain a ranking | Result exposes relevant cards from independent, revisioned sources. |
| 3 | Compare two ideas | Definitions, mechanisms, evidence, and limitations stay separated and cited. |
| 4 | Explore related ideas | Neighbors reflect defensible scientific relationships, not only class separation. |
| 5 | Find decision-changing evidence | System surfaces missing or contradictory evidence likely to alter the representation. |
| 6 | Track corpus revisions | Redundant additions are stable; substantive evidence changes are visible and attributable. |

Only priorities 1 and 2 are required for promotion beyond P1. The others remain
internal evaluation targets until those two pass; no CLI or API is justified
before then.

## Fidelity rubric

Score each dimension from 0 through 3. A score of 2 is the minimum useful level.
No dimension may be averaged away: promotion requires every dimension to score
at least 2 and every gate below to pass.

| Dimension | 0 — invalid | 1 — diagnostic only | 2 — useful | 3 — strong |
| --- | --- | --- | --- | --- |
| Identity | Labels, titles, or source identity drive results. | Seen-source separation works but close ideas remain confused. | Unseen-source retrieval and pre-registered contrastive pairs pass. | Gains hold for every idea and diagnosed confusion pair. |
| Coverage | Vector or title stands in for the idea. | Definition and mechanism dominate; caveats disappear. | All available observation types remain retrievable; absent coverage is reported. | Independent perspectives, evolution, and unresolved questions are also covered. |
| Relational fidelity | Neighbors are arbitrary or merely far apart. | Same/cross separation passes but neighbors are unstable. | Pre-registered relationships and source-grounded neighbor review pass. | Neighbors remain stable under initialization and redundant source changes while reacting to substantive evidence. |
| Source robustness | One source determines the representation. | Mean ablation looks stable but important per-idea failures remain. | Per-source ablation and addition tests pass against hashing. | Independent descriptions agree and no source family dominates. |
| Predictive fidelity | Training loss is the only signal. | Held-out prediction fails a baseline or only a selected run passes. | Frozen final runs beat hashing, untrained, and type-only baselines. | Gains hold per idea, source, and observation type. |
| Provenance fidelity | Interpretations cannot be traced. | URLs exist but cards, revisions, relations, or locators are missing. | Every displayed claim and score explanation traces to a validated card and source revision. | Changes and disagreements are also attributable across artifact versions. |
| Usefulness | Only an eight-label demo works. | Plots and metrics are available. | One pre-registered research-navigation task improves over mean hashing. | Two or more tasks improve without provenance or coverage regressions. |

## Frozen evaluation protocol

### Units and leakage rules

- The split unit is a whole source. Cards from a held-out source never enter
  training, prototypes, hard-negative selection, or threshold tuning.
- `split_seed` controls source assignment only. `init_seed` controls model
  initialization and optimization only. The implementation must expose and
  persist both before this protocol is run.
- The title, idea ID, source ID, URL, revision, locator, and evaluation labels
  are never model inputs.
- Every model and baseline uses the same corpus digest, source masks, candidate
  set, and frozen text features.
- Per-card results roll up to source, idea, split seed, and initialization seed;
  aggregate scores never replace those tables.

### Development and final runs

| Suite | Split seeds | Initialization seeds | Use |
| --- | --- | --- | --- |
| Smoke | `7` | `7` | Regression check only; never acceptance evidence. |
| Development | `0..15` | `101, 202, 303` | Objective, corpus, and threshold development. |
| Final v1 | `16..31` | `101, 202, 303` | Run once after corpus, code, relationship judgments, queries, and thresholds are frozen. |

Development and final suites are full Cartesian products. Report each run and
first average initialization seeds within each split seed. Compare systems with
a paired bootstrap over the 16 split-seed means (10,000 resamples, bootstrap
seed 0) and report the mean delta and 95% interval. A final-suite failure may
inform a new protocol version, but the v1 result remains recorded; it may not be
reclassified as development data.

Any corpus, query, judgment, feature, objective, or threshold change invalidates
the final artifact digest. Source corrections require a new corpus version and
a new, previously unused final split range.

### Pre-registered evaluation assets

Freeze these before the Final v1 run:

1. Source masks for every `(split_seed, idea_id)`.
2. At least three independently written unseen-description queries per idea.
3. Contrastive queries for every diagnosed confusion pair, including
   GraphRAG/hypergraph retrieval and representation engineering/sparse feature
   methods.
4. Related and unrelated idea pairs with source-grounded rationales.
5. Relevance judgments for definition, mechanism, evidence, limitation,
   extension, open-question, and disagreement cards.
6. Redundant-source and substantive-new-evidence additions that are excluded
   from training.

## Evaluation matrix and fixed acceptance policy

`Δ` always means trained JEPA minus mean hashing, except error metrics where it
means hashing error minus trained error so that positive is better. `CI` means
the paired-bootstrap 95% interval defined above.

| Gate | Evaluation unit and metric | Required baselines | Final v1 acceptance |
| --- | --- | --- | --- |
| Prediction | Held-out-card cosine error, macro by source, idea, and type | Mean hashing, frozen random/untrained encoder, type-only predictor | Mean `Δ > 0`, `CI.low > 0`, and trained error is lower than every baseline. No idea loses to hashing by more than `0.05`. |
| Retrieval | Held-out-source rank against context-only idea prototypes; MRR and top-1 | Mean hashing and untrained encoder | MRR `Δ > 0` with `CI.low > 0`; mean top-1 is no worse; at most 25% of split seeds lose MRR by more than `0.02`; no idea's MRR trails hashing by more than `0.10`. |
| Identity | Accuracy on frozen unseen-description and contrastive-query sets; full rank/confusion table | Mean hashing | At least 80% macro accuracy, positive improvement over hashing, and at least 75% accuracy for each registered confusion pair. |
| Geometry | Same-idea minus cross-idea source-view cosine gap; frozen related-vs-unrelated pair ordering | Mean hashing and untrained encoder | Gap is positive with `CI.low > 0`; at least 75% of registered pair orderings are correct. |
| Neighbor stability | Mean Jaccard@3 across initialization seeds and leave-one-source-out artifacts, per idea | Mean hashing | At least `0.50` for every idea and no worse than hashing in macro mean. At least 80% of displayed edges are judged defensible by two reviewers with citations; disagreements are shown, not discarded. |
| Source ablation | Cosine between full and each leave-one-source-out idea vector; worst source and source-family tables | Mean hashing | Macro stability is no worse than hashing; no idea is worse by more than `0.02`; the worst omitted source remains identifiable. |
| Source addition | Drift from frozen vector after redundant and substantive additions; neighbor/card changes | Mean hashing and unchanged artifact | Redundant-addition drift is no greater than the 95th percentile of ordinary leave-one-source-out drift. Every substantive addition either moves the vector more than redundant controls or changes a top-3 neighbor/card, and the change traces to the new cards. |
| Coverage | Recall@5 for frozen type-specific evidence queries, macro by observation type | Mean hashing | At least `0.80` macro recall and no type below `0.60`. Every available limitation and contradictory/qualifying card remains in the bundle and is reachable through a cited result. |
| Provenance | Schema/link audit of every result card and artifact field | None; absolute gate | 100% of cards resolve to a committed source ID, URL, revision, and locator; 100% of displayed interpretations cite cards; corpus/model/evaluation digests match. Any dangling or mismatched item fails the gate. |
| Usefulness | Frozen evidence-discovery task: nDCG@5 and Recall@5 over source cards for at least 24 queries | Mean hashing | nDCG@5 improves by at least `0.05` absolute with `CI.low > 0`; Recall@5 is no worse; every returned card is provenance-backed. |
| Reproducibility | Repeat one final `(split_seed, init_seed)` run on deterministic CPU | Prior run | Metrics match within `1e-6`; serialized vectors match within `1e-6`; corpus, model, masks, and protocol digests match exactly. |

### Gate boundaries

- **Retrieval gate:** prediction, retrieval, and identity rows.
- **Geometry gate:** geometry, neighbor stability, source ablation, and source
  addition rows.
- **Provenance gate:** coverage and provenance rows.
- **Downstream usefulness gate:** usefulness row.
- Reproducibility is mandatory for every gate.

PCA and nearest-neighbor plots remain diagnostics. They cannot satisfy a row by
themselves.

## Promotion decision

Promote beyond P1 only when:

1. every matrix row passes on untouched Final v1 runs;
2. every fidelity dimension scores at least 2;
3. all per-idea, per-source, per-type, and confusion tables are published;
4. the artifact contains or content-addresses the complete observation bundle;
5. known limitations and unstable neighbors are recorded.

Otherwise keep graph integration blocked. Improve corpus fidelity or the
smallest diagnosed objective term before increasing model capacity. A
pretrained scientific encoder is allowed only after frozen-hashing features are
shown to be the limiting factor under this matrix.
