# Scientific-Idea Corpus Fidelity Audit

Audit date: 2026-07-14  
Corpus digest: `539870168b6666c7068dec8ee399d4a80e32ff4043b2aa32ba2f9173180f38a5`  
Protocol: `data/idea_fidelity_protocol_v1.json` v1,
`1e6689b5c8fcdc983dba826233bd64758ea68cc4e4354d5428f90af11b75ec64`  
Smoke artifact: `20f751e579b14d222744fc2b1454a45c52903c9f640d9d061f9fa9565c290496`  
Final v1 remains unrun.

Scope: this audit checks committed manifests/cards, coverage, evidence relations,
and cross-bundle boundaries. It does not re-extract all 102 claims from the full
source texts; independent source-text adjudication remains required before
Final v1.

## Inventory

- 8 ideas, 34 sources, and 102 claim cards.
- 32 papers, 1 code repository, and 1 research report.
- Every card has a stable ID, type, evidence relation, source revision, section,
  and locator.
- Relations: 46 support, 36 neutral, 17 qualify, and 3 contradict.
- Exact duplicate card text: none. This does not establish source independence.

| Idea | Sources | Cards | Missing type | Explicit contradiction |
| --- | ---: | ---: | --- | --- |
| Causal representation | 4 | 12 | None | Invariance is insufficient for identification. |
| Concept bottlenecks | 4 | 12 | OpenQuestion | None. |
| Continual KG embeddings | 4 | 12 | OpenQuestion | Entity interference inflates reported performance. |
| GraphRAG | 4 | 12 | OpenQuestion | None. |
| Hypergraph retrieval | 4 | 12 | OpenQuestion | None. |
| JEPA | 6 | 18 | None | Fixed distractors can defeat moving-signal localization. |
| Representation engineering | 4 | 12 | OpenQuestion | None. |
| Sparse autoencoders | 4 | 12 | None | None. |

## Findings

1. **Coverage is regular but shallow.** Every source contributes three cards.
   Five ideas lack an open-question card; evidence and mechanisms dominate.
2. **Disagreement is underrepresented.** Only three cards explicitly contradict
   a claim, across three ideas. The other five bundles can currently imply more
   consensus than the source set establishes.
3. **Source diversity is narrow.** Nearly all sources are method papers. There
   are few independent replications, surveys, negative results, implementation
   reports, or later reassessments.
4. **Evidence is not replication.** Multiple papers reporting improvements are
   independent documents but often compare related methods on author-selected
   benchmarks. They must not be counted as repeated confirmation of one claim.
5. **Temporal fidelity is incomplete.** Revisions are pinned, but manifests do
   not record publication dates or explicit supersession relations. Evolution
   can be inferred only from individual source revisions.
6. **Boundaries are now testable.** Frozen contrastive queries distinguish
   pairwise/community graph retrieval from n-ary hypergraph retrieval, and
   activation steering directions from sparse dictionary decomposition.

## Seed-7 development diagnostic

This is a smoke run, not Final v1 evidence.

| Diagnostic | Trained | Mean hashing | Result |
| --- | ---: | ---: | --- |
| Unseen-description identity accuracy | 0.9167 | 0.9583 | Fails baseline comparison. |
| Evidence Recall@5 | 0.6667 | 0.8819 | Fails coverage/usefulness gate. |
| Evidence nDCG@5 | 0.6373 | 0.7746 | Fails usefulness gate. |
| Contrastive-query accuracy | 0.8824 | — | Passes threshold in this run. |
| Relationship ordering accuracy | 1.0000 | — | Diagnostic only; two trials. |
| Source-ablation neighbor Jaccard@3 floor | 0.7500 | — | Numeric threshold passes; review remains pending. |
| Substantive-addition drift exceeds redundant drift | 0.3750 | — | Fails source-change gate. |
| Evidence type Recall@5 floor | 0.5000 | — | Fails 0.60 floor. |
| Provenance coverage | 1.0000 | — | Passes absolute gate. |

The learned projection still passes the historical P1 held-out-source ranking
gate, but it degrades independent identity queries and card discovery relative
to hashing. This is exactly why retrieval-label success is not representation
acceptance.

Source ablation changes JEPA neighbors among concept bottlenecks, continual KG
embeddings, and sparse autoencoders; representation engineering also has
unstable neighbors. Several full-vector neighbors lack a pre-registered
scientific rationale. The numeric Jaccard result therefore does not satisfy the
source-grounded neighbor-review gate.

## Decisions

- Keep P2 and Final v1 blocked.
- Do not increase model capacity.
- Add source-grounded open questions and genuine counterevidence first,
  prioritizing the five bundles with no contradiction and the five with no open
  question.
- Re-review source-addition fixtures where “substantive” evidence moved the
  vector less than a redundant control.
- Implement multi-seed aggregation and neighbor consistency only after the
  corpus changes are frozen under a new digest.
