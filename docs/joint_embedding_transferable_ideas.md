# Transferable ideas from Noema for a joint-embedding project

Date: 2026-07-06

## Context

This repo is a prototype/research notebook for a **living idea memory graph**: typed nodes, relations, hyperedges, provenance, vector search, temporal updates, and graph/message-passing operators. For a tangential joint-embedding project, the transferable value is less “reuse this implementation as-is” and more “steal the representation discipline.”

Assumption: “joint embedding” means learning or maintaining a shared latent space across multiple object types, modalities, models, datasets, or views.

## High-value transferable ideas

### 1. Treat an embedding as state attached to a typed object, not the object itself

Noema’s core move is to represent ideas as typed records plus embeddings: `Paper`, `Passage`, `Figure`, `Claim`, `Method`, `Concept`, `UserNote`, etc. Transfer this directly: every vector should carry a type, provenance, confidence, version, and relation context.

For joint embeddings, this suggests a schema like:

```text
JointItem := {
  id,
  type: text | image | region | entity | claim | concept | audio | graph_node | ...,
  embedding,
  source/provenance,
  support examples,
  known aliases/contrasts,
  confidence,
  version,
  relations/hyperrelations
}
```

Why it matters: shared spaces fail silently when heterogeneous things are forced into anonymous vectors. Type + provenance makes errors inspectable.

### 2. Use graph constraints around the embedding space

Noema combines vector similarity with explicit graph edges: `supports`, `contradicts`, `refines`, `supersedes`, `same_as`, `part_of`, `has_evidence`, etc. Joint embedding can use the same pattern as training/eval constraints:

- positive pulls: `same_as`, `supports`, `part_of`, aligned text-image pairs
- negative pushes: `contradicts`, hard counterexamples, incompatible labels
- hierarchy constraints: coarse concept near fine concepts, but not collapsed into them
- temporal constraints: new version near old version unless `supersedes`/drift says otherwise
- hyperedge constraints: n-ary scientific/semantic relations, not just pairwise contrastive pairs

This is stronger than pure contrastive learning because it encodes relation semantics, not just “near/far.”

### 3. Preserve disagreement instead of averaging it away

Noema explicitly models contradictions/tension. For joint embedding, this is crucial: two modalities or sources can refer to “the same” concept under incompatible frames.

Transferable design:

- keep contradiction edges as first-class data
- track per-item tension/uncertainty
- avoid merging near-neighbors automatically
- use relation-specific adapters/maps when spaces disagree
- evaluate whether alignment hides meaningful conflict

This points toward **sheaf-style** or relation-conditioned alignment: each node/local context may have its own coordinate frame, with learned maps between frames.

### 4. Separate naming, alignment, and control

The concept-review docs distinguish discovery, grounding, validation, and manipulation. For joint embeddings:

- discovery: clusters/features/directions appear in the latent space
- grounding: humans/LLMs attach names and descriptions
- alignment: cross-modal/model items map together
- validation: interventions or downstream tests prove the mapping matters
- control: operators move/query/edit items safely

Do not assume a named dimension is causal, or that high retrieval similarity means semantic identity.

### 5. Represent concepts as subspaces/feature sets, not only single vectors

Noema recommends concept objects with direction/subspace/sparse-feature-set/causal-profile variants. Joint embedding should avoid overcommitting to a single prototype vector for complex concepts.

Useful representations:

- centroid/prototype for retrieval
- subspace for broad or hierarchical concepts
- sparse feature set for interpretability
- relation neighborhood for graph meaning
- intervention profile for causal meaning
- counterexample set for boundary definition

This helps w/ polysemy, hierarchy, and multimodal mismatch.

### 6. Add an operator layer over embeddings

Noema’s `propagate()` prototype has local, global, hyperedge, sheaf, SSM-like, and hybrid message-passing modes. For joint embedding, treat operators as first-class:

```text
h_i' = Update(
  h_i,
  typed_neighbor_messages,
  cross_modal_alignment_messages,
  hyperedge_messages,
  temporal_state,
  provenance/confidence features
)
```

Potential operators:

- projection: remove nuisance/spurious direction
- translation: map modality A frame to modality B frame
- composition: combine concepts predictably
- clamping/scaling: strengthen a concept factor
- graph propagation: update item from relational context
- temporal smoothing: maintain continuity across versions
- contradiction-aware diffusion: reduce confidence or split frames when neighbors disagree

### 7. Use provenance as an embedding-debug primitive

Noema attaches nodes/edges to source paths, pages, figures, passages, and evidence paths. Joint embedding should do the same.

Minimum debug metadata:

- exact source artifact/span/region
- extraction method/model
- timestamp/version
- preprocessing path
- nearest positive and negative supports
- relation path explaining why an item was retrieved/aligned

This makes embedding failures actionable: bad OCR, bad crop, stale version, false entity merge, modality shortcut, etc.

### 8. Build evaluation as report cards, not one aggregate score

Transfer Noema’s concept-eval axes directly:

| Axis | Joint-embedding adaptation |
|---|---|
| Decodability | Can target attributes be read from the shared space? |
| Alignment | Do matched items across modalities/models mean the same thing? |
| Causality | Does changing/ablating a factor affect downstream behavior as expected? |
| Locality | Does an edit/retrieval preserve unrelated semantics? |
| Robustness | Does alignment survive paraphrase, crop, style, domain, time shift? |
| Composability | Do composed concepts behave predictably? |
| Leakage | Does the shared space encode shortcut/private/non-concept info? |
| Human utility | Does the space help users debug/search/control faster? |

Avoid only reporting Recall@K or contrastive loss.

### 9. Use counterfactuals and hard negatives aggressively

Noema emphasizes supports, counterexamples, and generated counterfactuals. Joint embedding needs these for boundary quality.

Examples:

- same text, changed attribute
- same image, changed region/concept
- same entity name, different entity
- same claim, opposite evidence
- same object, different temporal version
- same concept label, different domain/frame

These should become both training pairs and audit cases.

### 10. Use visualization as a diagnostic, not proof

Noema’s 3D graph UI is useful for inspecting clusters, relation paths, contradictions, and provenance. Transfer that idea: build a simple embedding/graph inspector early.

Useful views:

- nearest neighbors by type
- cross-modal matched pairs
- contradiction/tension overlays
- temporal drift trails
- hyperedge/claim neighborhoods
- false-positive/false-negative galleries

Caution: good-looking layouts are not evidence of a good embedding.

## Directly reusable repo patterns

- `MemoryGraph` pattern: in-memory object model with typed nodes, edges, hyperedges, versions.
- `rank()` pattern: hybrid score = vector similarity plus confidence/type filters.
- `query()` pattern: vector seeds -> graph expansion -> evidence paths -> conflict surfacing.
- `propagate()` pattern: operator switchboard for local/global/hyper/sheaf/temporal updates.
- `graph_to_layout_data()` pattern: deterministic 3D layout data for UI inspection.
- Docs pattern: keep research assumptions, recommended stack, prototype plan, and evaluation axes in the repo beside the prototype.

## Non-transferable / caution

- Current embeddings are a toy hashing vectorizer; replace w/ real encoders.
- Current graph store is in-memory JSON; useful prototype, not scale architecture.
- Current message passing is heuristic; treat as interface sketch, not learned model.
- Do not overbuild a KG if the joint-embedding task only needs a clean paired dataset and baseline contrastive model.
- Do not let graph relations launder weak labels into “ground truth.” Keep confidence and provenance visible.

## Suggested first prototype for the joint-embedding project

1. Define 3-6 item types and relation types.
2. Create `JointItem` + `JointGraph` schema before model training.
3. Build a small paired/counterfactual dataset with provenance.
4. Train or plug in a baseline shared encoder.
5. Add graph-aware evaluation: same-as, contradiction, hierarchy, temporal drift, hard negatives.
6. Add a minimal inspector: nearest neighbors, evidence paths, type filters, drift, conflict overlays.
7. Only then add learned operators/adapters if baseline failures show frame mismatch or compositional gaps.

## One-sentence takeaway

The most transferable idea is: **a joint embedding should be a typed, provenance-bearing, relation-constrained latent workspace with explicit operators and report-card evaluation — not just a shared vector index.**
