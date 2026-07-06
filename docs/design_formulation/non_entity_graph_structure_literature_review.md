# Non-Entity Graph Structure: Literature Review and Design Recommendation

Date: 2026-07-06

## Question

The current graph conception leans too heavily on explicit `Entity` objects. That is brittle in practice: entity boundaries are ambiguous, extraction is noisy, multimodal artifacts do not always reduce to named entities, and the useful unit of retrieval may be a project, claim, method, experimental pattern, figure, note, or latent theme.

This review asks whether the graph substrate should be broader, e.g. project/literature/workspace objects, or whether Noema should use fuzzy objects discovered in a shared/projected latent space.

## Short answer

Yes: Noema should demote `Entity` from a primary graph primitive to an optional annotation over a more general **evidence-first latent object graph**.

Recommended core:

```text
GraphObject :=
  Anchor        # source-grounded artifact: doc/page/section/figure/table/note/commit/message
| Scope         # user/work context: project, literature area, question, experiment, reading list
| Assertion     # claim, observation, hypothesis, result, decision, contradiction
| LatentObject  # discovered fuzzy concept/cluster/subspace/prototype set
| RelationEvent # n-ary relation/hyperedge with roles, evidence, confidence, provenance
| Name          # optional label/alias/entity surface form, not identity
```

`Entity` remains useful, but only as one possible `Name`/alias layer or as a high-confidence `LatentObject` grounded by evidence. Identity should be probabilistic and revisable, not baked into ingestion.

## Why entity-first graph construction fails

Entity-first graphs assume the world can be reliably segmented into named objects before the system knows what the user needs. For literature/project memory this is usually false.

Problems:

1. **Boundary ambiguity:** “GraphRAG,” “LightRAG-style graph + vector retrieval,” “dynamic multimodal memory graph,” and “living idea memory graph” can be separate objects or variants of one object depending on task.
2. **Premature ontology:** extraction forces labels before enough context exists.
3. **Surface-form bias:** named people, datasets, and systems dominate over unnamed but important ideas, tensions, methods, failure modes, and experimental patterns.
4. **Multimodal mismatch:** figures, layouts, tables, equations, diagrams, and slides often carry meaning that is not reducible to entities.
5. **Scientific n-arity:** claims usually bind more than two things: method, dataset, metric, setting, evidence, caveat, and time.
6. **Living-memory drift:** project concepts evolve; fixed entity IDs make merging/splitting expensive.

The literature increasingly supports hybrid graph/vector/memory systems, but not a rigid entity ontology as the only substrate.

## Literature findings

### 1. GraphRAG argues for heterogeneous relational structure, not just entities

The 2025 GraphRAG survey frames graphs as valuable because they encode heterogeneous relational information and because domain-specific graph structure changes retrieval design. It explicitly separates query processing, retrieval, organization, generation, and data source design rather than assuming one universal entity graph.

Implication for Noema: use graph structure as a retrieval and reasoning substrate, but keep node/edge semantics domain-adaptive. `Entity` should not be the universal node type.

Source: [Retrieval-Augmented Generation with Graphs (GraphRAG)](https://arxiv.org/abs/2501.00309).

### 2. LightRAG supports graph + vector retrieval with incremental updates

LightRAG criticizes flat representations and combines graph structures with vector representations. Its useful design signal is dual-level retrieval: low-level/local details plus high-level/global knowledge discovery, plus incremental update support.

Implication: Noema should maintain both artifact-level anchors and higher-order latent/project objects. Incremental graph updates should attach new evidence first, then update latent objects asynchronously.

Source: [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779).

### 3. HippoRAG treats retrieval as long-term memory integration

HippoRAG combines LLMs, knowledge graphs, and Personalized PageRank to integrate new experiences into a memory index. The closest fit is not “entity database”; it is memory consolidation over a graph of retrievable units.

Implication: project/literature/workspace scopes should be first-class. A `Scope` can act like an episodic/semantic memory basin over artifacts, assertions, and latent objects.

Source: [HippoRAG](https://arxiv.org/abs/2405.14831).

### 4. Multimodal GraphRAG pushes beyond text entities

RAG-Anything reconceptualizes multimodal content as interconnected knowledge objects across text, images, tables, formulas, and other modalities, using dual-graph construction and cross-modal hybrid retrieval. MMGraphRAG similarly argues that shared multimodal embeddings alone miss knowledge structure and logical chains; it builds multimodal KGs using visual scene graphs, text KGs, and cross-modal linking.

Implication: Noema should treat pages, figures, tables, equations, crops, captions, and layout regions as `Anchor` objects. Entity extraction should be downstream of document/artifact structure, not a prerequisite.

Sources:

- [RAG-Anything](https://arxiv.org/abs/2510.12323)
- [MMGraphRAG](https://arxiv.org/abs/2507.20804)
- [Multimodal RAG for Unstructured Data / MAHA](https://arxiv.org/abs/2510.14592)

### 5. HyperGraphRAG shows binary entity edges are too weak

HyperGraphRAG directly identifies a limitation of standard GraphRAG: binary edges cannot model real n-ary relations well. It proposes hyperedges for facts involving more than two participants.

Implication: Noema should represent scientific/project structure as `RelationEvent` hyperedges with typed roles:

```text
RelationEvent {
  relation_type: "improves" | "contradicts" | "uses" | "evaluates" | ...,
  roles: {
    method: object_id,
    dataset: object_id,
    metric: object_id,
    baseline: object_id,
    evidence: anchor_id,
    caveat: assertion_id
  },
  confidence,
  provenance,
  valid_time
}
```

Source: [HyperGraphRAG](https://arxiv.org/abs/2503.21322).

### 6. Concept methods support latent discovery, but not as the whole system

TCAV/CAVs use directions in internal model state for user-defined concepts. ACE automatically extracts visual concepts. Concept bottleneck models and post-hoc CBMs show the value of concept-level debugging, but also expose the cost of requiring known concept vocabularies or annotations.

Implication: Noema should not require users to define all entities/concepts up front. Instead:

- discover candidate `LatentObject`s from embeddings, co-activation, graph neighborhoods, and repeated retrieval contexts;
- label them later using examples/counterexamples and LLM-generated descriptions;
- keep human names as mutable annotations.

Sources:

- [TCAV](https://arxiv.org/abs/1711.11279)
- [ACE](https://arxiv.org/abs/1902.03129)
- [Post-hoc Concept Bottleneck Models](https://arxiv.org/abs/2205.15480)
- [α-TCAV, 2026](https://arxiv.org/abs/2605.15688)

### 7. Sparse autoencoders support discovered feature spaces

SAE work shows a practical path for discovering interpretable latent features without predeclared labels. Gemma Scope releases open JumpReLU SAEs across Gemma 2. SAE universality work suggests feature spaces can sometimes align across models. Anthropic’s 2026 scaling work reports features for concrete entities and abstract concepts, but also notes incomplete coverage and incomplete faithfulness evaluation.

Implication: SAEs/dictionary learning are useful for `LatentObject` discovery and naming, but they should not become authoritative truth. They produce candidates with support examples, not stable identities.

Sources:

- [Gemma Scope](https://arxiv.org/abs/2408.05147)
- [JumpReLU SAEs](https://arxiv.org/abs/2407.14435)
- [Sparse Autoencoders Reveal Universal Feature Spaces](https://arxiv.org/abs/2410.06981)
- [Scaling Monosemanticity, 2026](https://arxiv.org/abs/2605.29358)

### 8. Fuzzy geometric objects are better than point identities

Probabilistic box embeddings model uncertain KG entities as regions rather than points, enabling calibrated probabilistic semantics and intersections. More generally, fuzzy object representations can be:

- centroid/prototype vector;
- distribution: mean + covariance;
- box/region in embedding space;
- subspace/direction set;
- sparse feature set;
- exemplar/counterexample set;
- graph neighborhood signature.

Implication: a Noema object should support soft membership:

```text
membership(anchor_or_assertion, latent_object) -> [0, 1]
```

This makes merge/split/relabel operations cheap and avoids irreversible entity decisions.

Source: [Probabilistic Box Embeddings for Uncertain Knowledge Graph Reasoning](https://arxiv.org/abs/2104.04597).

### 9. Sheaf-style structure fits typed projections and local frames

Sheaf neural networks generalize graph diffusion by allowing edge-specific maps and relation-dependent structure. Heterogeneous sheaf work uses sheaves to encode node/edge type heterogeneity in the data structure rather than only in model architecture.

Implication: Noema can use a shared/projected latent space without forcing every object into one global coordinate system. Each object type or scope can have a local embedding frame, with learned/projected maps between frames:

```text
project(anchor_embedding, from="pdf_page", to="idea_space")
project(latent_object, from="project_space", to="literature_space")
restrict(scope_object, relation_context) -> local coordinates
```

This directly supports the user’s “shared/projected latent space” intuition.

Sources:

- [Sheaf Neural Networks](https://arxiv.org/abs/2012.06333)
- [Heterogeneous Sheaf Neural Networks](https://arxiv.org/abs/2409.08036)

## Recommended model

### Core primitive: `GraphObject`

Replace entity-centric modeling with a generic object record:

```text
GraphObject {
  id,
  kind: Anchor | Scope | Assertion | LatentObject | RelationEvent | Name,
  embeddings: {
    raw_space?: vector,
    text_space?: vector,
    vision_space?: vector,
    idea_space?: vector,
    project_space?: vector
  },
  support: [AnchorRef],
  provenance,
  confidence,
  created_at,
  updated_at,
  valid_time?,
  aliases?,
  metadata
}
```

### `Anchor`: evidence before abstraction

`Anchor` is any source-grounded artifact:

- document, paper, page, section, paragraph;
- figure/table/equation/caption/region;
- user note, prompt, chat turn, commit, issue, experiment output;
- code symbol or file;
- external URL or citation.

Anchors are stable. Higher objects can change.

### `Scope`: generalizes project/literature/etc.

Use `Scope` for broad context containers:

- project;
- literature area;
- reading list;
- user investigation;
- research question;
- experiment;
- sprint/phase;
- “view” over a corpus.

`Scope` is the generalizable replacement for “project/literature/etc.” It is not just a folder; it is a queryable context with membership, priorities, vocabulary, local embeddings, and temporal state.

### `LatentObject`: fuzzy discovered object

`LatentObject` is the entity-discovery layer:

```text
LatentObject {
  id,
  label?: string,
  description?: string,
  representation: {
    prototypes: [vector],
    subspace?: matrix,
    box?: {min, max},
    distribution?: {mean, covariance},
    sparse_features?: [feature_id],
    exemplars: [AnchorRef],
    counterexamples: [AnchorRef]
  },
  membership_model,
  support,
  competing_objects,
  merge_split_history
}
```

Names attach after discovery. Identity is evaluated by support, not asserted by extraction.

### `RelationEvent`: hyperedge over roles

Use relation events for claims and structure:

- `paper A uses method B on dataset C`;
- `claim X contradicts result Y under condition Z`;
- `figure F supports assertion A`;
- `project decision D supersedes old approach O because evidence E`.

This preserves scientific/project semantics better than pairwise entity edges.

## Retrieval implications

Use multi-stage retrieval:

1. **Anchor retrieval:** dense/sparse/late-interaction retrieval over source artifacts.
2. **Scope retrieval:** find active projects/literature contexts/views.
3. **Latent object retrieval:** retrieve fuzzy concepts by membership, examples, subspace, or graph neighborhood.
4. **Relation retrieval:** traverse assertions/hyperedges for role-compatible evidence.
5. **Consolidation:** update object memberships and labels after repeated evidence.

This keeps retrieval grounded while allowing higher-level idea discovery.

## Ingestion pipeline

Recommended ingestion order:

1. Create anchors from source structure.
2. Embed anchors into modality-specific spaces.
3. Project anchors into one or more shared idea spaces.
4. Extract assertions and relation events where evidence is explicit.
5. Discover candidate latent objects from clusters, co-retrieval, citations, graph motifs, SAE features, and user activity.
6. Label latent objects from exemplars/counterexamples.
7. Promote only stable, useful latent objects into named objects.
8. Periodically split/merge/relabel based on new support.

Do not block ingestion on entity extraction.

## Practical schema migration

Near-term, keep existing graph code but reinterpret entity-like records:

| Old idea | New role |
|---|---|
| `Entity` | optional `Name` or high-confidence `LatentObject` |
| `Document` | `Anchor` |
| `Chunk` | `Anchor` |
| `Claim` | `Assertion` |
| `Topic` / `Concept` | `LatentObject` |
| `Project` / `Literature` | `Scope` |
| binary edge | simple relation or projected view of `RelationEvent` |
| embedding | one representation attached to any `GraphObject` |

Minimal implementation target:

```text
GraphObject(kind, payload, embeddings, support, provenance)
RelationEvent(type, roles, support, confidence)
Membership(object_id, member_id, score, evidence)
Projection(from_space, to_space, object_id, vector, confidence)
```

## Design rules

1. **Evidence first:** stable anchors before abstractions.
2. **Names are annotations:** never use a label as identity.
3. **Objects are fuzzy:** membership is scored, reversible, and evidence-backed.
4. **Scopes are first-class:** project/literature/workspace/query contexts organize memory.
5. **Relations can be n-ary:** scientific/project claims need role-bearing hyperedges.
6. **Multiple spaces, not one ontology:** use local frames and projections.
7. **Discovery before definition:** latent objects can exist unnamed.
8. **Validation by retrieval utility:** object quality is measured by query/reasoning performance and human correction, not extraction confidence alone.

## Bottom line

The graph should not be an entity graph. It should be a **dynamic, multimodal, evidence-grounded object graph** with:

- stable anchors for source material;
- broad scopes for project/literature contexts;
- fuzzy latent objects for discovered ideas/entities/themes;
- role-bearing relation events for claims and structure;
- names/entities as mutable labels over evidence-backed objects.

This preserves the benefits of GraphRAG and knowledge graphs while avoiding the practical failure mode of requiring clean entity definitions up front.
