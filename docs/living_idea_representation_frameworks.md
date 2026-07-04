# Living Idea Representation: Literature Search and Framework Recommendation

Date: 2026-07-04

Question: among the current concept/latent-space ideas in `docs/`, is there a better-suited framework for a queryable, living representation of an idea built from scientific literature, multimodal artifacts, user input, and continual/online updates?

## Short answer

Yes. The best-matching external framework is not a pure concept-modeling framework. It is a **dynamic multimodal memory graph / GraphRAG system**: a knowledge graph or hypergraph plus vector indexes, provenance, temporal/versioned updates, and optional concept-feature layers.

The closest named families in recent literature are:

1. **LightRAG-style graph + vector RAG** for efficient retrieval and incremental updates.
2. **RAG-Anything / multimodal GraphRAG** for PDFs, slides, figures, tables, formulas, and text as interlinked multimodal entities.
3. **HippoRAG-style long-term memory** for continuous integration of new experiences/documents using a KG-like memory index.
4. **Dynamic/temporal knowledge graphs + continual KG embeddings** for explicit evolution, timestamps, drift, and online updates.
5. **HyperGraphRAG** when scientific claims involve n-ary relations rather than simple binary triples.

The existing `Concept Graph Latent Workspace` remains directionally correct, but it should be reframed as a **Dynamic Multimodal Scientific Memory Graph** rather than only a latent concept workspace.

## Why the earlier concept frameworks are insufficient alone

The prior review covered CAVs, CBMs, SAEs, representation engineering, VLM/open-vocabulary spaces, diffusion latent editing, and causal representation learning. These are useful layers, but none is a full living idea substrate:

| Framework | Useful for | Missing for this use case |
|---|---|---|
| CAVs / probes | Known contrastive concepts | Poor open-ended queryability, weak provenance, weak multimodal ingestion |
| CBMs | Human-readable concept variables | Requires known concept vocabulary; brittle for evolving open-world ideas |
| SAEs / sparse features | Machine-native latent concept discovery | Not a document/user-memory system; online updates are hard |
| VLM/open-vocab spaces | Multimodal alignment and retrieval | Embedding space is not an ontology; weak explicit relations/provenance |
| Causal representation learning | Validating meaningful variables | Framework for claims, not a storage/retrieval architecture |
| Diffusion latent editing | Visual counterfactuals | Not suited to scientific idea memory |

Conclusion: these should be **components** inside a broader memory graph, not the core representation by themselves.

## Better-suited literature/frameworks

### 1. GraphRAG / knowledge-graph RAG

GraphRAG treats graph structure as a retrieval substrate rather than relying only on flat text chunks. A 2025 GraphRAG survey frames graphs as useful because they encode heterogeneous relational information and make RAG design domain-aware rather than purely vector-space retrieval.

Why it fits:
- Queryable via graph traversal, semantic retrieval, and structured filters.
- Captures relations among papers, claims, methods, hypotheses, artifacts, people, datasets, and evidence.
- Better for multi-hop questions than flat chunks.
- Natural home for provenance and confidence.

Limitation:
- Baseline GraphRAG may be expensive to construct and often assumes mostly textual inputs.
- Many systems use binary triples, which can be too weak for scientific claims.

Key source: [Retrieval-Augmented Generation with Graphs / GraphRAG survey](https://arxiv.org/html/2501.00309v2).

### 2. LightRAG

LightRAG combines graph structures with vector representations and emphasizes dual-level retrieval: low-level/local details plus high-level/global knowledge discovery. Its abstract also highlights an incremental update algorithm for integrating new data.

Why it fits especially well:
- Strong candidate for the initial implementation backbone.
- Explicit graph + vector hybrid.
- Designed to avoid fragmented answers from flat chunks.
- Incremental update support maps directly to the “living” requirement.

Limitation:
- Primarily text-centric unless paired with multimodal ingestion.
- Does not itself solve causal validation or scientific claim quality.

Key source: [LightRAG: Simple and Fast Retrieval-Augmented Generation](https://arxiv.org/abs/2410.05779).

### 3. HippoRAG / long-term memory RAG

HippoRAG is explicitly motivated by long-term memory: integrating new experiences after pretraining while avoiding catastrophic forgetting. It combines LLMs, knowledge graphs, and Personalized PageRank to retrieve through a hippocampal-index-like memory graph.

Why it fits:
- Closest conceptual match to “living idea memory.”
- Treats retrieval as memory integration, not just search.
- Good for multi-hop integration over new documents.
- Retrieval can evolve without immediate model weight updates.

Limitation:
- Mostly text/document memory; multimodal support needs added components.
- It is a retrieval/memory framework, not a full scientific ontology or idea-evaluation system.

Key source: [HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models](https://arxiv.org/abs/2405.14831).

### 4. RAG-Anything and multimodal GraphRAG

RAG-Anything argues that real repositories contain text, visuals, tables, formulas, and other modalities, and reconceptualizes multimodal content as interconnected knowledge entities. It uses dual-graph construction and cross-modal hybrid retrieval.

Why it fits:
- Best match for PowerPoints, PDFs, figures, tables, equations, diagrams, and text together.
- Represents multimodal artifacts as linked entities rather than isolated chunks.
- Supports structural + semantic retrieval.
- Good default ingestion model for scientific literature and slide decks.

Limitation:
- Multimodal RAG is still young; benchmarks may not match scientific-idea synthesis.
- Needs provenance, contradiction tracking, and update/version semantics added explicitly.

Key sources:
- [RAG-Anything: All-in-One RAG Framework](https://arxiv.org/abs/2510.12323)
- [Multimodal RAG for Unstructured Data: Modality-Aware KGs with Hybrid Retrieval](https://arxiv.org/abs/2510.14592)
- [MMGraphRAG / multimodal knowledge graph RAG](https://arxiv.org/html/2507.20804v2)

### 5. ColPali / visual document retrieval

ColPali embeds document pages directly as images using a VLM and late-interaction retrieval, avoiding brittle OCR-first pipelines for visually rich pages.

Why it fits:
- Practical ingestion layer for scientific PDFs and slide decks.
- Captures layout, tables, plots, diagrams, and visual cues.
- Complements graph extraction: retrieve visually relevant pages, then extract entities/claims.

Limitation:
- Retrieval layer only; it does not produce a living conceptual graph by itself.

Key source: [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449).

### 6. Dynamic/temporal knowledge graphs

Survey literature on KG evolution distinguishes static, dynamic, temporal, and event KGs. Static triples are explicitly limited because real knowledge changes; dynamic KGs continuously collect and update knowledge for timeliness.

Why it fits:
- Directly addresses evolving ideas.
- Supports timestamps, supersession, evidence freshness, contradiction, and belief revision.
- Better than unversioned vector stores for “what did we believe when?” questions.

Limitation:
- Temporal KG methods are often more about facts/events than fuzzy research ideas.
- Need custom schema for claims, hypotheses, confidence, and provenance.

Key source: [On the Evolution of Knowledge Graphs: A Survey and Perspective](https://arxiv.org/html/2310.04835v3).

### 7. Continual knowledge graph embeddings

Continual KG embedding work targets the problem of adding new entities/relations without relearning everything from scratch. Daruna et al. frame the core issue: many systems assume all concepts are known in advance, while real agents observe new concepts over time.

Why it fits:
- Relevant for online updates to graph embeddings.
- Helps avoid full re-embedding/retraining after every update.
- Gives a more principled path for evolving latent representations over a KG.

Limitation:
- This is a model-training layer, not an end-user idea representation.
- Continual updates require drift/forgetting evaluation.

Key sources:
- [Continual Learning of Knowledge Graph Embeddings](https://arxiv.org/abs/2101.05850)
- [Continual Graph Learning: A Survey](https://arxiv.org/html/2301.12230v2)
- [Bayesian-Guided Continual Knowledge Graph Embedding](https://arxiv.org/html/2508.02426v3)

### 8. HyperGraphRAG / hypergraph knowledge representation

HyperGraphRAG argues that ordinary graph edges are limited to binary relations, while many real facts involve n-ary relations. It models such facts as hyperedges and retrieves both entities and hyperedges.

Why it fits scientific ideas:
- Scientific claims often involve condition + method + population + measurement + effect + caveat.
- Hyperedges preserve claim context better than decomposed triples.
- Especially useful for papers, experiments, and hypotheses.

Limitation:
- More complex storage/retrieval.
- Less mature than ordinary GraphRAG.

Key source: [HyperGraphRAG: Retrieval-Augmented Generation with Hypergraph-Structured Knowledge Representation](https://arxiv.org/html/2503.21322v1).

### 9. LLM-empowered KG construction

Recent KG-construction surveys describe a shift from rule/statistical extraction toward LLM-driven ontology engineering, extraction, and fusion, including schema-based and schema-free approaches.

Why it fits:
- Practical way to ingest scientific text and user notes into a graph.
- Schema-free extraction supports open-ended discovery; schema-based validation supports quality.
- Useful for bootstrapping, entity linking, relation extraction, contradiction detection, and fusion.

Limitation:
- Extraction errors and hallucinated relations require validation.
- Need provenance on every extracted node/edge.

Key source: [LLM-empowered knowledge graph construction: A survey](https://arxiv.org/html/2510.20345v1).

### 10. Scientific hypothesis generation with KG grounding

KG-CoI uses knowledge graphs to guide context retrieval, organize generated reasoning as a chain of ideas, and check generated claims against KG evidence.

Why it fits:
- Directly relevant to “idea” representation rather than only fact QA.
- Suggests representing hypotheses as structured chains/claims with KG-supported verification.
- Useful evaluation pattern: every generated idea should cite supporting graph paths and flag unsupported steps.

Limitation:
- Focused on hypothesis generation, not general memory infrastructure.

Key source: [Improving Scientific Hypothesis Generation with Knowledge Grounded Large Language Models](https://arxiv.org/html/2411.02382v1).

## Recommendation

Adopt a **Dynamic Multimodal Scientific Memory Graph**.

This is an implementation-oriented synthesis of the above frameworks:

```text
LivingIdeaMemory := {
  graph_store: typed KG / hypergraph of entities, claims, methods, artifacts, evidence,
  vector_store: text, page-image, figure, table, slide, user-note, and concept embeddings,
  document_store: raw artifacts plus parsed spans/pages/regions,
  temporal_layer: timestamps, versions, supersedes/contradicts/supports edges,
  provenance_layer: source, page, figure, paragraph, user, extraction method,
  update_loop: ingest -> extract -> link -> embed -> validate -> version -> index,
  retrieval_loop: query -> hybrid semantic + graph + temporal retrieval -> answer w/ evidence,
  validation_loop: contradiction checks, confidence scoring, causal/experimental checks where possible,
  concept_layer: optional SAEs/CAVs/CBMs/VLM concept labels for latent/model-internal concepts
}
```

## Proposed stack by requirement

| Requirement | Best-fitting component |
|---|---|
| Queryable representation | GraphRAG / KG + vector hybrid retrieval |
| Scientific literature | KG extraction + claim/evidence schema + KG-CoI-style verification |
| PowerPoints, PDFs, figures, tables | RAG-Anything + ColPali-style visual document retrieval |
| User input | Append as first-class provenance-bearing notes/claims |
| Continual/living updates | LightRAG incremental updates + dynamic/temporal KG versioning |
| Online representation learning | Continual KG embeddings; periodic embedding refresh with drift checks |
| Complex scientific claims | HyperGraphRAG / n-ary claim hyperedges |
| Human-readable idea evolution | Temporal graph with `supports`, `contradicts`, `refines`, `supersedes`, `depends_on` |
| Latent/model-internal concepts | Optional SAE/VLM concept layer from prior docs |

## Minimal prototype

Start with a non-parametric living memory before doing model weight updates.

1. **Ingest**
   - PDFs, arXiv papers, slides, text notes, images.
   - Use text extraction where reliable; use ColPali/page-image embeddings for visually rich pages.

2. **Represent**
   - Nodes: `Paper`, `Passage`, `Figure`, `Slide`, `Dataset`, `Method`, `Claim`, `Hypothesis`, `Concept`, `UserNote`.
   - Edges: `supports`, `contradicts`, `extends`, `uses_method`, `evaluated_on`, `has_evidence`, `same_as`, `supersedes`, `part_of`.
   - Hyperedges for scientific claims with many arguments.

3. **Index**
   - Dense embeddings for text spans, pages, figures, slides, concepts.
   - Graph index for entities/relations/claims.
   - Optional KG embeddings for link prediction and concept discovery.

4. **Update**
   - Each new artifact creates a new graph/version transaction.
   - Entity linking merges duplicates conservatively.
   - Contradictions create explicit edges, not silent overwrites.
   - Confidence is recomputed from evidence count, source quality, recency, and validation tests.

5. **Query**
   - Hybrid retrieval: vector seeds -> graph expansion -> temporal/provenance filters -> reranking.
   - Return answers with cited source nodes and graph paths.

6. **Evaluate**
   - Retrieval recall on known questions.
   - Citation faithfulness.
   - Update latency.
   - Duplicate/merge accuracy.
   - Contradiction detection.
   - Drift/forgetting for KG embeddings.

## Decision

A better framework exists in the literature if reframed as **memory/knowledge representation** rather than **concept vectors**:

> Use a dynamic multimodal GraphRAG / memory-graph architecture, borrowing LightRAG for graph+vector incremental retrieval, RAG-Anything/ColPali for multimodal documents, HippoRAG for long-term memory semantics, temporal/dynamic KG methods for evolution, HyperGraphRAG for scientific n-ary claims, and KG-CoI-style validation for scientific idea generation.

The prior `Concept Graph Latent Workspace` should be retained, but as a **concept/latent layer inside this larger living memory graph**, not as the whole system.

## Sources searched/used

- GraphRAG survey: https://arxiv.org/html/2501.00309v2
- LightRAG: https://arxiv.org/abs/2410.05779
- HippoRAG: https://arxiv.org/abs/2405.14831
- RAG-Anything: https://arxiv.org/abs/2510.12323
- ColPali: https://arxiv.org/abs/2407.01449
- Multimodal RAG with modality-aware KGs: https://arxiv.org/abs/2510.14592
- MMGraphRAG: https://arxiv.org/html/2507.20804v2
- HyperGraphRAG: https://arxiv.org/html/2503.21322v1
- Evolution of Knowledge Graphs survey: https://arxiv.org/html/2310.04835v3
- Continual Learning of Knowledge Graph Embeddings: https://arxiv.org/abs/2101.05850
- Continual Graph Learning survey: https://arxiv.org/html/2301.12230v2
- Bayesian-Guided Continual Knowledge Graph Embedding: https://arxiv.org/html/2508.02426v3
- LLM-empowered KG construction survey: https://arxiv.org/html/2510.20345v1
- KG-CoI scientific hypothesis generation: https://arxiv.org/html/2411.02382v1
