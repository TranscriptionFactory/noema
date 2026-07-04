# Presentation Brief: Living Idea Representations

Date: 2026-07-04

Purpose: give a colleague a single, presentation-ready synthesis of the project direction, literature search, architecture recommendation, mathematical operator layer, prototype path, and demo artifacts.

## One-line thesis

A queryable, evolving representation of an idea should be modeled as a **Dynamic Multimodal Scientific Memory Graph**: a temporal knowledge graph / hypergraph plus multimodal embeddings, provenance, update history, and learned message-passing operators over evidence.

## Executive summary

The original question was whether concept-modeling frameworks such as CAVs, CBMs, sparse autoencoders, VLM concept spaces, or causal representation learning are enough to build a living representation of an idea from scientific literature, slides, text, user input, and continual updates.

Conclusion:

> The best architecture is not a single concept-vector method. It is a dynamic multimodal memory graph with vector retrieval, graph/hypergraph structure, temporal versioning, provenance, and optional learned operators over embeddings.

The earlier **Concept Graph Latent Workspace** remains useful, but it should be one layer inside a broader memory architecture, not the whole system.

## Presentation narrative

### 1. Problem

We want a representation of an idea that can:

- ingest scientific papers, PDFs, slides, figures, tables, equations, and user notes;
- answer questions against current evidence;
- preserve provenance and citations;
- update as new evidence arrives;
- represent support, contradiction, refinement, supersession, and uncertainty;
- expose both human-readable and model-native concept structure;
- evolve without unsafe or expensive continual weight updates after every new input.

A flat vector store or ordinary RAG pipeline does not fully satisfy this. It retrieves similar chunks but does not naturally encode evolving relationships, contradiction, provenance, temporal state, or n-ary scientific claims.

### 2. Recommendation

Use a **Dynamic Multimodal Scientific Memory Graph**.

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
  operator_layer: graph/hypergraph/sheaf/transformer/SSM message-passing over embeddings,
  concept_layer: optional SAEs/CAVs/CBMs/VLM concept labels for latent/model-internal concepts
}
```

### 3. Why this is better than concept-only frameworks

| Framework | Useful layer | Why insufficient alone |
|---|---|---|
| CAVs / probes | Known contrastive concepts | Weak open-ended queryability and provenance |
| CBMs | Human-inspectable concept variables | Needs known concept vocabulary; brittle for evolving ideas |
| SAEs / sparse features | Machine-native concept discovery | Not a document/user-memory system; online updates hard |
| VLM/open-vocabulary spaces | Multimodal labels and retrieval | Embedding space is not an ontology; weak explicit relations |
| Diffusion latent editing | Visual counterfactuals | Not a scientific idea memory substrate |
| Causal representation learning | Validating faithful concepts | Validation language, not storage/retrieval architecture |

Use these as components. Do not make them the whole system.

## Literature-backed architecture choices

### Best overall: Dynamic multimodal memory graph

A synthesis of:

- **GraphRAG / KG-RAG** for graph-grounded retrieval and multi-hop synthesis.
- **LightRAG** for graph + vector dual-level retrieval and incremental updates.
- **HippoRAG** for long-term memory semantics and integration of new experiences.
- **RAG-Anything / multimodal GraphRAG** for PDFs, slides, figures, tables, formulas, and multimodal artifacts.
- **ColPali-style visual document retrieval** for visually rich PDFs and slide decks.
- **Dynamic/temporal knowledge graphs** for timestamps, supersession, belief revision, and evolution.
- **HyperGraphRAG / hypergraphs** for n-ary scientific claims.
- **KG-CoI-style scientific hypothesis grounding** for evidence-backed idea generation.

### Runner-up: LightRAG-style graph + vector RAG

LightRAG is the most practical named starting framework because it combines graph structure and vector representations with incremental updates.

Why it is runner-up rather than winner:

- strong retrieval backbone;
- good incremental update story;
- mostly text-centric unless extended;
- needs added multimodal ingestion, temporal provenance, hyperedges, contradiction handling, and scientific validation.

## Mathematical layer beyond RAG

Retrieval finds relevant evidence. A living idea also needs operators that **update the idea state**.

Baseline message passing:

```text
h_i' = phi(h_i, AGGREGATE_{j in N(i)} psi(h_i, h_j, e_ij))
```

Recommended living idea update:

```text
idea_state_i(t+1) = Update[
  idea_state_i(t),
  local_relation_messages(i),
  global_attention_context(i),
  hyperedge_claim_messages(i),
  temporal_state(i),
  provenance_and_confidence_features(i)
]
```

### Operator families to explain to colleague

| Operator family | Role | Presentation intuition |
|---|---|---|
| Local relational message passing | Update nodes from typed neighbors | Evidence propagates along paper -> claim -> method -> concept paths |
| Graph Transformer / global attention | Let distant nodes interact | Avoids needing many hops to connect related evidence |
| Sparse global shortcuts | Expander edges, virtual nodes, centroids | Approximates global communication without full quadratic attention |
| State-space message passing | SSM/Mamba-style propagation | Efficient long-range and temporal memory updates |
| Hypergraph message passing | Vertex -> hyperedge -> vertex | Scientific claims often bind method + dataset + result + caveat |
| Sheaf diffusion | Relation-specific alignment maps | Keeps disagreement/contradiction structured instead of averaging it away |
| LLM-mediated messages | LLM/text encoder as semantic message function | Useful for text-rich scientific nodes where semantics dominate topology |

### Bleeding-edge direction

As of 2026, graph learning is moving from ordinary graph convolution toward:

```text
dynamic heterogeneous hypergraph
+ multimodal embeddings
+ relation-aware local message passing
+ sparse global graph attention
+ temporal/state-space update layer
+ hyperedge claim operators
+ sheaf diffusion for disagreement/frame alignment
+ optional LLM semantic message functions
```

For this project, the most relevant mathematical stack is:

```text
Relational Graph Transformer
+ hyperedge claim representation
+ temporal memory state
+ optional sheaf-style contradiction-aware diffusion
```

## Proposed data model

### Node types

- `Paper`
- `Passage`
- `Figure`
- `Table`
- `Equation`
- `Slide`
- `Dataset`
- `Method`
- `Claim`
- `Hypothesis`
- `Concept`
- `UserNote`
- `Evaluation`

### Edge types

- `supports`
- `contradicts`
- `extends`
- `refines`
- `supersedes`
- `uses_method`
- `evaluated_on`
- `has_evidence`
- `same_as`
- `part_of`
- `depends_on`
- `generates_hypothesis`

### Hyperedge claim example

```text
ClaimHyperedge := {
  claim: "method X improves outcome Y",
  method: X,
  dataset_or_population: Z,
  measurement: Y,
  result: effect_size_or_direction,
  caveat: condition_or_limitation,
  evidence: paper/page/figure/table,
  confidence: score,
  timestamp: version
}
```

## Minimal prototype path

### Phase 1: non-parametric living memory

Do this before model weight updates.

1. Ingest PDFs, arXiv papers, slides, text notes, images.
2. Extract text where reliable; use visual page embeddings for visually rich documents.
3. Create typed nodes and edges.
4. Attach dense embeddings to text spans, pages, figures, slides, and concepts.
5. Preserve raw artifacts and source pointers.
6. Query through hybrid vector seed -> graph expansion -> temporal/provenance filter -> reranking.
7. Return answers with evidence paths and uncertainty.

### Phase 2: richer update semantics

1. Add temporal version transactions.
2. Make contradictions explicit edges.
3. Add confidence recomputation from source quality, recency, evidence count, and validation status.
4. Add hyperedges for scientific claims.
5. Track concept drift over time.

### Phase 3: learned operator layer

1. Train or prototype relational message passing over the graph.
2. Add sparse global attention for long-range synthesis.
3. Add hypergraph message passing for n-ary claims.
4. Add sheaf-style maps if contradiction/heterophily is central.
5. Evaluate drift, over-squashing, citation faithfulness, and update stability.

## Evaluation checklist

| Axis | Question | Candidate check |
|---|---|---|
| Retrieval recall | Does it find the right evidence? | gold QA set, recall@k |
| Citation faithfulness | Are claims supported by sources? | citation audit, source-span verification |
| Graph quality | Are entities/relations correct? | entity-linking precision, edge extraction review |
| Update behavior | Does new evidence change answers appropriately? | before/after answer diffs |
| Contradiction handling | Does it preserve conflicting evidence? | explicit `contradicts` edges, uncertainty reporting |
| Temporal reasoning | Can it answer “what did we believe when?” | versioned query tests |
| Multimodal coverage | Does it use figures/slides/tables? | modality-specific retrieval tests |
| Operator value | Do message-passing layers improve synthesis? | ablation: vector-only vs graph vs graph+operators |
| Drift/forgetting | Do updates damage older knowledge? | regression suite over previous questions |

## Demo artifacts in this repo

Use these live with the colleague:

1. `docs/presentation_brief_living_idea_memory_graph.html`
   Presentation-quality interactive brief / slide hub built from this document.
2. `docs/living_idea_memory_graph_artifact.html`
   Best-fit architecture demo: dynamic multimodal scientific memory graph.

3. `docs/runner_up_lightrag_artifact.html`
   Runner-up demo: LightRAG-style graph + vector retrieval.

4. `docs/bleeding_edge_graph_message_passing_artifact.html`
   Mathematical operator layer demo: local/global message passing, hypergraphs, sheaves, SSMs.

5. `docs/concept_modeling_latent_space_interactive_guide.html`
   Earlier concept/latent-space framework comparison.

## Suggested talk outline

### Slide 1: Motivation

“We want an idea representation that can grow with new papers, slides, user notes, and evidence.”

### Slide 2: Why RAG alone is not enough

RAG retrieves chunks. It does not inherently model support, contradiction, supersession, n-ary claims, or temporal belief state.

### Slide 3: Why concept vectors alone are not enough

Concept vectors/SAEs/VLM spaces are useful but do not provide a complete living memory substrate.

### Slide 4: Recommended architecture

Show `LivingIdeaMemory` schema.

### Slide 5: Components

Document store, vector store, graph/hypergraph store, temporal layer, provenance layer, validation layer, operator layer, concept layer.

### Slide 6: Runner-up

LightRAG is an excellent implementation backbone but needs multimodal, temporal, hypergraph, and validation extensions.

### Slide 7: Mathematical operator layer

Introduce message passing and graph transformer/hypergraph/sheaf/SSM operators.

### Slide 8: Prototype plan

Start non-parametric. Add versioned updates. Then add learned operators.

### Slide 9: Evaluation

Citation faithfulness, update behavior, contradiction handling, temporal reasoning, multimodal recall, operator ablations.

### Slide 10: Live demo

Open the three HTML artifacts.

## Key talking points

- The idea should be represented as a **living evidence graph**, not a single embedding.
- Embeddings remain essential, but they are attached to typed nodes, edges, pages, figures, claims, and concepts.
- Scientific claims should often be **hyperedges**, not simple triples.
- Contradictions should create explicit structure, not overwrite memory.
- Continual learning should first mean **continual memory updates**, not continual model weight updates.
- The bleeding edge is **hybrid local-global message passing**, not vanilla graph convolution.
- Sheaf methods are conceptually attractive when connected nodes disagree or need frame translation.
- LLMs can help extract, label, summarize, and enrich graph messages, but provenance and validation remain mandatory.

## Open questions for discussion

1. What is the first domain or corpus to prototype on?
2. Should the first demo prioritize scientific papers, slide decks, or mixed media?
3. What is the minimal schema for `Claim`, `Evidence`, and `Concept`?
4. How strict should entity merging be?
5. Should contradictions be user-reviewed before becoming graph edges?
6. Which evaluation set can test whether the living memory improves over vector-only RAG?
7. When, if ever, should updates train model weights rather than only update memory/indexes?

## Recommended first build

Build the smallest useful system:

```text
Input: 20-50 papers + 3-5 slide decks + user notes
Output: queryable idea memory with citations and evolving claims
Core stack: document parser + embeddings + graph DB + vector DB + LLM extraction + versioned updates
Initial math: non-parametric graph traversal + reranking
Next math: relational message-passing prototype over typed graph snapshots
```

Success criterion:

> Given a question about the idea, the system returns a synthesized answer with source-backed evidence paths, identifies conflicting evidence, and updates its answer when new evidence is added.

## Source documents in this repo

- `docs/presentation_brief_living_idea_memory_graph.html`
- `docs/concept_modeling_latent_space_literature_review.md`
- `docs/living_idea_representation_frameworks.md`
- `docs/concept_modeling_latent_space_interactive_guide.html`
- `docs/living_idea_memory_graph_artifact.html`
- `docs/runner_up_lightrag_artifact.html`
- `docs/bleeding_edge_graph_message_passing_artifact.html`

## External source map

### Living memory / GraphRAG / multimodal RAG

- GraphRAG survey: https://arxiv.org/html/2501.00309v2
- LightRAG: https://arxiv.org/abs/2410.05779
- HippoRAG: https://arxiv.org/abs/2405.14831
- RAG-Anything: https://arxiv.org/abs/2510.12323
- ColPali: https://arxiv.org/abs/2407.01449
- MMGraphRAG: https://arxiv.org/html/2507.20804v2
- HyperGraphRAG: https://arxiv.org/html/2503.21322v1
- Evolution of Knowledge Graphs survey: https://arxiv.org/html/2310.04835v3
- Continual Learning of Knowledge Graph Embeddings: https://arxiv.org/abs/2101.05850
- KG-CoI scientific hypothesis generation: https://arxiv.org/html/2411.02382v1

### Graph/message-passing operator layer

- GraphGPS: https://arxiv.org/abs/2205.12454
- Exphormer sparse graph transformers: https://arxiv.org/abs/2303.06147
- Relational Graph Transformer: https://arxiv.org/abs/2505.10960
- Message-Passing State-Space Models: https://arxiv.org/abs/2505.18728
- Over-Squashing in GNNs survey: https://arxiv.org/html/2308.15568v6
- Expressive Power of GNNs survey: https://arxiv.org/html/2308.08235v2
- Cooperative Sheaf Neural Networks: https://arxiv.org/html/2507.00647v1
- Demystifying Higher-Order Graph Neural Networks: https://arxiv.org/html/2406.12841v4
- Recent Advances in Hypergraph Neural Networks: https://arxiv.org/html/2503.07959v1
- Graph Foundation Models survey: https://arxiv.org/abs/2505.15116
- LLM as Graph Kernel: https://arxiv.org/html/2603.14937v3

### Concept/latent-space layer

- TCAV: https://proceedings.mlr.press/v80/kim18d.html
- Sparse Autoencoders Find Highly Interpretable Features: https://arxiv.org/abs/2309.08600
- LEACE: https://arxiv.org/abs/2306.03819
- SpLiCE: https://arxiv.org/abs/2402.10376
- Causal Abstraction: https://arxiv.org/abs/2301.04709
