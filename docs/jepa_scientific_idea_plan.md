# JEPA Scientific-Idea Plan

Status: P0 complete; P1 implemented, but acceptance failed; P2 blocked.

## Correction

The product object is the **scientific idea**, not an image and not a paper.

- Idea: a theme such as “Joint-Embedding Predictive Architectures.”
- Observations: papers, implementation notes, claims, results, limitations, contradictions, and open questions about that theme.
- Learned output: one idea-level latent plus its provenance-bearing observation bundle.
- Prediction task: use some sources about an idea to predict latent representations of semantic units withheld from other sources.

The current generated-shape demo proves mechanics only. It must not be presented as a Noema idea embedding.

## Goal

Produce a learned representation for the JEPA research theme from real source-grounded observations, while preserving the papers and claims that explain the representation.

```text
JEPA papers + code + critical results
→ provenance-bearing observation cards
→ source-level context/target masks
→ context encoder
→ idea latent
→ predictor
→ EMA target-encoder representations
→ predictive loss + anti-collapse check
→ JEPA ScientificIdea artifact
```

Success means the learned idea latent predicts held-out source content and distinguishes JEPA from other scientific themes better than an untrained or pooled-hashing baseline. Merely lowering training loss is insufficient.

## Non-negotiable data rule

One theme cannot train a credible idea encoder. A model trained only on JEPA documents can memorize vocabulary or collapse to one constant.

First training corpus:

- At least 8 scientific ideas.
- At least 4 independent sources per idea.
- At least 12 source-grounded observation cards per idea.
- JEPA is the primary output; other ideas are controls needed to learn and evaluate an idea space.

Initial control themes can come from existing Noema research: GraphRAG, concept bottlenecks, sparse autoencoders, causal representation learning, hypergraph retrieval, continual knowledge-graph embeddings, and representation engineering.

## Scientific-idea contract

Each idea has a committed manifest:

```json
{
  "id": "jepa",
  "title": "Joint-Embedding Predictive Architectures",
  "sources": [
    {
      "id": "ijepa-paper",
      "kind": "paper",
      "url": "https://arxiv.org/abs/2301.08243",
      "revision": "v3"
    }
  ]
}
```

Each observation is a short paraphrased claim card, not an untraceable chunk:

```json
{
  "idea_id": "jepa",
  "source_id": "ijepa-paper",
  "type": "Mechanism",
  "text": "The predictor estimates representations of masked target blocks from visible context blocks.",
  "provenance": {"section": "Method", "locator": "arXiv:2301.08243v3"}
}
```

Allowed types for the first corpus:

- `Definition`
- `Mechanism`
- `Evidence`
- `Limitation`
- `Extension`
- `OpenQuestion`

The title, `idea_id`, and source identity are sampler/provenance metadata. They are never model inputs. This prevents the model from solving the task through labels.

## JEPA source pack

Minimum source roles for the JEPA idea:

1. Foundation: [A Path Towards Autonomous Machine Intelligence](https://openreview.net/pdf?id=BZ5a1r-kVsf).
2. Image instantiation: [I-JEPA](https://arxiv.org/abs/2301.08243).
3. Implementation evidence: [official I-JEPA repository](https://github.com/facebookresearch/ijepa).
4. Temporal extension: [V-JEPA](https://ai.meta.com/research/publications/revisiting-feature-prediction-for-learning-visual-representations-from-video/).
5. Planning extension: [V-JEPA 2](https://ai.meta.com/research/vjepa/).
6. Critical result: [Joint Embedding Predictive Architectures Focus on Slow Features](https://arxiv.org/abs/2211.10831).

The corpus must include supportive and limiting evidence. Contradictions remain separate observation cards; they are not averaged into a consensus statement.

## Training example

Sampling occurs across source boundaries:

```text
context:
  foundation paper + I-JEPA paper + official implementation

withheld target:
  V-JEPA mechanism cards or a limitation paper's result cards
```

Rules:

- Hold out an entire source, not random neighboring words or paragraphs.
- Context encoder sees only context cards.
- EMA target encoder sees only withheld target cards under `no_grad`.
- Predictor receives the context-derived idea latent and target card type; it never receives target text or source ID.
- Split train/validation by source so near-duplicate statements cannot leak across the boundary.

This makes the predictive question meaningful: “Given what is known about this scientific idea, what latent content should a withheld mechanism/evidence/limitation contain?”

## Minimum model

Start with the smallest model that can disprove the approach:

1. Frozen observation features: existing deterministic `embed_text(..., dim=1024)`.
2. Context encoder: per-card MLP followed by mean pooling into a 128-D `z_idea`.
3. Target encoder: EMA copy of the per-card encoder.
4. Predictor: `z_idea` plus a learned observation-type embedding to a target latent.
5. Loss: Smooth-L1 latent prediction plus a small variance-floor term.
6. Optimizer: AdamW, fixed seed, bounded CPU steps.

Why hashing first: it reuses the dependency-free text path and tests whether idea-level predictive training adds value. It is not the final semantic encoder. If the JEPA layer cannot beat pooled 1024-D hashing, stop; adding a large pretrained model would only hide a bad objective.

The final idea embedding is the context encoder's pooled output over all source-grounded cards for that idea. It is not any one paper embedding and not the mean target prediction.

## Required baselines

Every report compares:

1. Mean of frozen hashing vectors.
2. Random/untrained idea encoder.
3. Context-free predictor given only the target observation type.
4. Trained idea-level JEPA.

No graph integration unless the trained model beats both baselines on held-out data.

## Outputs

One command:

```bash
uv run --extra jepa noema jepa-idea \
  --corpus data/ideas \
  --idea jepa \
  --output artifacts/jepa_idea
```

Artifacts:

- `model.pt`: encoder, predictor, EMA target encoder, seed, and corpus digest.
- `ideas.json`: idea latents keyed by idea ID with model/corpus provenance.
- `jepa.html`: standalone diagnostic.

Diagnostic must show:

- JEPA source/claim map and one real context/held-out-target example.
- Train and source-held-out validation loss against both baselines.
- Same-idea view similarity versus cross-idea similarity.
- PCA of idea latents, with JEPA highlighted.
- Leave-one-source-out drift for the JEPA latent.
- Target variance/effective rank and EMA/no-gradient checks.
- Nearest source cards, limitations, and contradictions supporting the displayed idea.

No reconstructed prose. JEPA predicts latent representations, not paper text.

## Acceptance gates

All must pass:

- Finite training and validation losses.
- Held-out-source prediction beats the untrained context encoder and context-free type-only predictor.
- Same-idea disjoint-source views are more similar than cross-idea views.
- Held-out-source idea retrieval beats mean hashing on the same corpus.
- Leave-one-source-out JEPA embedding stability beats or matches mean hashing.
- Target latent variance is nonzero and effective rank is reported.
- Target encoder receives no gradients; EMA parameters change.
- Every observation used in a result links to source provenance.
- Fixed seed reproduces metrics and artifact hashes within deterministic CPU tolerance.
- Existing graph/query/render tests remain green.

Stop rule: if trained JEPA does not beat mean hashing on prediction plus at least one of retrieval or source-ablation stability, do not integrate it. Improve corpus/objective first.

## Execution phases

### P0 — Correct semantics and data

Completed 2026-07-13: `jepa-image-demo` is architecture-only; the committed corpus contains 8 ideas, 34 primary sources, and 102 provenance-bearing cards. Strict manifest/card validation, deterministic whole-source masks, and leakage/metadata-exclusion regression checks pass.

1. Rename the existing command to `jepa-image-demo`; label it architecture-only.
2. Add idea manifests and provenance-bearing observation-card validation.
3. Curate the 8-idea minimum corpus, starting with the JEPA source pack.
4. Add deterministic source-level context/target splitting and leakage checks.

Exit: corpus validator passes; no title/source/idea IDs enter feature tensors.

### P1 — Learn the scientific idea

Implemented 2026-07-13 with the frozen 1024-D hashing features and fixed seed 7. Prediction improved over mean hashing (cosine error 0.4976 versus 0.8535), untrained and type-only validation losses (0.00389 versus 0.00738 and 0.00639), and source-ablation stability (0.9978 versus 0.9275). Same-idea similarity exceeded cross-idea similarity (0.8332 versus -0.0155); variance, effective rank, EMA, no-gradient, provenance, determinism, and artifact checks passed.

The trained held-out-source retrieval MRR was 0.6188 versus 0.7188 for mean hashing (top-1 0.375 versus 0.500). This required acceptance gate therefore failed. Per the plan, no model complexity or P2 graph integration was added; improve the corpus/objective before proceeding.

5. Implement one `idea_jepa.py` module using frozen hashing features.
6. Train across idea bundles; derive `z_idea` from context cards.
7. Save checkpoint, idea vectors, metrics, and standalone HTML.
8. Add one regression test covering loss, baselines, EMA, collapse, provenance, and artifact creation.

Exit: every acceptance gate above passes for the JEPA idea.

### P2 — Query without corrupting the graph

9. Fix `MemoryGraph(dim=...)` node-embedding creation and make cosine reject mismatched dimensions instead of truncating.
10. Add a sidecar idea index that embeds queries through the trained context encoder.
11. Link the `ScientificIdea` graph node to its learned-artifact ID and source nodes.

Do not place a learned idea latent into the current `Node.embedding`: graph queries are hashing vectors, so their cosine similarity would mix incompatible spaces.

Exit: `idea-query` retrieves the JEPA theme from held-out descriptions while existing graph retrieval remains unchanged.

### P3 — Only if hashing is the bottleneck

- Replace frozen hashing features with one pinned pretrained scientific-text encoder.
- Add multiple learned embedding slots to the graph only if the sidecar proves operationally awkward.
- Add continual updates only after source-addition stability is measured.

## Expected file scope for P0/P1

```text
data/ideas/*/manifest.json
data/ideas/*/observations.jsonl
noema/idea_jepa.py
noema/cli.py
tests/test_idea_jepa.py
README.md
```

No new graph abstraction, frontend, distributed trainer, dataset framework, generated prose decoder, or multimodal pipeline.
