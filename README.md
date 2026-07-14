# noema

Prototype Dynamic Multimodal Scientific Memory Graph from the docs.

```bash
python -m noema demo --visualize html --output noema_demo.html
python -m noema demo --visualize html3d --output noema_graph_ui.html
python -m noema demo --query "How should contradictions update an idea?" --operator hybrid
python -m noema ingest notes.txt --db memory.json
python -m noema query memory.json "What evidence supports the idea graph?" --visualize dot --output memory.dot
```

## Architecture-only image JEPA demo

With [uv](https://docs.astral.sh/uv/) installed, run from a clean clone:

```bash
uv run --extra jepa noema jepa-image-demo --output jepa_image_demo.html
```

This architecture-only demo uses generated 32×32 shape images. It is not a scientific-idea embedding or a full I-JEPA reproduction; it predicts masked latent representations, not pixels.

## Scientific-idea JEPA experiment

The committed corpus contains source-grounded cards for eight scientific ideas. Train the frozen-hashing experiment and write its checkpoint, idea vectors, and standalone JEPA diagnostic with:

```bash
uv run --extra jepa noema jepa-idea --corpus data/ideas --idea jepa --output artifacts/jepa_idea
```

`ideas.json` now versions each vector with its complete typed claim/evidence bundle, sources, model, corpus, and fidelity protocol; `evaluation.json` records masks, metrics, audit results, and unstable neighbors. The current development diagnostic fails the frozen fidelity gate, so P2 remains blocked. Learned vectors are not written to `MemoryGraph.Node.embedding`, whose query vectors remain in the hashing space.

Current prototype is local + dependency-free for Python core: typed nodes/edges/hyperedges, deterministic toy embeddings, hybrid vector+graph retrieval, temporal/provenance metadata, contradiction-aware message passing, and HTML/DOT/JSON visualization. The optional `ui/` Vite app ports the codebase-memory-mcp graph UI pattern for a React Three.js 3D view powered by `noema.layout3d`.

See `docs/graph_features_usage.md` for preview commands, saved-graph workflows, and React UI usage.

Sample visual outputs live in `docs/graph_feature_samples/`.
