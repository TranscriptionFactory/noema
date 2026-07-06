# noema

Prototype Dynamic Multimodal Scientific Memory Graph from the docs.

```bash
python -m noema demo --visualize html --output noema_demo.html
python -m noema demo --visualize html3d --output noema_graph_ui.html
python -m noema demo --query "How should contradictions update an idea?" --operator hybrid
python -m noema ingest notes.txt --db memory.json
python -m noema query memory.json "What evidence supports the idea graph?" --visualize dot --output memory.dot
```

Current prototype is local + dependency-free for Python core: typed nodes/edges/hyperedges, deterministic toy embeddings, hybrid vector+graph retrieval, temporal/provenance metadata, contradiction-aware message passing, and HTML/DOT/JSON visualization. The optional `ui/` Vite app ports the codebase-memory-mcp graph UI pattern for a React Three.js 3D view powered by `noema.layout3d`.

See `docs/graph_features_usage.md` for preview commands, saved-graph workflows, and React UI usage.

Sample visual outputs live in `docs/graph_feature_samples/`.
