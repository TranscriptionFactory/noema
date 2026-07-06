# Noema graph feature usage

This guide covers the new graph preview paths. Saved sample outputs live in `docs/graph_feature_samples/`.

- CLI visualizations: `json`, `dot`, `html`, and `html3d`
- Saved graph workflows: `ingest`, `query`, and `visualize`
- Optional React Three.js UI in `ui/`

## 1. Quick static preview

Generate the seeded demo graph and open the 3D-layout HTML shell:

```bash
python -m noema demo --visualize html3d --output noema_graph_ui.html --open
```

The generated file embeds `window.NOEMA_GRAPH_DATA` with nodes, edges, hyperedges, 3D coordinates, colors, degrees, activations, confidence, salience, tension, and query highlights.

Use `html` for the lightweight 2D report:

```bash
python -m noema demo --visualize html --output noema_demo.html --open
```

Use `dot` when you want Graphviz-compatible output:

```bash
python -m noema demo --visualize dot --output noema_demo.dot
```

## 2. Save, ingest, and query a graph

Create a reusable graph database from the demo:

```bash
python -m noema demo --save-db memory.json
```

Add text notes to an existing or new graph:

```bash
python -m noema ingest notes.txt --db memory.json --from-demo
```

Ask a question and render highlighted evidence into the 3D-layout HTML shell:

```bash
python -m noema query memory.json "What evidence supports the idea graph?" \
  --operator hybrid \
  --steps 1 \
  --limit 5 \
  --visualize html3d \
  --output query_graph.html \
  --open
```

Re-render a saved graph without running a query:

```bash
python -m noema visualize memory.json --visualize html3d --output memory_graph.html --open
```

## 3. Message-passing operators

`demo` and `query` accept:

```text
hybrid, local, global, hyper, sheaf, ssm
```

Example:

```bash
python -m noema demo \
  --query "How should contradictions update an idea?" \
  --operator sheaf \
  --steps 2 \
  --visualize html3d \
  --output sheaf_graph.html \
  --open
```

## 4. Preview the full React Three.js UI

The Vite app reads graph data from `window.NOEMA_GRAPH_DATA` when embedded, or from a local `/noema-data.json` file during development. Generate a local data file first:

```bash
mkdir -p ui/public
python - <<'PY'
import json
from pathlib import Path
from noema.demo import build_demo_graph
from noema.layout3d import graph_to_layout_data

payload = graph_to_layout_data(build_demo_graph())
Path("ui/public/noema-data.json").write_text(
    json.dumps(payload, ensure_ascii=False),
    encoding="utf-8",
)
PY
```

Then run the UI:

```bash
cd ui
npm install
npm run dev
```

Open the Vite URL from the terminal, usually `http://localhost:5173/`.

Build and preview the production bundle:

```bash
cd ui
npm run build
npm run preview
```

Do not commit generated local data files such as `ui/public/noema-data.json`.

## 5. UI controls

In the React UI:

- Drag to orbit; scroll to zoom; right-drag to pan.
- Use label filters to hide node classes.
- Use edge-type filters to hide relationship classes.
- Toggle labels for a cleaner dense graph view.
- Hover a node for a tooltip.
- Click a node to inspect confidence, activation, tension, provenance, and neighbors.
- Click neighbor entries in the detail panel to navigate through evidence paths.

## 6. Troubleshooting

- Empty React scene: regenerate `ui/public/noema-data.json`, then reload Vite.
- `npm run dev` missing dependencies: run `npm install` inside `ui/`.
- Browser blocks local file behavior: use `--open` for generated HTML or serve files through Vite.
- Large graphs feel cluttered: disable labels and filter to a few node or edge types.
