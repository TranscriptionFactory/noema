# Graph feature sample outputs

Dedicated visual sample set for the new graph features.

## Static previews

- `demo_graph.html` — lightweight HTML report for the seeded demo graph.
- `demo_graph_3d.html` — `html3d` output with embedded 3D layout payload.
- `query_sheaf_graph_3d.html` — `html3d` output after a sheaf-operator contradiction query.

## Visual artifacts

- `demo_graph.svg` / `demo_graph.png` — Graphviz rendering of the demo graph.
- `query_sheaf_graph.svg` / `query_sheaf_graph.png` — Graphviz rendering of the highlighted query graph.
- `demo_graph_3d_projection.svg` / `demo_graph_3d_projection.png` — static projection of the 3D layout payload.
- `query_sheaf_graph_3d_projection.svg` / `query_sheaf_graph_3d_projection.png` — static projection of query-highlighted evidence paths.

## Data outputs

- `demo_graph.json` — CLI JSON visualization payload.
- `demo_graph.dot` — Graphviz DOT source.
- `query_sheaf_graph.dot` — Graphviz DOT source for the sheaf query.
- `react_ui_demo_data.json` — data file usable as `ui/public/noema-data.json` for the Vite UI.

## Regenerate core samples

From the repo root:

```bash
python -m noema demo --visualize html --output docs/graph_feature_samples/demo_graph.html
python -m noema demo --visualize html3d --output docs/graph_feature_samples/demo_graph_3d.html
python -m noema demo --visualize dot --output docs/graph_feature_samples/demo_graph.dot
python -m noema demo --visualize json --output docs/graph_feature_samples/demo_graph.json
python -m noema demo \
  --query "How should contradictions update an idea?" \
  --operator sheaf \
  --steps 2 \
  --limit 5 \
  --visualize html3d \
  --output docs/graph_feature_samples/query_sheaf_graph_3d.html
```
