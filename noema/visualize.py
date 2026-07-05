"""Visualization renderers for the prototype graph."""

from __future__ import annotations

import dataclasses
import html
import json
import math
from collections import defaultdict

from .model import MemoryGraph, QueryResult

TYPE_COLOR = defaultdict(
    lambda: "#94a3b8",
    {
        "Paper": "#60a5fa",
        "Passage": "#93c5fd",
        "Figure": "#38bdf8",
        "Table": "#22d3ee",
        "Equation": "#67e8f9",
        "Slide": "#a78bfa",
        "Dataset": "#34d399",
        "Method": "#fbbf24",
        "Claim": "#fb7185",
        "Hypothesis": "#f472b6",
        "Concept": "#86efac",
        "UserNote": "#c4b5fd",
        "Evaluation": "#facc15",
    },
)


def render_json(graph: MemoryGraph, *, result: QueryResult | None = None) -> str:
    payload = graph.to_dict()
    if result:
        payload["query_result"] = {
            "query": result.query,
            "answer": result.answer,
            "seed_nodes": result.seed_nodes,
            "evidence_paths": [dataclasses.asdict(path) for path in result.evidence_paths],
            "conflicts": [dataclasses.asdict(edge) for edge in result.conflicts],
            "operator": result.operator,
        }
    return json.dumps(payload, indent=2)


def render_dot(graph: MemoryGraph, *, result: QueryResult | None = None) -> str:
    hot_nodes = set()
    if result:
        hot_nodes.update(node_id for node_id, _ in result.seed_nodes)
        for path in result.evidence_paths:
            hot_nodes.update(path.node_ids)
    lines = ["digraph noema {", "  rankdir=LR;", "  node [shape=box style=rounded fontname=Helvetica];"]
    for node in graph.nodes.values():
        color = TYPE_COLOR[node.type]
        penwidth = "3" if node.id in hot_nodes else "1"
        label = f"{node.label}\n{node.type}\nconf={node.confidence:.2f}"
        lines.append(f'  "{node.id}" [label="{_dot_escape(label)}" color="{color}" penwidth={penwidth}];')
    for edge in graph.edges:
        style = "dashed" if edge.type == "contradicts" else "solid"
        lines.append(f'  "{edge.source}" -> "{edge.target}" [label="{edge.type}" style={style}];')
    for hyperedge in graph.hyperedges:
        hyper_id = f"hyper:{hyperedge.id}"
        lines.append(f'  "{hyper_id}" [label="{_dot_escape(hyperedge.label)}" shape=oval color="#fcd34d"];')
        for role, node_id in hyperedge.members.items():
            lines.append(f'  "{hyper_id}" -> "{node_id}" [label="{role}" color="#fcd34d"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def render_html(graph: MemoryGraph, *, result: QueryResult | None = None) -> str:
    positions = _positions(graph)
    hot_nodes = set()
    hot_edges = set()
    if result:
        hot_nodes.update(node_id for node_id, _ in result.seed_nodes)
        for path in result.evidence_paths:
            hot_nodes.update(path.node_ids)
            hot_edges.update(zip(path.node_ids, path.node_ids[1:], path.edge_types))
    edge_svg = []
    for edge in graph.edges:
        x1, y1 = positions[edge.source]
        x2, y2 = positions[edge.target]
        hot = (edge.source, edge.target, edge.type) in hot_edges or (edge.target, edge.source, edge.type) in hot_edges
        color = "#67e8f9" if hot else ("#fb7185" if edge.type == "contradicts" else "#64748b")
        width = 4 if hot else 2
        dash = " stroke-dasharray='6 5'" if edge.type == "contradicts" else ""
        label_x = (x1 + x2) / 2
        label_y = (y1 + y2) / 2
        edge_svg.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{color}' stroke-width='{width}'{dash}/>")
        edge_svg.append(f"<text x='{label_x}' y='{label_y}' class='edge-label'>{html.escape(edge.type)}</text>")
    node_svg = []
    for node in graph.nodes.values():
        x, y = positions[node.id]
        radius = 42 if node.id in hot_nodes else 34
        color = TYPE_COLOR[node.type]
        node_svg.append(f"<circle cx='{x}' cy='{y}' r='{radius}' fill='{color}' fill-opacity='.20' stroke='{color}' stroke-width='3'/>")
        node_svg.append(f"<text x='{x}' y='{y - 4}' class='node-label'>{html.escape(node.label[:26])}</text>")
        node_svg.append(f"<text x='{x}' y='{y + 13}' class='type-label'>{html.escape(node.type)} · {node.confidence:.2f}</text>")
    answer = html.escape(result.answer) if result else "Run a query to highlight evidence paths."
    seeds = ""
    if result:
        seeds = "".join(f"<li>{html.escape(graph.nodes[node_id].label)} <code>{score}</code></li>" for node_id, score in result.seed_nodes)
    legend = "".join(f"<span><i style='background:{color}'></i>{name}</span>" for name, color in sorted(dict(TYPE_COLOR).items()))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Noema living idea memory graph</title>
<style>
body{{margin:0;background:#070a13;color:#edf5ff;font-family:Inter,ui-sans-serif,system-ui,sans-serif;line-height:1.45}}
.wrap{{max-width:1180px;margin:auto;padding:28px}}
.card{{border:1px solid rgba(255,255,255,.14);border-radius:22px;background:linear-gradient(180deg,rgba(255,255,255,.075),rgba(255,255,255,.035));box-shadow:0 24px 70px rgba(0,0,0,.35);padding:22px;margin:16px 0}}
h1{{font-size:clamp(2rem,5vw,4rem);line-height:1;margin:.1em 0}} .muted{{color:#a9b7cc}} code{{color:#67e8f9}}
svg{{width:100%;height:auto;border:1px solid rgba(255,255,255,.12);border-radius:18px;background:radial-gradient(circle at 20% 10%,rgba(103,232,249,.14),transparent 34%),#0b1020}}
.node-label{{fill:#edf5ff;text-anchor:middle;font-size:12px;font-weight:800}} .type-label,.edge-label{{fill:#cbd5e1;text-anchor:middle;font-size:10px}}
.legend{{display:flex;flex-wrap:wrap;gap:10px}} .legend span{{border:1px solid rgba(255,255,255,.14);border-radius:999px;padding:5px 9px;color:#cbd5e1}} .legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
</style>
</head>
<body><div class="wrap">
<p class="muted">Noema prototype · Dynamic Multimodal Scientific Memory Graph</p>
<h1>Living idea memory graph</h1>
<section class="card"><h2>Query result</h2><p>{answer}</p><ol>{seeds}</ol></section>
<section class="card"><h2>Graph / hypergraph substrate</h2><svg viewBox="0 0 1100 760" role="img" aria-label="Noema memory graph">{''.join(edge_svg)}{''.join(node_svg)}</svg></section>
<section class="card"><h2>Legend</h2><div class="legend">{legend}</div></section>
<section class="card"><h2>Operator layer</h2><p class="muted">Prototype implements local relational messages, global shortcut attention, hyperedge claim propagation, sheaf-style contradiction tension, and temporal SSM-style recency blending.</p></section>
</div></body></html>"""



def render_graph_ui_html(graph: MemoryGraph, *, result: QueryResult | None = None) -> str:
    """Render the CBM-inspired interactive 3D graph UI shell."""
    from .layout3d import graph_to_layout_data

    payload = graph_to_layout_data(graph, result=result)
    data = json.dumps(payload, ensure_ascii=False)
    answer = html.escape(result.answer) if result else "Run a query to highlight evidence paths."
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Noema interactive memory graph</title>
<script>window.NOEMA_GRAPH_DATA = {data};</script>
<style>
:root{{color-scheme:dark;font-family:Inter,ui-sans-serif,system-ui,sans-serif;background:#050816;color:#e5eefb}}
body{{margin:0;min-height:100vh;background:radial-gradient(circle at 20% 0%,rgba(103,232,249,.18),transparent 32%),#050816}}
#root{{min-height:100vh}}
.fallback{{max-width:1100px;margin:0 auto;padding:32px}}
.card{{border:1px solid rgba(148,163,184,.22);border-radius:22px;background:rgba(15,23,42,.78);box-shadow:0 24px 80px rgba(0,0,0,.32);padding:22px}}
pre{{white-space:pre-wrap;overflow:auto;max-height:62vh;background:#020617;border-radius:16px;padding:16px}}
.badge{{display:inline-flex;margin:4px 6px 4px 0;padding:4px 9px;border:1px solid rgba(148,163,184,.3);border-radius:999px;color:#cbd5e1}}
</style>
</head>
<body>
<div id="root">
  <main class="fallback">
    <h1>Noema interactive memory graph</h1>
    <p>{answer}</p>
    <section class="card">
      <p><strong>{len(payload["nodes"])}</strong> nodes / <strong>{len(payload["edges"])}</strong> edges. Build <code>ui/</code> for the full React Three.js graph UI.</p>
      <div id="legend"></div>
      <pre id="graph-json"></pre>
    </section>
  </main>
</div>
<script>
const payload = window.NOEMA_GRAPH_DATA;
document.getElementById('graph-json').textContent = JSON.stringify(payload, null, 2);
document.getElementById('legend').innerHTML = [...new Set(payload.nodes.map(n => n.label))]
  .sort().map(label => `<span class="badge">${{label}}</span>`).join('');
</script>
</body>
</html>"""

def _positions(graph: MemoryGraph) -> dict[str, tuple[int, int]]:
    ids = list(graph.nodes)
    center_x, center_y = 550, 380
    positions: dict[str, tuple[int, int]] = {}
    type_offsets = {
        "Concept": (center_x, center_y),
        "Claim": (450, 340),
        "Method": (720, 280),
        "Paper": (240, 230),
        "Slide": (270, 520),
        "Evaluation": (800, 540),
        "UserNote": (180, 420),
    }
    grouped: dict[str, list[str]] = defaultdict(list)
    for node_id, node in graph.nodes.items():
        grouped[node.type].append(node_id)
    for node_type, node_ids in grouped.items():
        base_x, base_y = type_offsets.get(node_type, (center_x, center_y))
        count = len(node_ids)
        for index, node_id in enumerate(node_ids):
            if node_type == "Concept" and count == 1:
                positions[node_id] = (base_x, base_y)
                continue
            angle = 2 * math.pi * index / max(1, count)
            radius = 90 + 18 * count
            positions[node_id] = (int(base_x + radius * math.cos(angle)), int(base_y + radius * math.sin(angle)))
    for index, node_id in enumerate(ids):
        positions.setdefault(node_id, (120 + index * 70 % 900, 120 + index * 113 % 540))
    return positions


def _dot_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
