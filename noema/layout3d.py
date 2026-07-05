"""3D layout adapter for the interactive Noema graph UI.

Inspired by codebase-memory-mcp's `src/ui/layout3d.c`: deterministic seeded
positions, force-directed local optimization, visual node sizing/coloring, and a
compact `{nodes, edges, total_nodes}` JSON contract for a Three.js UI.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .model import Edge, MemoryGraph, QueryResult
from .visual_style import TYPE_COLOR


@dataclass(slots=True)
class _Body:
    id: str
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    mass: float = 1.0


def graph_to_layout_data(
    graph: MemoryGraph,
    *,
    result: QueryResult | None = None,
    iterations: int = 180,
    width: float = 900.0,
) -> dict[str, Any]:
    """Return CBM-style 3D graph data for the Noema UI."""
    hot_nodes, hot_edges = _result_highlights(result)
    node_ids = list(graph.nodes)
    bodies = _initial_bodies(graph, node_ids, width=width)
    index = {node_id: i for i, node_id in enumerate(node_ids)}
    layout_edges = [edge for edge in graph.edges if edge.source in index and edge.target in index]
    _optimize(bodies, layout_edges, index, iterations=max(0, iterations))
    _normalize(bodies, width=width)

    outgoing, incoming = _degrees(layout_edges)
    body_by_id = {body.id: body for body in bodies}
    nodes = []
    for node_id in node_ids:
        node = graph.nodes[node_id]
        body = body_by_id[node_id]
        degree = incoming[node_id] + outgoing[node_id]
        activation = float(node.state.get("activation", node.confidence))
        tension = float(node.state.get("tension", 0.0))
        nodes.append(
            {
                "id": node_id,
                "x": round(body.x, 3),
                "y": round(body.y, 3),
                "z": round(body.z, 3),
                "label": node.type,
                "name": node.label,
                "summary": node.summary,
                "confidence": round(node.confidence, 4),
                "activation": round(activation, 4),
                "tension": round(tension, 4),
                "version": node.version,
                "size": round(_node_size(node.type, degree, activation), 3),
                "color": _node_color(node.type, node_id in hot_nodes, tension),
                "status": _node_status(node_id, hot_nodes, tension),
                "in_edges": incoming[node_id],
                "out_edges": outgoing[node_id],
                "provenance": node.provenance,
            }
        )

    edges = []
    for edge in layout_edges:
        edge_id = (edge.source, edge.target, edge.type)
        edges.append(
            {
                "source": edge.source,
                "target": edge.target,
                "type": edge.type,
                "weight": round(edge.weight, 4),
                "confidence": round(edge.confidence, 4),
                "hot": edge_id in hot_edges or (edge.target, edge.source, edge.type) in hot_edges,
            }
        )

    hyperedges = []
    for hyperedge in graph.hyperedges:
        hyperedges.append(
            {
                "id": hyperedge.id,
                "label": hyperedge.label,
                "type": hyperedge.type,
                "confidence": round(hyperedge.confidence, 4),
                "members": hyperedge.members,
            }
        )

    return {"nodes": nodes, "edges": edges, "hyperedges": hyperedges, "total_nodes": len(nodes)}


def _initial_bodies(graph: MemoryGraph, node_ids: list[str], *, width: float) -> list[_Body]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for node_id in node_ids:
        grouped[graph.nodes[node_id].type].append(node_id)

    type_count = max(1, len(grouped))
    type_radius = width * 0.28
    bodies: list[_Body] = []
    for type_index, (node_type, ids) in enumerate(grouped.items()):
        theta = 2.0 * math.pi * type_index / type_count
        anchor_x = type_radius * math.cos(theta)
        anchor_y = type_radius * math.sin(theta)
        anchor_z = width * 0.12 * math.sin(theta * 1.7)
        local_radius = 45.0 + 18.0 * math.sqrt(len(ids))
        for local_index, node_id in enumerate(ids):
            seed = _fnv1a(f"{node_type}:{node_id}")
            angle = 2.0 * math.pi * (local_index / max(1, len(ids))) + _rand(seed) * 0.7
            z_jitter = (_rand(seed >> 8) - 0.5) * 80.0
            node = graph.nodes[node_id]
            bodies.append(
                _Body(
                    id=node_id,
                    x=anchor_x + local_radius * math.cos(angle),
                    y=anchor_y + local_radius * math.sin(angle),
                    z=anchor_z + z_jitter,
                    mass=1.0 + max(0.0, node.confidence),
                )
            )
    return bodies


def _optimize(bodies: list[_Body], edges: list[Edge], index: dict[str, int], *, iterations: int) -> None:
    if len(bodies) < 2 or iterations <= 0:
        return
    area = max(1.0, len(bodies)) * 4200.0
    repulsion = math.sqrt(area)
    spring = 0.008
    desired = 120.0
    dt = 0.035

    for step in range(iterations):
        cooling = 1.0 - (step / max(1, iterations))
        for body in bodies:
            body.vx *= 0.82
            body.vy *= 0.82
            body.vz *= 0.82

        for i, left in enumerate(bodies):
            for right in bodies[i + 1 :]:
                dx = left.x - right.x
                dy = left.y - right.y
                dz = left.z - right.z
                dist2 = dx * dx + dy * dy + dz * dz + 0.01
                dist = math.sqrt(dist2)
                force = repulsion * repulsion / dist2
                fx = force * dx / dist
                fy = force * dy / dist
                fz = force * dz / dist
                left.vx += fx / left.mass * dt
                left.vy += fy / left.mass * dt
                left.vz += fz / left.mass * dt
                right.vx -= fx / right.mass * dt
                right.vy -= fy / right.mass * dt
                right.vz -= fz / right.mass * dt

        for edge in edges:
            source = bodies[index[edge.source]]
            target = bodies[index[edge.target]]
            dx = target.x - source.x
            dy = target.y - source.y
            dz = target.z - source.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) + 0.01
            force = spring * edge.weight * (dist - desired)
            fx = force * dx / dist
            fy = force * dy / dist
            fz = force * dz / dist
            source.vx += fx * dt
            source.vy += fy * dt
            source.vz += fz * dt
            target.vx -= fx * dt
            target.vy -= fy * dt
            target.vz -= fz * dt

        for body in bodies:
            body.x += body.vx * cooling
            body.y += body.vy * cooling
            body.z += body.vz * cooling


def _normalize(bodies: list[_Body], *, width: float) -> None:
    if not bodies:
        return
    cx = sum(body.x for body in bodies) / len(bodies)
    cy = sum(body.y for body in bodies) / len(bodies)
    cz = sum(body.z for body in bodies) / len(bodies)
    max_abs = max(
        max(abs(body.x - cx), abs(body.y - cy), abs(body.z - cz)) for body in bodies
    ) or 1.0
    scale = (width * 0.48) / max_abs
    for body in bodies:
        body.x = (body.x - cx) * scale
        body.y = (body.y - cy) * scale
        body.z = (body.z - cz) * scale


def _degrees(edges: list[Edge]) -> tuple[dict[str, int], dict[str, int]]:
    outgoing: dict[str, int] = defaultdict(int)
    incoming: dict[str, int] = defaultdict(int)
    for edge in edges:
        outgoing[edge.source] += 1
        incoming[edge.target] += 1
    return outgoing, incoming


def _result_highlights(result: QueryResult | None) -> tuple[set[str], set[tuple[str, str, str]]]:
    hot_nodes: set[str] = set()
    hot_edges: set[tuple[str, str, str]] = set()
    if not result:
        return hot_nodes, hot_edges
    hot_nodes.update(node_id for node_id, _ in result.seed_nodes)
    for path in result.evidence_paths:
        hot_nodes.update(path.node_ids)
        hot_edges.update(zip(path.node_ids, path.node_ids[1:], path.edge_types))
    for edge in result.conflicts:
        hot_nodes.add(edge.source)
        hot_nodes.add(edge.target)
        hot_edges.add((edge.source, edge.target, edge.type))
    return hot_nodes, hot_edges


def _node_size(node_type: str, degree: int, activation: float) -> float:
    base = {"Concept": 18.0, "Claim": 15.0, "Hypothesis": 15.0, "Paper": 13.0}.get(node_type, 11.0)
    return base + math.sqrt(max(0, degree)) * 2.2 + max(0.0, activation) * 4.0


def _node_color(node_type: str, hot: bool, tension: float) -> str:
    if hot:
        return "#67e8f9"
    if tension > 0.25:
        return "#fb7185"
    return TYPE_COLOR[node_type]


def _node_status(node_id: str, hot_nodes: set[str], tension: float) -> str:
    if node_id in hot_nodes:
        return "evidence"
    if tension > 0.25:
        return "tension"
    return "normal"


def _fnv1a(text: str) -> int:
    h = 2166136261
    for char in text:
        h ^= ord(char)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _rand(seed: int) -> float:
    seed = (seed ^ 61) ^ (seed >> 16)
    seed = (seed + (seed << 3)) & 0xFFFFFFFF
    seed ^= seed >> 4
    seed = (seed * 0x27D4EB2D) & 0xFFFFFFFF
    seed ^= seed >> 15
    return (seed & 0xFFFFFF) / float(0x1000000)
