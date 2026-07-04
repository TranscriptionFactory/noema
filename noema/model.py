"""Core living idea memory graph model."""

from __future__ import annotations

import dataclasses
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .embedding import blend, cosine, embed_text

POSITIVE_EDGES = {"supports", "extends", "refines", "uses_method", "evaluated_on", "has_evidence", "part_of", "depends_on", "generates_hypothesis", "same_as"}
NEGATIVE_EDGES = {"contradicts"}
TEMPORAL_EDGES = {"supersedes"}
RELATION_WEIGHT = defaultdict(
    lambda: 0.55,
    {
        "supports": 0.9,
        "has_evidence": 0.95,
        "contradicts": -0.8,
        "supersedes": 0.75,
        "refines": 0.7,
        "extends": 0.65,
        "uses_method": 0.55,
        "evaluated_on": 0.5,
        "part_of": 0.5,
        "depends_on": 0.45,
        "generates_hypothesis": 0.45,
        "same_as": 0.8,
    },
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(slots=True)
class Node:
    id: str
    type: str
    label: str
    summary: str = ""
    confidence: float = 0.5
    version: int = 1
    created_at: str = field(default_factory=utc_now)
    provenance: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)
    state: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.embedding:
            self.embedding = embed_text(f"{self.type} {self.label}. {self.summary}")
        if not self.state:
            self.state = {"activation": self.confidence, "tension": 0.0, "recency": float(self.version)}


@dataclass(slots=True)
class Edge:
    source: str
    target: str
    type: str
    weight: float = 1.0
    confidence: float = 0.7
    created_at: str = field(default_factory=utc_now)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Hyperedge:
    id: str
    type: str
    label: str
    members: dict[str, str]
    confidence: float = 0.7
    created_at: str = field(default_factory=utc_now)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvidencePath:
    node_ids: list[str]
    edge_types: list[str]
    score: float


@dataclass(slots=True)
class QueryResult:
    query: str
    answer: str
    seed_nodes: list[tuple[str, float]]
    evidence_paths: list[EvidencePath]
    conflicts: list[Edge]
    operator: str


class MemoryGraph:
    """Typed, temporal, provenance-bearing idea memory graph."""

    def __init__(self, *, dim: int = 96) -> None:
        self.dim = dim
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.hyperedges: list[Hyperedge] = []
        self.versions: list[dict[str, Any]] = []

    def add_node(self, node: Node | None = None, **kwargs: Any) -> Node:
        node = node or Node(**kwargs)
        self.nodes[node.id] = node
        return node

    def add_edge(self, edge: Edge | None = None, **kwargs: Any) -> Edge:
        edge = edge or Edge(**kwargs)
        if edge.source not in self.nodes or edge.target not in self.nodes:
            missing = [node_id for node_id in (edge.source, edge.target) if node_id not in self.nodes]
            raise KeyError(f"edge references unknown node(s): {missing}")
        self.edges.append(edge)
        return edge

    def add_hyperedge(self, hyperedge: Hyperedge | None = None, **kwargs: Any) -> Hyperedge:
        hyperedge = hyperedge or Hyperedge(**kwargs)
        missing = [node_id for node_id in hyperedge.members.values() if node_id not in self.nodes]
        if missing:
            raise KeyError(f"hyperedge references unknown node(s): {missing}")
        self.hyperedges.append(hyperedge)
        return hyperedge

    def checkpoint(self, label: str, **metadata: Any) -> None:
        self.versions.append({"label": label, "created_at": utc_now(), **metadata})

    def neighbors(self, node_id: str, *, directed: bool = False) -> list[tuple[str, Edge]]:
        items: list[tuple[str, Edge]] = []
        for edge in self.edges:
            if edge.source == node_id:
                items.append((edge.target, edge))
            elif not directed and edge.target == node_id:
                items.append((edge.source, edge))
        return items

    def rank(self, query: str, *, limit: int = 5, type_filter: set[str] | None = None) -> list[tuple[Node, float]]:
        query_embedding = embed_text(query, dim=self.dim)
        scored = []
        for node in self.nodes.values():
            if type_filter and node.type not in type_filter:
                continue
            score = cosine(query_embedding, node.embedding) * 0.75 + node.confidence * 0.25
            scored.append((node, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def query(self, query: str, *, limit: int = 5, expand_hops: int = 2, operator: str = "hybrid") -> QueryResult:
        ranked = self.rank(query, limit=limit)
        evidence_paths = self._expand_paths([node.id for node, _ in ranked], hops=expand_hops)
        conflicts = self._conflicts_for({node_id for path in evidence_paths for node_id in path.node_ids})
        answer = self._synthesize_answer(query, ranked, evidence_paths, conflicts)
        return QueryResult(
            query=query,
            answer=answer,
            seed_nodes=[(node.id, round(score, 3)) for node, score in ranked],
            evidence_paths=evidence_paths[:limit],
            conflicts=conflicts,
            operator=operator,
        )

    def propagate(self, *, operator: str = "hybrid", steps: int = 1) -> None:
        """Prototype operator layer: local/global/hyper/sheaf/SSM message updates."""

        operator = operator.lower()
        valid = {"hybrid", "local", "global", "hyper", "sheaf", "ssm"}
        if operator not in valid:
            raise ValueError(f"unknown operator {operator!r}; choose one of {sorted(valid)}")
        for _ in range(max(0, steps)):
            old_embeddings = {node_id: node.embedding[:] for node_id, node in self.nodes.items()}
            old_states = {node_id: dict(node.state) for node_id, node in self.nodes.items()}
            new_embeddings: dict[str, list[float]] = {}
            new_states: dict[str, dict[str, float]] = {}
            for node_id, node in self.nodes.items():
                messages: list[list[float]] = [old_embeddings[node_id]]
                weights: list[float] = [1.0]
                activation = old_states[node_id].get("activation", node.confidence)
                tension = old_states[node_id].get("tension", 0.0)
                if operator in {"hybrid", "local", "sheaf"}:
                    for other_id, edge in self.neighbors(node_id):
                        relation_weight = RELATION_WEIGHT[edge.type] * edge.weight * edge.confidence
                        messages.append(old_embeddings[other_id])
                        weights.append(relation_weight)
                        if edge.type in NEGATIVE_EDGES:
                            tension += abs(relation_weight) * 0.2
                        elif edge.type in POSITIVE_EDGES:
                            activation += abs(relation_weight) * 0.03
                if operator in {"hybrid", "global"}:
                    global_peers = self._global_peers(node_id, old_embeddings, limit=3)
                    for other_id, similarity in global_peers:
                        messages.append(old_embeddings[other_id])
                        weights.append(0.35 * similarity)
                if operator in {"hybrid", "hyper"}:
                    for hyperedge in self.hyperedges:
                        if node_id in hyperedge.members.values():
                            peer_ids = [value for value in hyperedge.members.values() if value != node_id]
                            for peer_id in peer_ids:
                                messages.append(old_embeddings[peer_id])
                                weights.append(0.45 * hyperedge.confidence / max(1, len(peer_ids)))
                            activation += 0.04 * hyperedge.confidence
                if operator in {"hybrid", "ssm"}:
                    recency = old_states[node_id].get("recency", float(node.version))
                    activation = 0.82 * activation + 0.18 * min(1.0, recency / max(1.0, len(self.versions) + 1.0))
                if operator in {"hybrid", "sheaf"} and tension:
                    activation = max(0.0, activation - 0.08 * min(1.0, tension))
                new_embeddings[node_id] = blend(messages, weights=weights)
                new_states[node_id] = {
                    "activation": round(min(1.0, max(0.0, activation)), 4),
                    "tension": round(min(1.0, tension), 4),
                    "recency": old_states[node_id].get("recency", float(node.version)),
                }
            for node_id, node in self.nodes.items():
                node.embedding = new_embeddings[node_id]
                node.state = new_states[node_id]
                node.confidence = round((node.confidence + node.state["activation"]) / 2, 4)
        self.checkpoint("propagate", operator=operator, steps=steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "nodes": [dataclasses.asdict(node) for node in self.nodes.values()],
            "edges": [dataclasses.asdict(edge) for edge in self.edges],
            "hyperedges": [dataclasses.asdict(hyperedge) for hyperedge in self.hyperedges],
            "versions": self.versions,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MemoryGraph":
        graph = cls(dim=int(data.get("dim", 96)))
        for node_data in data.get("nodes", []):
            graph.add_node(Node(**node_data))
        for edge_data in data.get("edges", []):
            graph.add_edge(Edge(**edge_data))
        for hyperedge_data in data.get("hyperedges", []):
            graph.add_hyperedge(Hyperedge(**hyperedge_data))
        graph.versions = list(data.get("versions", []))
        return graph

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MemoryGraph":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def _global_peers(self, node_id: str, embeddings: dict[str, list[float]], *, limit: int) -> list[tuple[str, float]]:
        peers = []
        for other_id, embedding in embeddings.items():
            if other_id == node_id:
                continue
            score = cosine(embeddings[node_id], embedding)
            if score > 0:
                peers.append((other_id, score))
        peers.sort(key=lambda item: item[1], reverse=True)
        return peers[:limit]

    def _expand_paths(self, seed_ids: list[str], *, hops: int) -> list[EvidencePath]:
        paths: list[EvidencePath] = []
        seen: set[tuple[str, ...]] = set()
        for seed_id in seed_ids:
            queue: deque[tuple[str, list[str], list[str], float]] = deque([(seed_id, [seed_id], [], 1.0)])
            while queue:
                node_id, path, edge_types, score = queue.popleft()
                key = tuple(path)
                if key not in seen and len(path) > 1:
                    seen.add(key)
                    paths.append(EvidencePath(path, edge_types, round(score, 4)))
                if len(edge_types) >= hops:
                    continue
                for other_id, edge in self.neighbors(node_id):
                    if other_id in path:
                        continue
                    edge_score = abs(RELATION_WEIGHT[edge.type]) * edge.confidence * edge.weight
                    queue.append((other_id, path + [other_id], edge_types + [edge.type], score * edge_score))
        paths.sort(key=lambda item: item.score, reverse=True)
        return paths

    def _conflicts_for(self, node_ids: set[str]) -> list[Edge]:
        return [edge for edge in self.edges if edge.type == "contradicts" and (edge.source in node_ids or edge.target in node_ids)]

    def _synthesize_answer(
        self,
        query: str,
        ranked: list[tuple[Node, float]],
        evidence_paths: list[EvidencePath],
        conflicts: list[Edge],
    ) -> str:
        top = ranked[:3]
        if not top:
            return "No evidence found in memory."
        top_labels = "; ".join(f"{node.label} ({node.type}, score={score:.2f})" for node, score in top)
        path_bits = []
        for path in evidence_paths[:3]:
            labels = " -> ".join(self.nodes[node_id].label for node_id in path.node_ids)
            relations = "/".join(path.edge_types)
            path_bits.append(f"{labels} [{relations}, {path.score:.2f}]")
        conflict_text = ""
        if conflicts:
            conflict_text = " Conflicting evidence is preserved via: " + "; ".join(
                f"{self.nodes[edge.source].label} contradicts {self.nodes[edge.target].label}" for edge in conflicts[:3]
            ) + "."
        return (
            f"For query '{query}', strongest memory seeds are: {top_labels}. "
            f"Evidence paths: {' | '.join(path_bits) if path_bits else 'seed evidence only'}."
            f"{conflict_text}"
        )


def ingest_text(path: str | Path, *, graph: MemoryGraph | None = None, source_type: str = "UserNote") -> MemoryGraph:
    """Add a text note/document as typed note + claim/concept nodes using simple heuristics."""

    graph = graph or MemoryGraph()
    source_path = Path(path)
    text = source_path.read_text(encoding="utf-8")
    note_id = f"note:{source_path.stem}"
    note = graph.add_node(
        id=note_id,
        type=source_type,
        label=source_path.name,
        summary=text[:500],
        confidence=0.65,
        provenance={"path": str(source_path)},
    )
    lines = [line.strip(" -*\t") for line in text.splitlines() if len(line.strip()) > 24]
    for index, line in enumerate(lines[:20], start=1):
        lowered = line.lower()
        node_type = "Claim" if any(word in lowered for word in ("should", "supports", "contradicts", "improves", "because")) else "Concept"
        node_id = f"{note_id}:{node_type.lower()}:{index}"
        graph.add_node(
            id=node_id,
            type=node_type,
            label=line[:80],
            summary=line,
            confidence=0.55,
            provenance={"path": str(source_path), "line_index": index},
        )
        graph.add_edge(source=note.id, target=node_id, type="has_evidence", confidence=0.65)
    graph.checkpoint("ingest", path=str(source_path))
    return graph
