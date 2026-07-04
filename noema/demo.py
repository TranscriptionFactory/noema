"""Seed graph from the current project docs."""

from __future__ import annotations

from .model import MemoryGraph


def build_demo_graph() -> MemoryGraph:
    """Build a tiny living idea memory graph reflecting docs/ source-of-truth."""

    graph = MemoryGraph()
    graph.add_node(
        id="doc:presentation_brief",
        type="Paper",
        label="Presentation brief",
        summary="Dynamic multimodal scientific memory graph is the recommended architecture for living idea memory.",
        confidence=0.95,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "6-341"},
    )
    graph.add_node(
        id="artifact:operator_layer",
        type="Slide",
        label="Bleeding-edge message passing artifact",
        summary="Interactive operator demo: relational messages, sparse global attention, hypergraph claims, sheaf disagreement, temporal SSM.",
        confidence=0.9,
        provenance={"path": "docs/bleeding_edge_graph_message_passing_artifact.html", "lines": "21-96"},
    )
    graph.add_node(
        id="idea:living_memory_graph",
        type="Concept",
        label="Living idea memory graph",
        summary="Temporal heterogeneous graph/hypergraph with vector embeddings, provenance, validation, and operator updates.",
        confidence=0.92,
    )
    graph.add_node(
        id="claim:not_flat_rag",
        type="Claim",
        label="RAG alone is insufficient",
        summary="Flat vector retrieval does not naturally encode contradiction, provenance, temporal belief state, or n-ary scientific claims.",
        confidence=0.86,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "34,270-272"},
    )
    graph.add_node(
        id="claim:best_architecture",
        type="Claim",
        label="Use a dynamic multimodal scientific memory graph",
        summary="The best architecture combines graph store, vector store, document store, temporal layer, provenance, validation, operator layer, and concept layer.",
        confidence=0.94,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "36-52"},
    )
    graph.add_node(
        id="claim:hyperclaims",
        type="Claim",
        label="Scientific claims should be hyperedges",
        summary="Method, dataset, measurement, result, caveat, evidence, confidence, and timestamp form an n-ary claim structure.",
        confidence=0.88,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "186-199"},
    )
    graph.add_node(
        id="claim:contradictions_structure",
        type="Claim",
        label="Contradictions should remain explicit",
        summary="Contradictions should create graph structure and uncertainty instead of overwriting memory.",
        confidence=0.9,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "219-240,311"},
    )
    graph.add_node(
        id="method:hybrid_retrieval",
        type="Method",
        label="Hybrid vector seed plus graph expansion",
        summary="Query through semantic seeds, graph expansion, temporal/provenance filters, reranking, evidence paths, and uncertainty.",
        confidence=0.82,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "208-214"},
    )
    graph.add_node(
        id="operator:relational_transformer",
        type="Method",
        label="Relational graph transformer stack",
        summary="Relational message passing plus sparse global attention, hyperedge updates, temporal memory state, and sheaf contradiction maps.",
        confidence=0.84,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "117-151"},
    )
    graph.add_node(
        id="operator:sheaf",
        type="Method",
        label="Sheaf contradiction maps",
        summary="Relation-specific alignment maps keep disagreement structured instead of averaging contradiction away.",
        confidence=0.78,
        provenance={"path": "docs/bleeding_edge_graph_message_passing_artifact.html", "lines": "87-96"},
    )
    graph.add_node(
        id="evidence:success_criterion",
        type="Evaluation",
        label="Source-backed evolving answer criterion",
        summary="System returns synthesized source-backed evidence paths, identifies conflicting evidence, and updates answers when new evidence is added.",
        confidence=0.87,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "339-341"},
    )
    graph.add_node(
        id="caveat:concept_only",
        type="Claim",
        label="Concept-only frameworks are useful but incomplete",
        summary="CAVs, CBMs, SAEs, VLM concept spaces, and causal representation learning are components, not the whole memory system.",
        confidence=0.83,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "55-66"},
    )

    graph.add_edge(source="doc:presentation_brief", target="claim:best_architecture", type="supports", confidence=0.96)
    graph.add_edge(source="doc:presentation_brief", target="claim:not_flat_rag", type="supports", confidence=0.9)
    graph.add_edge(source="claim:best_architecture", target="idea:living_memory_graph", type="refines", confidence=0.95)
    graph.add_edge(source="claim:not_flat_rag", target="idea:living_memory_graph", type="supports", confidence=0.83)
    graph.add_edge(source="method:hybrid_retrieval", target="idea:living_memory_graph", type="supports", confidence=0.82)
    graph.add_edge(source="operator:relational_transformer", target="idea:living_memory_graph", type="extends", confidence=0.82)
    graph.add_edge(source="artifact:operator_layer", target="operator:relational_transformer", type="has_evidence", confidence=0.88)
    graph.add_edge(source="operator:sheaf", target="claim:contradictions_structure", type="supports", confidence=0.8)
    graph.add_edge(source="claim:contradictions_structure", target="claim:not_flat_rag", type="refines", confidence=0.76)
    graph.add_edge(source="caveat:concept_only", target="claim:best_architecture", type="supports", confidence=0.8)
    graph.add_edge(source="caveat:concept_only", target="idea:living_memory_graph", type="contradicts", confidence=0.35, provenance={"note": "Caveat: concept frameworks can be a layer, not replacement."})
    graph.add_edge(source="evidence:success_criterion", target="idea:living_memory_graph", type="evaluated_on", confidence=0.84)

    graph.add_hyperedge(
        id="hyper:memory_graph_claim",
        type="ClaimHyperedge",
        label="Living idea memory graph architecture claim",
        members={
            "claim": "claim:best_architecture",
            "method": "method:hybrid_retrieval",
            "operator": "operator:relational_transformer",
            "caveat": "claim:contradictions_structure",
            "evidence": "doc:presentation_brief",
            "evaluation": "evidence:success_criterion",
        },
        confidence=0.9,
        provenance={"path": "docs/presentation_brief_living_idea_memory_graph.md", "lines": "186-230"},
    )
    graph.add_hyperedge(
        id="hyper:scientific_claim_shape",
        type="ClaimHyperedge",
        label="N-ary scientific claim shape",
        members={
            "claim": "claim:hyperclaims",
            "method": "operator:relational_transformer",
            "caveat": "claim:contradictions_structure",
            "evidence": "artifact:operator_layer",
        },
        confidence=0.86,
        provenance={"path": "docs/bleeding_edge_graph_message_passing_artifact.html", "lines": "83-96"},
    )
    graph.checkpoint("seed_demo", source="docs")
    return graph
