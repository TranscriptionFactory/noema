import type { GraphData, GraphNode } from "../lib/types";
import { colorForLabel } from "../lib/colors";

interface Props {
  node: GraphNode | null;
  graph: GraphData;
  onNavigate: (node: GraphNode) => void;
}

export function NodeDetailPanel({ node, graph, onNavigate }: Props) {
  if (!node) {
    return <p className="muted">Select a node to inspect confidence, activation, tension, provenance, and neighbors.</p>;
  }
  const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
  const neighbors: { edge: GraphData["edges"][number]; node: GraphNode; direction: "in" | "out" }[] = [];
  for (const edge of graph.edges) {
    if (edge.source === node.id) {
      const target = nodeMap.get(edge.target);
      if (target) neighbors.push({ edge, node: target, direction: "out" });
    }
    if (edge.target === node.id) {
      const source = nodeMap.get(edge.source);
      if (source) neighbors.push({ edge, node: source, direction: "in" });
    }
  }

  return (
    <div className="detail">
      <span className="pill" style={{ borderColor: colorForLabel(node.label), color: colorForLabel(node.label) }}>{node.label}</span>
      <h2>{node.name}</h2>
      {node.summary && <p>{node.summary}</p>}
      <dl>
        <dt>confidence</dt><dd>{node.confidence?.toFixed(3) ?? "—"}</dd>
        <dt>activation</dt><dd>{node.activation?.toFixed(3) ?? "—"}</dd>
        <dt>tension</dt><dd>{node.tension?.toFixed(3) ?? "—"}</dd>
        <dt>version</dt><dd>{node.version ?? "—"}</dd>
      </dl>
      <h3>Neighbors</h3>
      <div className="neighbors">
        {neighbors.map(({ edge, node: neighbor, direction }, index) => (
          <button key={`${neighbor.id}-${index}`} onClick={() => onNavigate(neighbor)}>
            <span>{direction === "out" ? "→" : "←"} {edge.type}</span>
            <strong>{neighbor.name}</strong>
          </button>
        ))}
      </div>
      {node.provenance && Object.keys(node.provenance).length > 0 && (
        <>
          <h3>Provenance</h3>
          <pre>{JSON.stringify(node.provenance, null, 2)}</pre>
        </>
      )}
    </div>
  );
}
