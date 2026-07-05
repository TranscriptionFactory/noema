import type { GraphNode } from "../lib/types";

export function NodeTooltip({ node }: { node: GraphNode }) {
  return (
    <div className="tooltip">
      <strong>{node.name}</strong>
      <span>{node.label}</span>
      {node.confidence !== undefined && <span>confidence {node.confidence.toFixed(2)}</span>}
    </div>
  );
}
