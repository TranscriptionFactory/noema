import { Line } from "@react-three/drei";
import type { GraphEdge, GraphNode } from "../lib/types";

interface Props {
  edges: GraphEdge[];
  nodeMap: Map<string, GraphNode>;
  highlightedIds: Set<string>;
}

export function EdgeLines({ edges, nodeMap, highlightedIds }: Props) {
  const hasHighlight = highlightedIds.size > 0;
  return (
    <group>
      {edges.map((edge, index) => {
        const source = nodeMap.get(edge.source);
        const target = nodeMap.get(edge.target);
        if (!source || !target) return null;
        const hot = edge.hot || highlightedIds.has(edge.source) || highlightedIds.has(edge.target);
        const color = hot ? "#67e8f9" : edge.type === "contradicts" ? "#fb7185" : "#334155";
        return (
          <Line
            key={`${edge.source}-${edge.target}-${edge.type}-${index}`}
            points={[
              [source.x, source.y, source.z],
              [target.x, target.y, target.z],
            ]}
            color={color}
            lineWidth={hot ? 2.2 : 0.85}
            transparent
            opacity={!hasHighlight || hot ? 0.78 : 0.16}
          />
        );
      })}
    </group>
  );
}
