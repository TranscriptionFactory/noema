import { Text } from "@react-three/drei";
import { useMemo } from "react";
import type { GraphNode } from "../lib/types";

interface Props {
  nodes: GraphNode[];
  highlightedIds: Set<string>;
}

export function NodeLabels({ nodes, highlightedIds }: Props) {
  const labeled = useMemo(() => {
    const hasHighlight = highlightedIds.size > 0;
    const source = hasHighlight ? nodes.filter((n) => highlightedIds.has(n.id)) : nodes;
    return [...source].sort((a, b) => b.size - a.size).slice(0, hasHighlight ? 48 : 80);
  }, [nodes, highlightedIds]);

  return (
    <group>
      {labeled.map((node) => (
        <Text
          key={node.id}
          position={[node.x, node.y + node.size * 0.85, node.z]}
          fontSize={12}
          color="#e5eefb"
          anchorX="center"
          anchorY="middle"
          outlineWidth={0.4}
          outlineColor="#020617"
        >
          {node.name}
        </Text>
      ))}
    </group>
  );
}
