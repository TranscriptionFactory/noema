import { OrbitControls, Stars } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useMemo, useState } from "react";
import * as THREE from "three";
import { EdgeLines } from "./EdgeLines";
import { NodeCloud } from "./NodeCloud";
import { NodeLabels } from "./NodeLabels";
import { NodeTooltip } from "./NodeTooltip";
import type { GraphData, GraphNode } from "../lib/types";

interface Props {
  data: GraphData;
  selected: GraphNode | null;
  onSelect: (node: GraphNode) => void;
  showLabels: boolean;
}

export function GraphScene({ data, selected, onSelect, showLabels }: Props) {
  const [hovered, setHovered] = useState<GraphNode | null>(null);
  const nodeMap = useMemo(() => new Map(data.nodes.map((n) => [n.id, n])), [data.nodes]);
  const highlightedIds = useMemo(() => {
    if (!selected) return new Set<string>();
    const ids = new Set<string>([selected.id]);
    for (const edge of data.edges) {
      if (edge.source === selected.id) ids.add(edge.target);
      if (edge.target === selected.id) ids.add(edge.source);
    }
    return ids;
  }, [data.edges, selected]);

  return (
    <div className="scene-wrap">
      <Canvas camera={{ position: [0, 120, 760], fov: 48 }} dpr={[1, 1.5]} gl={{ antialias: true }}>
        <color attach="background" args={["#050816"]} />
        <fog attach="fog" args={["#050816", 900, 2100]} />
        <ambientLight intensity={0.8} />
        <pointLight position={[300, 400, 500]} intensity={1.2} color="#67e8f9" />
        <Stars radius={1200} depth={80} count={1800} factor={4} fade speed={0.35} />
        <EdgeLines edges={data.edges} nodeMap={nodeMap} highlightedIds={highlightedIds} />
        <NodeCloud nodes={data.nodes} highlightedIds={highlightedIds} onHover={setHovered} onClick={onSelect} />
        {showLabels && <NodeLabels nodes={data.nodes} highlightedIds={highlightedIds} />}
        <OrbitControls makeDefault enableDamping dampingFactor={0.08} />
      </Canvas>
      {hovered && <NodeTooltip node={hovered} />}
    </div>
  );
}

export function vectorFor(node: GraphNode): THREE.Vector3 {
  return new THREE.Vector3(node.x, node.y, node.z);
}
