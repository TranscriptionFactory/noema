import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { GraphNode } from "../lib/types";

interface Props {
  nodes: GraphNode[];
  highlightedIds: Set<string>;
  onHover: (node: GraphNode | null) => void;
  onClick: (node: GraphNode) => void;
}

export function NodeCloud({ nodes, highlightedIds, onHover, onClick }: Props) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const sphere = useMemo(() => new THREE.SphereGeometry(1, 24, 16), []);
  const tempObj = useMemo(() => new THREE.Object3D(), []);
  const tempColor = useMemo(() => new THREE.Color(), []);

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const hasHighlight = highlightedIds.size > 0;
    nodes.forEach((node, i) => {
      const highlighted = !hasHighlight || highlightedIds.has(node.id);
      tempObj.position.set(node.x, node.y, node.z);
      const scale = Math.max(3, node.size) * (highlighted ? 0.55 : 0.25);
      tempObj.scale.setScalar(scale);
      tempObj.updateMatrix();
      mesh.setMatrixAt(i, tempObj.matrix);
      tempColor.set(node.color);
      if (!highlighted) tempColor.lerp(new THREE.Color("#0f172a"), 0.65);
      mesh.setColorAt(i, tempColor);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
  }, [nodes, highlightedIds, tempObj, tempColor]);

  return (
    <instancedMesh
      ref={meshRef}
      args={[sphere, undefined, nodes.length]}
      onPointerOver={(e) => {
        e.stopPropagation();
        if (e.instanceId !== undefined) onHover(nodes[e.instanceId]);
      }}
      onPointerOut={() => onHover(null)}
      onClick={(e) => {
        e.stopPropagation();
        if (e.instanceId !== undefined) onClick(nodes[e.instanceId]);
      }}
    >
      <meshStandardMaterial vertexColors emissive="#07111f" roughness={0.55} metalness={0.08} />
    </instancedMesh>
  );
}
