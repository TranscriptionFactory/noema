export interface GraphNode {
  id: string;
  x: number;
  y: number;
  z: number;
  label: string;
  name: string;
  summary?: string;
  confidence?: number;
  activation?: number;
  tension?: number;
  version?: number;
  size: number;
  color: string;
  status?: "normal" | "evidence" | "tension" | string;
  in_edges?: number;
  out_edges?: number;
  provenance?: Record<string, unknown>;
}

export interface GraphEdge {
  source: string;
  target: string;
  type: string;
  weight?: number;
  confidence?: number;
  hot?: boolean;
}

export interface Hyperedge {
  id: string;
  label: string;
  type: string;
  confidence?: number;
  members: Record<string, string>;
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
  hyperedges?: Hyperedge[];
  total_nodes: number;
}
