import { useEffect, useMemo, useState } from "react";
import { FilterPanel } from "./components/FilterPanel";
import { GraphScene } from "./components/GraphScene";
import { NodeDetailPanel } from "./components/NodeDetailPanel";
import type { GraphData, GraphNode } from "./lib/types";

declare global {
  interface Window {
    NOEMA_GRAPH_DATA?: GraphData;
  }
}

const demoData: GraphData = {
  nodes: [],
  edges: [],
  total_nodes: 0,
};

export function App() {
  const [data, setData] = useState<GraphData>(window.NOEMA_GRAPH_DATA ?? demoData);
  const labels = useMemo(() => [...new Set(data.nodes.map((n) => n.label))].sort(), [data]);
  const edgeTypes = useMemo(() => [...new Set(data.edges.map((e) => e.type))].sort(), [data]);
  const [enabledLabels, setEnabledLabels] = useState(() => new Set(labels));
  const [enabledEdgeTypes, setEnabledEdgeTypes] = useState(() => new Set(edgeTypes));
  const [selected, setSelected] = useState<GraphNode | null>(null);
  const [showLabels, setShowLabels] = useState(true);

  useEffect(() => {
    if (window.NOEMA_GRAPH_DATA) return;
    let cancelled = false;
    fetch("/noema-data.json")
      .then((response) => (response.ok ? response.json() : null))
      .then((payload) => {
        if (!cancelled && payload) setData(payload as GraphData);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    setEnabledLabels(new Set(labels));
  }, [labels]);

  useEffect(() => {
    setEnabledEdgeTypes(new Set(edgeTypes));
  }, [edgeTypes]);

  const filtered = useMemo<GraphData>(() => {
    const nodes = data.nodes.filter((n) => enabledLabels.has(n.label));
    const nodeIds = new Set(nodes.map((n) => n.id));
    const edges = data.edges.filter(
      (e) => enabledEdgeTypes.has(e.type) && nodeIds.has(e.source) && nodeIds.has(e.target),
    );
    return { ...data, nodes, edges };
  }, [data, enabledLabels, enabledEdgeTypes]);

  return (
    <main className="app-shell">
      <aside className="panel left-panel">
        <h1>Noema graph</h1>
        <p className="muted">CBM-inspired 3D layout for living idea memory graphs.</p>
        <FilterPanel
          labels={labels}
          edgeTypes={edgeTypes}
          enabledLabels={enabledLabels}
          enabledEdgeTypes={enabledEdgeTypes}
          onLabelsChange={setEnabledLabels}
          onEdgeTypesChange={setEnabledEdgeTypes}
          showLabels={showLabels}
          onShowLabelsChange={setShowLabels}
        />
      </aside>
      <section className="stage panel">
        <GraphScene data={filtered} selected={selected} onSelect={setSelected} showLabels={showLabels} />
        <div className="hud">
          {filtered.nodes.length.toLocaleString()} nodes / {filtered.edges.length.toLocaleString()} edges
        </div>
      </section>
      <aside className="panel right-panel">
        <NodeDetailPanel node={selected} graph={filtered} onNavigate={setSelected} />
      </aside>
    </main>
  );
}
