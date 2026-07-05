const fallback = "#94a3b8";

export function colorForLabel(label: string): string {
  const colors: Record<string, string> = {
    Paper: "#60a5fa",
    Passage: "#93c5fd",
    Figure: "#38bdf8",
    Table: "#22d3ee",
    Equation: "#67e8f9",
    Slide: "#a78bfa",
    Dataset: "#34d399",
    Method: "#fbbf24",
    Claim: "#fb7185",
    Hypothesis: "#f472b6",
    Concept: "#86efac",
    UserNote: "#c4b5fd",
    Evaluation: "#facc15",
  };
  return colors[label] ?? fallback;
}

export function statusColor(status?: string): string {
  if (status === "evidence") return "#67e8f9";
  if (status === "tension") return "#fb7185";
  return fallback;
}
