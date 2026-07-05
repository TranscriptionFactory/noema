"""Shared visualization colors for Noema renderers."""

from __future__ import annotations

from collections import defaultdict

TYPE_COLOR = defaultdict(
    lambda: "#94a3b8",
    {
        "Paper": "#60a5fa",
        "Passage": "#93c5fd",
        "Figure": "#38bdf8",
        "Table": "#22d3ee",
        "Equation": "#67e8f9",
        "Slide": "#a78bfa",
        "Dataset": "#34d399",
        "Method": "#fbbf24",
        "Claim": "#fb7185",
        "Hypothesis": "#f472b6",
        "Concept": "#86efac",
        "UserNote": "#c4b5fd",
        "Evaluation": "#facc15",
    },
)
