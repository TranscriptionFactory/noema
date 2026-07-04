from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from noema.cli import main
from noema.demo import build_demo_graph
from noema.visualize import render_html


class SmokeTests(unittest.TestCase):
    def test_demo_query_finds_evidence_and_conflict(self) -> None:
        graph = build_demo_graph()
        graph.propagate(operator="hybrid", steps=1)
        result = graph.query("How do contradictions update the living idea?", operator="hybrid")
        self.assertTrue(result.seed_nodes)
        self.assertTrue(result.evidence_paths)
        self.assertTrue(result.conflicts)
        self.assertIn("conflicting", result.answer.lower())

    def test_html_visualization_contains_svg(self) -> None:
        graph = build_demo_graph()
        result = graph.query("living idea memory graph")
        output = render_html(graph, result=result)
        self.assertIn("<svg", output)
        self.assertIn("Living idea memory graph", output)

    def test_cli_demo_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "demo.html"
            self.assertEqual(main(["demo", "--visualize", "html", "--output", str(output)]), 0)
            self.assertTrue(output.exists())
            self.assertIn("Noema prototype", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
