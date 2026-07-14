from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from noema.cli import main
from noema.demo import build_demo_graph
from noema.layout3d import graph_to_layout_data
from noema.visualize import render_graph_ui_html, render_html


class SmokeTests(unittest.TestCase):
    def test_image_jepa_demo_command_is_architecture_only(self) -> None:
        from noema.cli import build_parser

        args = build_parser().parse_args(["jepa-image-demo"])

        self.assertEqual(args.command, "jepa-image-demo")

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


    def test_layout3d_exports_graph_ui_contract(self) -> None:
        graph = build_demo_graph()
        result = graph.query("living idea memory graph")
        data = graph_to_layout_data(graph, result=result, iterations=5)
        self.assertEqual(data["total_nodes"], len(graph.nodes))
        self.assertTrue(data["nodes"])
        self.assertTrue(data["edges"])
        self.assertTrue({"id", "x", "y", "z", "label", "name", "size", "color"}.issubset(data["nodes"][0]))

    def test_html3d_visualization_contains_embedded_graph_data(self) -> None:
        graph = build_demo_graph()
        result = graph.query("living idea memory graph")
        output = render_graph_ui_html(graph, result=result)
        self.assertIn("window.NOEMA_GRAPH_DATA", output)
        self.assertIn("Noema interactive memory graph", output)

    def test_cli_demo_writes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "demo.html"
            self.assertEqual(main(["demo", "--visualize", "html", "--output", str(output)]), 0)
            self.assertTrue(output.exists())
            self.assertIn("Noema prototype", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
