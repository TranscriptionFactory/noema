"""Command-line entry point for the Noema prototype."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from .demo import build_demo_graph
from .model import MemoryGraph, ingest_text
from .visualize import render_dot, render_graph_ui_html, render_html, render_json

DEFAULT_QUERY = "How should a living scientific idea be represented and updated?"
VISUALIZATIONS = ("none", "json", "dot", "html", "html3d")
OPERATORS = ("hybrid", "local", "global", "hyper", "sheaf", "ssm")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="noema",
        description="Prototype Dynamic Multimodal Scientific Memory Graph CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="Run seeded demo graph from docs.")
    _add_query_args(demo, include_db=False)
    demo.add_argument("--save-db", type=Path, help="Write graph JSON after propagation.")

    ingest = subparsers.add_parser("ingest", help="Ingest text notes/documents into a graph JSON file.")
    ingest.add_argument("inputs", nargs="+", type=Path, help="Text files to ingest.")
    ingest.add_argument("--db", type=Path, required=True, help="Graph JSON path to create/update.")
    ingest.add_argument("--from-demo", action="store_true", help="Seed with the demo graph before ingesting if DB is absent.")
    ingest.add_argument("--visualize", choices=VISUALIZATIONS, default="none")
    ingest.add_argument("--output", type=Path, help="Visualization output path.")

    query = subparsers.add_parser("query", help="Query a saved graph JSON file.")
    query.add_argument("db", type=Path, help="Graph JSON path.")
    query.add_argument("query", help="Question to answer from memory.")
    _add_query_args(query, include_db=True)

    visualize = subparsers.add_parser("visualize", help="Render a saved graph.")
    visualize.add_argument("db", type=Path, help="Graph JSON path.")
    visualize.add_argument("--visualize", choices=("json", "dot", "html", "html3d"), default="html")
    visualize.add_argument("--output", type=Path, help="Output path; stdout if omitted.")
    visualize.add_argument("--open", action="store_true", help="Open HTML output in a browser.")

    jepa = subparsers.add_parser("jepa-image-demo", help="Run the architecture-only image JEPA demo.")
    jepa.add_argument("--output", type=Path, default=Path("jepa_image_demo.html"), help="Standalone diagnostic HTML path.")

    idea_jepa = subparsers.add_parser("jepa-idea", help="Train the source-grounded scientific-idea JEPA experiment.")
    idea_jepa.add_argument("--corpus", type=Path, default=Path("data/ideas"), help="Idea corpus directory.")
    idea_jepa.add_argument("--idea", default="jepa", help="Idea to highlight in the diagnostic.")
    idea_jepa.add_argument("--output", type=Path, default=Path("artifacts/jepa_idea"), help="Artifact directory.")
    idea_jepa.add_argument("--steps", type=int, default=300, help="Bounded CPU optimizer steps.")
    idea_jepa.add_argument("--split-seed", type=int, default=7, help="Source-split seed.")
    idea_jepa.add_argument("--init-seed", type=int, default=7, help="Model initialization seed.")
    idea_jepa.add_argument("--seed", type=int, help="Legacy shortcut setting both seeds.")
    idea_jepa.add_argument(
        "--protocol",
        type=Path,
        default=Path("data/idea_fidelity_protocol_v1.json"),
        help="Frozen fidelity-evaluation protocol.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "jepa-image-demo":
        try:
            from .jepa import run_demo
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            parser.error("jepa-image-demo requires the 'jepa' extra; run with: uv run --extra jepa noema jepa-image-demo")
        result = run_demo(args.output)
        print(f"wrote architecture-only image JEPA diagnostic: {args.output} (loss {result.initial_loss:.4f} -> {result.final_loss:.4f})")
        return 0
    if args.command == "jepa-idea":
        try:
            from .idea_jepa import run_idea_jepa

            result = run_idea_jepa(
                args.corpus,
                args.output,
                idea=args.idea,
                steps=args.steps,
                split_seed=args.split_seed,
                init_seed=args.init_seed,
                seed=args.seed,
                protocol=args.protocol,
            )
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            parser.error("jepa-idea requires the 'jepa' extra; run with: uv run --extra jepa noema jepa-idea")
        p1_status = "P1 experiment passed" if result.acceptance_passed else "P1 experiment failed"
        status = f"{p1_status}; fidelity {result.fidelity_status.replace('_', ' ')}"
        print(f"wrote scientific-idea JEPA artifacts: {args.output} ({status})")
        return 0
    if args.command == "demo":
        graph = build_demo_graph()
        result = _run_query(graph, args.query, args.operator, args.steps, args.limit)
        print(result.answer)
        if args.save_db:
            graph.save(args.save_db)
            print(f"saved graph: {args.save_db}")
        _maybe_render(graph, args.visualize, args.output, result=result, open_browser=args.open)
        return 0
    if args.command == "ingest":
        if args.db.exists():
            graph = MemoryGraph.load(args.db)
        elif args.from_demo:
            graph = build_demo_graph()
        else:
            graph = MemoryGraph()
        for path in args.inputs:
            ingest_text(path, graph=graph)
        graph.save(args.db)
        print(f"saved graph: {args.db} ({len(graph.nodes)} nodes, {len(graph.edges)} edges)")
        _maybe_render(graph, args.visualize, args.output)
        return 0
    if args.command == "query":
        graph = MemoryGraph.load(args.db)
        result = _run_query(graph, args.query, args.operator, args.steps, args.limit)
        print(result.answer)
        _maybe_render(graph, args.visualize, args.output, result=result, open_browser=args.open)
        return 0
    if args.command == "visualize":
        graph = MemoryGraph.load(args.db)
        _maybe_render(graph, args.visualize, args.output, open_browser=args.open)
        return 0
    parser.error(f"unknown command {args.command}")
    return 2


def _add_query_args(parser: argparse.ArgumentParser, *, include_db: bool) -> None:
    if not include_db:
        parser.add_argument("--query", default=DEFAULT_QUERY, help="Question to run against memory.")
    parser.add_argument("--operator", choices=OPERATORS, default="hybrid", help="Message-passing operator to apply before query.")
    parser.add_argument("--steps", type=int, default=1, help="Message-passing propagation steps.")
    parser.add_argument("--limit", type=int, default=5, help="Number of seed/evidence paths to report.")
    parser.add_argument("--visualize", choices=VISUALIZATIONS, default="none", help="Visualization format.")
    parser.add_argument("--output", type=Path, help="Visualization output path; stdout if omitted.")
    parser.add_argument("--open", action="store_true", help="Open HTML visualization in a browser.")


def _run_query(graph: MemoryGraph, query: str, operator: str, steps: int, limit: int):
    graph.propagate(operator=operator, steps=steps)
    return graph.query(query, limit=limit, operator=operator)


def _maybe_render(
    graph: MemoryGraph,
    visualize: str,
    output: Path | None,
    *,
    result=None,
    open_browser: bool = False,
) -> None:
    if visualize == "none":
        return
    if visualize == "json":
        content = render_json(graph, result=result)
    elif visualize == "dot":
        content = render_dot(graph, result=result)
    elif visualize == "html":
        content = render_html(graph, result=result)
    elif visualize == "html3d":
        content = render_graph_ui_html(graph, result=result)
    else:
        raise ValueError(f"unknown visualization: {visualize}")
    if output:
        output.write_text(content, encoding="utf-8")
        print(f"wrote {visualize}: {output}")
        if open_browser and visualize in {"html", "html3d"}:
            webbrowser.open(output.resolve().as_uri())
    else:
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
