"""CLI module for RAG-Inspect.

Provides a command-line interface for running
diagnostics on RAG pipeline outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from rag_inspect import __version__
from rag_inspect.doctor import Doctor
from rag_inspect.models import (
    GeneratedResponse,
    QueryInput,
    ReferenceAnswer,
    RetrievedContext,
    RetrievedDocument,
)


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI.

    Returns:
        An argparse ArgumentParser configured with
        the rag-inspect subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="rag-inspect",
        description="Diagnose RAG pipeline failures.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"rag-inspect {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")

    # diagnose subcommand
    diag_parser = subparsers.add_parser(
        "diagnose",
        help="Run a full diagnostic on a RAG execution.",
    )
    diag_parser.add_argument(
        "--query",
        required=True,
        help="The user query text.",
    )
    diag_parser.add_argument(
        "--response",
        required=True,
        help="The generated response text.",
    )
    diag_parser.add_argument(
        "--context-file",
        help="Path to a JSON file with retrieved documents.",
    )
    diag_parser.add_argument(
        "--reference",
        help="Optional ground-truth reference answer.",
    )

    return parser


def run_diagnose(args: argparse.Namespace) -> int:
    """Run the diagnose command.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    doctor = Doctor()

    query = QueryInput(text=args.query)
    response = GeneratedResponse(text=args.response)

    context = RetrievedContext(documents=[])
    if args.context_file:
        try:
            with open(args.context_file, "r") as f:
                docs_data = json.load(f)
            context = RetrievedContext(
                documents=[
                    RetrievedDocument(
                        content=d["content"],
                        score=d.get("score", 0.0),
                        metadata=d.get("metadata", {}),
                    )
                    for d in docs_data
                ],
            )
        except (FileNotFoundError, KeyError) as exc:
            print(f"Error loading context file: {exc}", file=sys.stderr)
            return 1

    reference = (
        ReferenceAnswer(text=args.reference)
        if args.reference
        else None
    )

    report = doctor.diagnose(
        query=query,
        context=context,
        response=response,
        reference=reference,
    )

    print(json.dumps(report.model_dump(), indent=2))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for the CLI.

    Args:
        argv: Command-line arguments (defaults to sys.argv).

    Returns:
        Exit code.
    """
    parser = create_parser()
    args = parser.parse_args(argv)

    if args.command == "diagnose":
        return run_diagnose(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
