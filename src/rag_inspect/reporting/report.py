"""Report generation for RAG-Inspect.

Formats diagnostic results into human-readable reports
for consumption by developers and operators.
"""

from __future__ import annotations

from typing import Optional

from rag_inspect.models import (
    DiagnosticReport,
    EvidenceType,
    FailureCategory,
)


class ReportGenerator:
    """Generate human-readable diagnostic reports.

    Formats DiagnosticReport objects into structured
    text reports suitable for consumption by developers.
    """

    def generate_text(self, report: DiagnosticReport) -> str:
        """Generate a text report from a DiagnosticReport.

        Args:
            report: The diagnostic report to format.

        Returns:
            A formatted text report string.
        """
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("RAG-Inspect Diagnostic Report")
        lines.append("=" * 60)
        lines.append("")

        # Query and Response
        lines.append("## Query")
        lines.append(report.query)
        lines.append("")
        lines.append("## Response")
        lines.append(report.response)
        lines.append("")

        # Failure Category
        lines.append("## Failure Classification")
        lines.append(f"Category: {report.failure_category.value}")
        lines.append("")

        # Root Causes
        if report.root_causes:
            lines.append("## Root Causes")
            for i, rc in enumerate(report.root_causes, 1):
                lines.append(f"  {i}. {rc.category.value}")
                lines.append(f"     {rc.description}")
                lines.append(f"     Confidence: {rc.confidence:.2f}")
                if rc.evidence:
                    lines.append("     Evidence:")
                    for ev in rc.evidence:
                        lines.append(f"       - {ev.claim}")
                lines.append("")
        else:
            lines.append("## Root Causes")
            lines.append("  None identified.")
            lines.append("")

        # Evidence Summary
        lines.append("## Evidence Summary")
        for etype in EvidenceType:
            count = sum(
                1 for ev in report.evidence
                if ev.evidence_type == etype
            )
            lines.append(f"  {etype.value}: {count}")
        lines.append("")

        # Recommendations
        if report.recommendations:
            lines.append("## Recommendations")
            for i, rec in enumerate(report.recommendations, 1):
                lines.append(f"  {i}. [{rec.priority}] {rec.action}")
            lines.append("")

        # Limitations
        if report.limitations:
            lines.append("## Limitations")
            lines.append(f"  {report.limitations}")
            lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)

    def generate_json(self, report: DiagnosticReport) -> str:
        """Generate a JSON report from a DiagnosticReport.

        Args:
            report: The diagnostic report to serialize.

        Returns:
            A JSON string representation of the report.
        """
        import json
        return json.dumps(report.model_dump(), indent=2)

    def generate_markdown(self, report: DiagnosticReport) -> str:
        """Generate a Markdown report from a DiagnosticReport.

        Args:
            report: The diagnostic report to format.

        Returns:
            A formatted Markdown string.
        """
        lines: list[str] = []
        lines.append("# RAG-Inspect Diagnostic Report")
        lines.append("")
        lines.append("## Query")
        lines.append(report.query)
        lines.append("")
        lines.append("## Response")
        lines.append(report.response)
        lines.append("")
        lines.append("## Failure Classification")
        lines.append(f"**Category**: `{report.failure_category.value}`")
        lines.append("")

        if report.root_causes:
            lines.append("## Root Causes")
            for i, rc in enumerate(report.root_causes, 1):
                lines.append(f"{i}. **{rc.category.value}**")
                lines.append(f"   {rc.description}")
                lines.append(f"   Confidence: {rc.confidence:.2f}")
                lines.append("")

        if report.recommendations:
            lines.append("## Recommendations")
            for i, rec in enumerate(report.recommendations, 1):
                lines.append(f"{i}. **[{rec.priority}]** {rec.action}")
            lines.append("")

        if report.limitations:
            lines.append("## Limitations")
            lines.append(f"{report.limitations}")
            lines.append("")

        return "\n".join(lines)
