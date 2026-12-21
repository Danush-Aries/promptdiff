"""Reporting — console (rich), JUnit XML, and JSON views of a run."""

from __future__ import annotations

from xml.etree import ElementTree as ET

from rich.console import Console
from rich.table import Table

from .models import RunResult


def render_console(run: RunResult, console: Console | None = None) -> None:
    """Print a pass/fail table plus per-assertion detail for failures."""
    console = console or Console()
    counts = run.counts
    table = Table(title=f"promptdiff · {run.suite_name} ({run.provider}/{run.model})")
    table.add_column("case", style="bold")
    table.add_column("result")
    table.add_column("assertions")
    for c in run.case_results:
        if c.error:
            status = "[red]ERROR[/red]"
            detail = c.error
        elif c.passed:
            status = "[green]PASS[/green]"
            detail = f"{len(c.assertion_results)} ok"
        else:
            status = "[red]FAIL[/red]"
            detail = "; ".join(f"{a.type}: {a.message}" for a in c.failed_assertions)
        table.add_row(c.case_name, status, detail)
    console.print(table)

    for c in run.case_results:
        for a in c.failed_assertions:
            if a.detail.get("diff"):
                console.print(f"\n[bold]{c.case_name}[/bold] · {a.type} diff:")
                console.print(a.detail["diff"])

    summary = (
        f"[green]{counts['passed']} passed[/green], "
        f"[red]{counts['failed']} failed[/red], "
        f"[yellow]{counts['errors']} errors[/yellow] "
        f"({counts['total']} total)"
    )
    console.print(summary)


def render_console_str(run: RunResult) -> str:
    """Render the console view into a string (used for ``--out`` / capture)."""
    from io import StringIO

    buf = StringIO()
    render_console(run, Console(file=buf, force_terminal=False, width=100))
    return buf.getvalue()


def _junit_suite(run: RunResult) -> ET.Element:
    counts = run.counts
    suite = ET.Element(
        "testsuite",
        name=run.suite_name,
        tests=str(counts["total"]),
        failures=str(counts["failed"]),
        errors=str(counts["errors"]),
    )
    for case in run.case_results:
        item = ET.SubElement(
            suite, "testcase", name=case.case_name, time=f"{(case.duration_ms or 0) / 1000:.4f}"
        )
        if case.error:
            ET.SubElement(item, "error", message=case.error)
        elif not case.passed:
            msg = "; ".join(f"{a.type}: {a.message}" for a in case.failed_assertions)
            ET.SubElement(item, "failure", message=msg)
    return suite


def to_junit_xml(run: RunResult, *others: RunResult) -> str:
    """Write one XML document, preserving the single-suite root for one run."""
    if others:
        root = ET.Element("testsuites")
        root.extend(_junit_suite(result) for result in (run, *others))
    else:
        root = _junit_suite(run)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"


__all__ = ["render_console", "render_console_str", "to_junit_xml"]
