"""promptdiff CLI.

    promptdiff run   PATHS...   # load suites, run assertions offline, report
    promptdiff record PATHS...  # capture live outputs into cassettes (needs API key)
    promptdiff diff  BASE CUR   # regression-gate two JSON reports
    promptdiff list  PATHS...   # list cases / assertion types
    promptdiff init             # scaffold an example suite
    promptdiff version

Exit codes: 0 all pass · 1 assertion failure/regression · 2 config/load error
            · 3 cassette miss in offline mode.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer
import yaml

from . import __version__, assertions
from .diff import diff_reports, render_diff_console
from .loader import LoaderError, discover_suites, parse_suite
from .models import Cassette, Completion, Report
from .providers import list_providers
from .providers.cassette import RECORD_MODES, make_entry
from .reporting import render_console, to_junit_xml
from .runner import build_report, cassette_path_for, run_suite

app = typer.Typer(add_completion=False, help="pytest for LLM prompts — offline regression testing.")


def _load(paths: list[str]):
    try:
        suites = discover_suites(paths)
    except LoaderError as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise typer.Exit(2) from e
    if not suites:
        typer.secho(f"error: no suites found in {paths}", fg="red", err=True)
        raise typer.Exit(2)
    return suites


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"promptdiff {__version__}")


@app.command(name="list")
def list_cmd(
    paths: list[str] = typer.Argument(None, help="suite files/dirs to inspect"),
    show_assertions: bool = typer.Option(False, "--assertions", help="list assertion types"),
    show_cases: bool = typer.Option(False, "--cases", help="list discovered cases"),
) -> None:
    """List discovered cases and/or the registered assertion types."""
    if show_assertions or not (show_cases or paths):
        typer.echo("assertion types:")
        for name in assertions.list_types():
            typer.echo(f"  {name}")
        typer.echo(f"providers: {', '.join(list_providers())}")
    if paths and (show_cases or not show_assertions):
        for suite in _load(paths):
            typer.echo(f"\n{suite.name}  ({suite.source_file})")
            for c in suite.cases:
                tags = f" [{', '.join(c.tags)}]" if c.tags else ""
                typer.echo(f"  {c.name}  ({len(c.assertions)} assertions){tags}")


@app.command()
def run(
    paths: list[str] = typer.Argument(..., help="suite YAML files or directories"),
    provider: str | None = typer.Option(None, "--provider", help="override provider"),
    record_mode: str = typer.Option("once", "--record-mode", help="none|once|new_episodes|all"),
    cassette_dir: str = typer.Option("tests/cassettes", "--cassette-dir"),
    snapshot_dir: str = typer.Option("__snapshots__", "--snapshot-dir"),
    update_snapshots: bool = typer.Option(False, "--update-snapshots"),
    report: str = typer.Option("console", "--report", help="console|json|junit"),
    out: Path | None = typer.Option(None, "--out", help="write report to FILE"),
    k: str | None = typer.Option(None, "-k", help="filter cases by name/tag substring"),
    fail_fast: bool = typer.Option(False, "--fail-fast"),
    offline: bool = typer.Option(
        True, "--offline/--online", help="force ReplayProvider (default: on)"
    ),
) -> None:
    """Run suites and report. Offline by default — zero network, zero cost."""
    suites = _load(paths)
    if record_mode not in RECORD_MODES:
        raise typer.BadParameter("expected none|once|new_episodes|all", param_hint="--record-mode")
    if report not in {"console", "json", "junit"}:
        raise typer.BadParameter("expected console|json|junit", param_hint="--report")
    all_pass = True
    saw_miss = False
    reports: list[Report] = []

    for suite in suites:
        run_result = run_suite(
            suite,
            provider=provider,
            record_mode=record_mode,
            cassette_dir=cassette_dir,
            offline=offline,
            snapshot_dir=snapshot_dir,
            update_snapshots=update_snapshots,
            name_filter=k,
            fail_fast=fail_fast,
        )
        reports.append(build_report(run_result))
        all_pass = all_pass and run_result.passed
        for c in run_result.case_results:
            if c.error and "CassetteMiss" in c.error:
                saw_miss = True

    if report == "json":
        payload = (
            reports[0].to_json()
            if len(reports) == 1
            else json.dumps(
                [r.to_dict() for r in reports], indent=2, sort_keys=True, ensure_ascii=False
            )
        )
        _emit(payload, out)
    elif report == "junit":
        _emit(to_junit_xml(*(r.run for r in reports)), out)
    else:
        for r in reports:
            render_console(r.run)

    if saw_miss:
        raise typer.Exit(3)
    raise typer.Exit(0 if all_pass else 1)


@app.command()
def record(
    paths: list[str] = typer.Argument(..., help="suite YAML files or directories"),
    provider: str | None = typer.Option(None, "--provider"),
    cassette_dir: str = typer.Option("tests/cassettes", "--cassette-dir"),
    overwrite: bool = typer.Option(False, "--overwrite", help="re-record existing entries"),
) -> None:
    """Capture live provider outputs into cassettes (needs an API key)."""
    suites = _load(paths)
    mode = "all" if overwrite else "new_episodes"
    failed = False
    for suite in suites:
        names = {provider or case.provider for case in suite.cases}
        if "replay" in names or names.difference(list_providers()):
            typer.secho(
                f"error: {suite.name} needs a live --provider to record", fg="red", err=True
            )
            raise typer.Exit(2)
        run_result = run_suite(
            suite,
            provider=provider,
            record_mode=mode,
            cassette_dir=cassette_dir,
            offline=False,
        )
        if run_result.passed:
            typer.echo(f"recorded {suite.name}: {run_result.counts}")
        else:
            failed = True
            render_console(run_result)
    if failed:
        raise typer.Exit(1)


def _read_report(path: Path) -> Report | list[Report]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        if not data:
            raise ValueError(f"empty report list: {path}")
        return [Report.from_dict(item) for item in data]
    return Report.from_dict(data)


@app.command(name="diff")
def diff_cmd(
    baseline: Path = typer.Argument(..., help="baseline report JSON"),
    current: Path = typer.Argument(..., help="current report JSON"),
    fail_on_regression: bool = typer.Option(True, "--fail-on-regression/--no-fail-on-regression"),
    format: str = typer.Option("console", "--format", help="console|json"),
) -> None:
    """Compare two JSON reports; non-zero exit on any regression."""
    if format not in {"console", "json"}:
        raise typer.BadParameter("expected console|json", param_hint="--format")
    try:
        d = diff_reports(_read_report(baseline), _read_report(current))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise typer.Exit(2) from e

    if format == "json":
        typer.echo(
            json.dumps(
                {"counts": d.counts(), "regressions": [x.case_name for x in d.regressions]},
                indent=2,
            )
        )
    else:
        render_diff_console(d)

    if fail_on_regression and d.has_regressions:
        raise typer.Exit(1)
    raise typer.Exit(0)


@app.command()
def init(
    directory: Path = typer.Option(Path("."), "--dir", help="target directory"),
) -> None:
    """Scaffold a runnable offline suite and synthetic cassette."""
    suite = parse_suite(yaml.safe_load(_EXAMPLE_SUITE))
    example = directory / "prompts" / "example.promptdiff.yaml"
    cassette = Cassette(path=cassette_path_for(suite, str(directory / "tests" / "cassettes")))
    responses = {"capital_of_france": "Paris", "json_output": '{"name": "Ada", "age": 36}'}
    for case in suite.cases:
        completion = Completion(responses[case.name], case.model, case.provider)
        cassette.put(
            make_entry(case.provider, case.model, case.rendered_prompt, case.params, completion)
        )

    files = {example: _EXAMPLE_SUITE, Path(cassette.path): cassette.serialize()}
    for path in files:
        if path.exists() or path.is_symlink():
            typer.secho(f"error: refusing to overwrite {path}", fg="red", err=True)
            raise typer.Exit(2)
    try:
        for path, content in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
            typer.echo(f"wrote {path}")
    except OSError as e:
        typer.secho(f"error: {e}", fg="red", err=True)
        raise typer.Exit(2) from e
    typer.echo(f"next: run `promptdiff run prompts/` from {directory}")


def _emit(payload: str, out: Path | None) -> None:
    if out:
        out.write_text(payload, encoding="utf-8")
        typer.echo(f"wrote report to {out}")
    else:
        typer.echo(payload)


_EXAMPLE_SUITE = """\
name: example
defaults:
  provider: openai
  model: gpt-4o-mini
  params:
    temperature: 0
cases:
  - name: capital_of_france
    prompt: "What is the capital of France? Answer in one word."
    assertions:
      - type: contains
        value: Paris
        case_sensitive: false
  - name: json_output
    prompt: "Return a JSON object with name and age."
    assertions:
      - type: json_schema
        schema:
          type: object
          required: [name, age]
          properties:
            name: { type: string }
            age: { type: integer, minimum: 0 }
"""

if __name__ == "__main__":
    app()
