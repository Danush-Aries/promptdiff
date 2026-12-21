"""CLI exit-code tests and pytest-plugin collection test (all offline)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET

from typer.testing import CliRunner

from promptdiff import assertions
from promptdiff.cli import app

runner = CliRunner()
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
CASSETTES = os.path.join(os.path.dirname(__file__), "cassettes")
GREETINGS = os.path.join(FIXTURES, "greetings.promptdiff.yaml")


def test_cli_version():
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert "promptdiff" in res.stdout


def test_cli_list_assertions_matches_registry():
    res = runner.invoke(app, ["list", "--assertions"])
    assert res.exit_code == 0
    for name in assertions.list_types():
        assert name in res.stdout


def test_cli_run_all_pass_exit_0():
    res = runner.invoke(app, ["run", GREETINGS, "--cassette-dir", CASSETTES])
    assert res.exit_code == 0
    assert "passed" in res.stdout


def test_cli_run_failure_exit_1(tmp_path):
    # Suite name must match the committed cassette (greetings.json) so the prompt replays,
    # then the wrong-answer assertion fails -> exit 1 (a real assertion failure, not a miss).
    suite = tmp_path / "greetings.promptdiff.yaml"
    suite.write_text(
        "name: greetings\n"
        "defaults: { provider: openai, model: gpt-4o-mini, params: { temperature: 0 } }\n"
        "cases:\n"
        "  - name: capital_of_france\n"
        '    prompt: "What is the capital of France? Answer in one word."\n'
        "    assertions:\n"
        "      - type: contains\n"
        "        value: Berlin\n"
    )
    res = runner.invoke(app, ["run", str(suite), "--cassette-dir", CASSETTES])
    assert res.exit_code == 1


def test_cli_run_cassette_miss_exit_3(tmp_path):
    suite = tmp_path / "miss.promptdiff.yaml"
    suite.write_text(
        "name: miss\n"
        "defaults: { provider: openai, model: gpt-4o-mini }\n"
        "cases:\n"
        "  - name: unknown\n"
        '    prompt: "never recorded prompt"\n'
        "    assertions:\n"
        "      - type: contains\n"
        "        value: x\n"
    )
    res = runner.invoke(app, ["run", str(suite), "--cassette-dir", str(tmp_path)])
    assert res.exit_code == 3


def test_cli_diff_regression_exit_1(tmp_path):
    from promptdiff.models import CaseResult, Completion, Report, RunResult

    def rep(ok):
        run = RunResult(
            suite_name="s",
            provider="replay",
            model="m",
            started_at="t",
            case_results=[CaseResult("c", ok, Completion("", "m", "replay"))],
        )
        return Report(run=run, promptdiff_version="0.1.0")

    base = tmp_path / "base.json"
    curr = tmp_path / "curr.json"
    base.write_text(rep(True).to_json())
    curr.write_text(rep(False).to_json())
    res = runner.invoke(app, ["diff", str(base), str(curr)])
    assert res.exit_code == 1


def test_cli_init_scaffolds(tmp_path):
    res = runner.invoke(app, ["init", "--dir", str(tmp_path)])
    assert res.exit_code == 0
    assert (tmp_path / "prompts" / "example.promptdiff.yaml").exists()


# ---- pytest plugin collection (via pytester) ------------------------------

pytest_plugins = ["pytester"]


def test_pytest_plugin_collects_yaml_cases(pytester):
    # The promptdiff plugin auto-registers via its entry point; build a suite + cassette
    # in the sandbox and confirm pytest collects one item per case and runs it offline.
    from promptdiff.models import Cassette, Completion
    from promptdiff.providers.cassette import make_entry

    cas = Cassette(path=str(pytester.path / "cassettes" / "mini.json"))
    cas.put(make_entry("openai", "m", "say hi", {}, Completion("hi there", "m", "openai")))
    cas.save()

    # NB: write directly — pytester.makefile() uses with_suffix() and would strip
    # the ".promptdiff" segment, producing "mini.yaml" which the plugin ignores.
    (pytester.path / "mini.promptdiff.yaml").write_text(
        "name: mini\n"
        "defaults: { provider: openai, model: m }\n"
        "cases:\n"
        "  - name: greet\n"
        '    prompt: "say hi"\n'
        "    assertions:\n"
        "      - type: contains\n"
        "        value: hi\n"
    )
    result = pytester.runpytest_subprocess("-o", "promptdiff_cassette_dir=cassettes", "-v")
    result.assert_outcomes(passed=1)
    assert "greet" in result.stdout.str()


def test_init_replays_offline_and_preserves_edits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    assert runner.invoke(app, ["run", "prompts"]).exit_code == 0
    suite = tmp_path / "prompts" / "example.promptdiff.yaml"
    suite.write_text("my changes")
    assert runner.invoke(app, ["init"]).exit_code == 2
    assert suite.read_text() == "my changes"


def test_init_preserves_existing_cassette_without_creating_suite(tmp_path):
    cassette = tmp_path / "tests" / "cassettes" / "example.json"
    cassette.parent.mkdir(parents=True)
    cassette.write_text("existing")
    assert runner.invoke(app, ["init", "--dir", str(tmp_path)]).exit_code == 2
    assert cassette.read_text() == "existing"
    assert not (tmp_path / "prompts" / "example.promptdiff.yaml").exists()


def test_offline_provider_override_selects_recording():
    args = ["run", GREETINGS, "--cassette-dir", CASSETTES, "--provider"]
    assert runner.invoke(app, [*args, "anthropic"]).exit_code == 3
    assert runner.invoke(app, [*args, "replay"]).exit_code == 0


def test_record_provider_error_is_not_success(tmp_path, monkeypatch):
    from promptdiff.providers.openai import OpenAIProvider

    def unavailable(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(OpenAIProvider, "generate", unavailable)
    args = ["record", GREETINGS, "--cassette-dir", str(tmp_path)]
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "unavailable" in result.stdout
    assert runner.invoke(app, [*args, "--provider", "replay"]).exit_code == 2


def test_record_and_replay_per_case_providers(tmp_path, monkeypatch):
    from promptdiff.models import Completion
    from promptdiff.providers.anthropic import AnthropicProvider
    from promptdiff.providers.openai import OpenAIProvider

    def generate(self, prompt, params):
        return Completion(self.name, params["_model"], self.name)

    monkeypatch.setattr(OpenAIProvider, "generate", generate)
    monkeypatch.setattr(AnthropicProvider, "generate", generate)
    monkeypatch.chdir(tmp_path)
    Path("mixed.yaml").write_text(
        "name: mixed\n"
        "defaults: {provider: openai, model: m}\n"
        "cases:\n"
        "  - name: first\n"
        "    prompt: hello\n"
        "    assertions: [{type: exact, value: openai}]\n"
        "  - name: second\n"
        "    provider: anthropic\n"
        "    prompt: hello\n"
        "    assertions: [{type: exact, value: anthropic}]\n"
    )
    assert runner.invoke(app, ["record", "mixed.yaml"]).exit_code == 0
    assert runner.invoke(app, ["run", "mixed.yaml"]).exit_code == 0


def test_diff_invalid_report_is_config_error(tmp_path):
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{}")
    assert runner.invoke(app, ["diff", str(invalid), str(invalid)]).exit_code == 2


def test_multi_suite_reports_and_regression(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["init"]).exit_code == 0
    cassette = Path("tests/cassettes/greetings.json")
    cassette.write_bytes((Path(CASSETTES) / cassette.name).read_bytes())
    args = ["run", "prompts", GREETINGS, "--report"]
    assert runner.invoke(app, [*args, "json", "--out", "before.json"]).exit_code == 0
    assert len(json.loads(Path("before.json").read_text())) == 2

    suite = Path("prompts/example.promptdiff.yaml")
    suite.write_text(suite.read_text().replace("value: Paris", "value: '\"Berlin\"'"))
    assert runner.invoke(app, [*args, "json", "--out", "after.json"]).exit_code == 1
    result = runner.invoke(app, ["diff", "before.json", "after.json", "--format", "json"])
    assert result.exit_code == 1
    diff = json.loads(result.stdout)
    assert diff["regressions"] == ["example::capital_of_france"]
    assert diff["counts"]["unchanged"] == 3

    result = runner.invoke(app, [*args, "junit"])
    assert result.exit_code == 1
    root = ET.fromstring(result.stdout)
    assert len(root.findall("testsuite")) == 2
    assert '"berlin"' in root.find(".//failure").get("message")
