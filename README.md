# Promptdiff — LLM regression testing

**pytest for LLM prompts.** A regression-testing harness that catches when a prompt edit or a model swap *silently* regresses your outputs — before it ships.

[![ci](https://github.com/Danush-Aries/promptdiff/actions/workflows/ci.yml/badge.svg)](https://github.com/Danush-Aries/promptdiff/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

---

## The problem

Application code has a compiler, a type checker, and a red build when you break something. An LLM prompt has **none of that**. A one-word change to a system prompt, or a swap from `gpt-4o` to `gpt-4o-mini`, can silently:

- stop producing valid JSON your parser depends on,
- drop a required legal disclaimer,
- change tone/format enough to break a downstream step,
- regress on the exact edge case you fixed last month.

Teams ship these changes blind. **promptdiff is the missing red build.**

## Why it's different

There are great eval tools already. promptdiff is designed around three complementary capabilities:

1. **Snapshot / baseline regression as the core primitive** — like Jest snapshots or `syrupy`. Record the expected output once, commit it, and fail the build the moment it drifts. Not "is my model good?" but "**did my change change something?**"
2. **Native pytest ergonomics** — cases are collected and reported by pytest itself. `pytest -k`, `-x`, `-q`, fixtures, xdist, and every CI reporter just work. No new mental model.
3. **Offline-by-default VCR cassettes** — `promptdiff record` captures live responses into deterministic JSON fixtures once; every later `run` is hermetic, free, and CI-safe. **All real, but hermetic** — a fresh clone runs green with no API key and zero spend.

| | promptfoo | OpenAI Evals / deepeval | LangSmith / Braintrust | **promptdiff** |
|---|---|---|---|---|
| Snapshot/baseline regression | partial | no | no | **yes, core** |
| Native pytest | no (Node/YAML) | no | no | **yes** |
| Offline & free in CI | live by default | needs API | SaaS + network | **yes, default** |

## Install

From the repository root, in a Python 3.10+ virtual environment:

```bash
python -m pip install -e .          # core: typer, rich, pyyaml, jsonschema
python -m pip install -e ".[llm]"   # optional: OpenAI and Anthropic SDKs for recording
python -m pip install -e ".[dev]"   # optional: pytest, ruff, coverage
```

## 60-second quickstart

Run the committed example from the repository root, without an API key:

```bash
promptdiff run tests/fixtures
```

Or start in an empty directory after installation:

```bash
promptdiff init            # creates a suite and a synthetic cassette; won't overwrite edits
promptdiff run prompts/    # both cases replay offline
```

## Record your own responses

**1. Write a suite** — `prompts/greetings.promptdiff.yaml`:

```yaml
name: greetings
defaults:
  provider: openai
  model: gpt-4o-mini
  params: { temperature: 0 }
cases:
  - name: capital_of_france
    prompt: "What is the capital of France? Answer in one word."
    assertions:
      - type: contains
        value: Paris
        case_sensitive: false
  - name: structured_user
    prompt: "Return a JSON object with name and age."
    assertions:
      - type: json_schema
        schema:
          type: object
          required: [name, age]
          properties:
            name: { type: string }
            age:  { type: integer, minimum: 0 }
```

**2. Record once** with the `llm` extra installed and `OPENAI_API_KEY` set in your environment. This makes paid live requests for missing entries:

```bash
promptdiff record prompts/greetings.promptdiff.yaml
# Review tests/cassettes/greetings.json locally before sharing.
```

**3. Run forever, offline and free** — locally and in CI:

```bash
promptdiff run prompts/             # exit 0 all pass · 1 failure · 3 cassette miss
```

Replay matches the provider, model, rendered prompt, and generation parameters such as temperature. Changing them causes a cassette miss, not a live request. Record the new request before comparing results. Use `promptdiff record prompts/ --overwrite` to refresh even matching entries.

## Assertion reference

| Type | Config | Checks |
|---|---|---|
| `contains` | `value` (str \| list), `case_sensitive`, `all`/`any` | substring membership |
| `not_contains` | same as `contains` | forbidden text is absent |
| `regex` | `pattern`, `flags` (imsx), `full_match` | `re.search` / `re.fullmatch` |
| `exact` | `value`, `strip` | exact string equality |
| `json_schema` | `schema` (inline) or `schema_file` | output parses as JSON and validates (fenced/prose-tolerant) |
| `semantic_similarity` | `reference`, `threshold`, `metric` | embedding cosine, or offline Jaccard token-overlap fallback |
| `snapshot` | `id`, `update` | compares to a committed `__snapshots__/<suite>/<case>.txt`, unified diff on drift |

Any assertion accepts `negate: true`. `not_contains` is just `contains` + `negate`.

## Snapshot workflow

```yaml
- name: summary_format
  prompt: "Summarize the release notes in three bullets."
  assertions:
    - type: snapshot
```

First run records the output and passes (marked *new*). Every later run compares byte-for-byte and **fails with a unified diff** on drift. Accept an intended change with `promptdiff run prompts/ --update-snapshots`.

## Cassettes & record modes

Cassettes are sorted, pretty-printed JSON. `promptdiff run` is always offline unless you pass `--online`. With a live provider, `--record-mode` controls online runs:

| mode | behaviour |
|---|---|
| `none` | CLI and pytest replay only, with no live requests |
| `once` | replay if present, else record (default for `run --online`) |
| `new_episodes` | replay existing, record misses |
| `all` | always re-record |

The recorder redacts common credentials in request parameters and raw response
metadata, including headers nested in lists. It preserves prompts and completion
text for replay. Use synthetic examples, review fixtures before committing, and
rotate any credentials previously shared. Existing cassettes are unchanged.

## pytest usage

promptdiff registers a pytest plugin. Any `*.promptdiff.yaml` file is collected automatically, one test item per case:

```bash
pytest -q                                   # runs your prompt suites, offline
pytest -k capital_of_france                 # filter by case name
pytest --promptdiff-update-snapshots        # accept snapshot changes
```

To run a suite in a Python test from this repository:

```python
from promptdiff import run_suite
from promptdiff.loader import load_suite_file

def test_greetings():
    suite = load_suite_file("tests/fixtures/greetings.promptdiff.yaml")
    assert run_suite(suite).passed
```

## CI regression gate with `diff`

Save a baseline before editing, then compare with a new run. `diff` exits 1 for *regressions* (a case that flipped pass → fail). For multiple suites, JSON reports are arrays and `diff` identifies cases by `suite::case`.

```bash
promptdiff run tests/fixtures --report json --out baseline.json
# Make changes, then generate the current report.
promptdiff run tests/fixtures --report json --out current.json
promptdiff diff baseline.json current.json      # exit 1 if any regression
```

```yaml
# GitHub Actions steps after checkout and Python setup
- run: python -m pip install .
- run: promptdiff run tests/fixtures    # no secrets needed
```

## Cassette directory

The CLI accepts `--cassette-dir`. For pytest, set the directory in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
promptdiff_cassette_dir = "tests/cassettes"
```

## Exit codes

`0` all pass · `1` assertion failure or regression · `2` config/load error · `3` cassette miss in offline mode.

## Contributing

```bash
pip install -e ".[dev]"
ruff check src tests && ruff format --check src tests
pytest -q
```

The whole suite runs offline with no API key. PRs welcome.

## License

MIT © 2026 Dhanush Shankar


---

<p align="center">
  <b>⭐ If this project helps you, star it</b> — stars are how open-source tools get found, and every one directly supports more development.
  <br/><sub>· Found a bug? Open an <a href="https://github.com/Danush-Aries/promptdiff/issues">issue</a> · Want to chat? <a href="https://github.com/Danush-Aries/promptdiff/discussions">Discussions</a> · Contribute? See <a href="https://github.com/Danush-Aries/promptdiff/blob/main/CONTRIBUTING.md">CONTRIBUTING.md</a> ·</sub>
</p>

