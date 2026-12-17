"""Tests for the execution-trace and workflow-summary formatter."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentflow.cli import main as cli_main
from agentflow.lexer import tokenize
from agentflow.parser import parse_tokens
from agentflow.reporting import format_summary, format_trace
from agentflow.runtime import ExecutionResult, TraceEvent, execute

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"

SAMPLE = """
AGENT Worker ROLE "Builds";
TASK Job WITH Worker;

EXECUTE WORKFLOW;
"""


def _run(source: str) -> ExecutionResult:
    lex_res = tokenize(source, filename="<report>")
    assert lex_res.ok, lex_res.diagnostics
    parse_res = parse_tokens(lex_res.tokens, filename="<report>")
    assert parse_res.ok, parse_res.diagnostics
    result = execute(parse_res.program)
    assert result.ok, result.diagnostics
    return result


def test_trace_starts_with_a_header() -> None:
    assert format_trace(()) == "--- EXECUTION TRACE ---"


def test_trace_numbers_events_three_digits_wide() -> None:
    events = (
        TraceEvent(seq=1, kind="TASK_START", message="task=A"),
        TraceEvent(seq=2, kind="TASK_SUCCESS", message="task=A"),
    )
    text = format_trace(events)
    assert "[001] TASK_START: task=A" in text
    assert "[002] TASK_SUCCESS: task=A" in text


def test_summary_counts_every_task_once() -> None:
    result = _run(SAMPLE)
    text = format_summary(result)
    assert "status=SUCCESS" in text
    assert "tasks=1" in text
    assert "succeeded=1" in text and "failed=0" in text and "pending=0" in text


@pytest.mark.parametrize(
    ("example", "status"),
    [("run_basic.awf", "SUCCESS"), ("run_after_hooks.awf", "FAILED")],
)
def test_cli_prints_the_summary_line(
    example: str, status: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli_main(["--run", str(EXAMPLES_DIR / example)])
    out = capsys.readouterr().out
    assert code == 0
    assert f"[Workflow Summary] status={status}" in out
