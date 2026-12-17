"""Tests for the Mermaid/DOT workflow graph renderer and the --graph CLI mode."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentflow.cli import main as cli_main
from agentflow.lexer import tokenize
from agentflow.parser import parse_tokens
from agentflow.semantics import SemanticModel, analyze
from agentflow.visualization import render_dot, render_mermaid

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"

SAMPLE = """
AGENT Researcher ROLE "Search";
AGENT Writer ROLE "Drafting";

TASK Collect WITH Researcher RETRY 2;
TASK Draft WITH Writer DEPENDS (Collect);
TASK Review WITH Writer DEPENDS (Collect, Draft);

EXECUTE WORKFLOW;
"""


def _model(source: str = SAMPLE) -> SemanticModel:
    lex_res = tokenize(source, filename="<graph>")
    assert lex_res.ok, lex_res.diagnostics
    parse_res = parse_tokens(lex_res.tokens, filename="<graph>")
    assert parse_res.ok, parse_res.diagnostics
    sem_res = analyze(parse_res.program)
    assert sem_res.ok, sem_res.diagnostics
    return sem_res.model


def test_mermaid_has_flowchart_header_and_title() -> None:
    text = render_mermaid(_model(), title="demo")
    assert text.startswith("---\ntitle: demo\n---\nflowchart TD")


def test_mermaid_contains_every_agent_and_task_node() -> None:
    text = render_mermaid(_model())
    for label in ("Researcher", "Writer", "Collect", "Draft", "Review"):
        assert label in text


def test_mermaid_draws_dependency_arrows() -> None:
    text = render_mermaid(_model())
    arrows = [line.strip() for line in text.splitlines() if "-->" in line]
    assert len(arrows) == 3
    assert any(line.startswith("tk1 -->") and line.endswith("tk2") for line in arrows)


def test_mermaid_marks_retry_tasks() -> None:
    text = render_mermaid(_model())
    assert "Collect [RETRY]" in text
    assert "Draft [" not in text


def test_mermaid_assigns_one_class_block_per_group() -> None:
    text = render_mermaid(_model())
    assert text.count("classDef agent") == 1
    assert text.count("classDef task") == 1


def test_dot_output_is_a_digraph_with_edges() -> None:
    text = render_dot(_model())
    assert text.startswith("digraph AgentFlow {")
    assert text.rstrip().endswith("}")
    assert text.count("->") == 6


def test_mermaid_survives_a_workflow_with_no_tasks() -> None:
    text = render_mermaid(_model("AGENT Solo;\n"))
    assert "flowchart TD" in text
    assert "Solo" in text
    assert "-->" not in text


@pytest.mark.parametrize("example", ["valid_full.awf", "run_basic.awf", "run_retry.awf"])
def test_graph_mode_renders_every_shipped_example(example: str, capsys: pytest.CaptureFixture[str]) -> None:
    code = cli_main(["--graph", str(EXAMPLES_DIR / example)])
    out = capsys.readouterr().out
    assert code == 0
    assert "flowchart TD" in out


def test_graph_mode_refuses_invalid_program(capsys: pytest.CaptureFixture[str]) -> None:
    fixture = REPO_ROOT / "tests" / "fixtures" / "invalid" / "13-dom-cyclic-dependency.awf"
    code = cli_main(["--graph", str(fixture)])
    captured = capsys.readouterr()
    assert code == 3
    assert "E-DOM-03" in captured.err
    assert "flowchart" not in captured.out
