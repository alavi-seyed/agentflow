"""End-to-end and unit tests for the AgentFlow tree-walking interpreter and workflow engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentflow.cli import main as cli_main
from agentflow.lexer import tokenize
from agentflow.parser import parse_tokens
from agentflow.runtime import ExecutionResult, execute, format_trace
from agentflow.semantics import analyze

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "invalid"


def _run_source(source: str, filename: str = "<test>") -> ExecutionResult:
    lex_res = tokenize(source, filename=filename)
    assert lex_res.ok, f"Lex errors: {lex_res.diagnostics}"
    parse_res = parse_tokens(lex_res.tokens, filename=filename)
    assert parse_res.ok, f"Parse errors: {parse_res.diagnostics}"
    sem_res = analyze(parse_res.program)
    assert sem_res.ok, f"Semantic errors: {sem_res.diagnostics}"
    return execute(parse_res.program)


# ----------------------------------------------------------------------
# 1. End-to-End Example Programs (Loaded from Disk)
# ----------------------------------------------------------------------


def test_run_basic_example(capsys: pytest.CaptureFixture[str]) -> None:
    path = EXAMPLES_DIR / "run_basic.awf"
    exit_code = cli_main(["--run", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    assert lines[:4] == ["25", "SUCCESS", "TRUE", "1"]
    assert "[Workflow Summary] status=SUCCESS" in lines[-1]


def test_run_retry_example_two_failures_then_success(capsys: pytest.CaptureFixture[str]) -> None:
    path = EXAMPLES_DIR / "run_retry.awf"
    exit_code = cli_main(["--run", "--trace", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "SUCCESS\n3\nTRUE\n" in captured.out
    assert captured.out.count("TASK_RETRY:") == 2
    assert "TASK_SUCCESS: task=FetchData attempt=3/4" in captured.out
    assert "[Workflow Summary] status=SUCCESS" in captured.out


def test_run_after_hooks_example_fires_both_outcomes(capsys: pytest.CaptureFixture[str]) -> None:
    path = EXAMPLES_DIR / "run_after_hooks.awf"
    exit_code = cli_main(["--run", "--trace", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "SUCCESS hook fired for StepOk" in captured.out
    assert "FAILURE hook fired for StepFail" in captured.out
    assert "HOOK_ENTER: after=StepOk outcome=SUCCESS" in captured.out
    assert "HOOK_ENTER: after=StepFail outcome=FAILURE" in captured.out
    assert "[Workflow Summary] status=FAILED" in captured.out


def test_runtime_error_example_exits_4(capsys: pytest.CaptureFixture[str]) -> None:
    path = EXAMPLES_DIR / "runtime_error.awf"
    exit_code = cli_main(["--run", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 4
    assert "[E-RUN-01]" in captured.err
    assert "^" in captured.err


def test_valid_full_example_runs_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    path = EXAMPLES_DIR / "valid_full.awf"
    exit_code = cli_main(["--run", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    assert "[AgentFlow] Sources collected" in captured.out
    assert "[AgentFlow] Pipeline approved" in captured.out
    assert "Quality gate passed" in captured.out


# ----------------------------------------------------------------------
# 2. All Five Runtime-Only Invalid Fixtures (Exit Code 4 in --run)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected_code"),
    [
        ("09-run-div-by-zero.awf", "E-RUN-01"),
        ("10-run-negative-repeat.awf", "E-RUN-03"),
        ("16-dom-unsatisfied-dep.awf", "E-DOM-05"),
        ("17-dom-hook-depth.awf", "E-DOM-06"),
        ("18-dom-dynamic-negative-retry.awf", "E-DOM-07"),
    ],
)
def test_runtime_only_fixture_fails_with_expected_code_in_run_mode(
    filename: str,
    expected_code: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = FIXTURES_DIR / filename
    exit_code = cli_main(["--run", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 4
    assert f"[{expected_code}]" in captured.err
    assert "^" in captured.err


# ----------------------------------------------------------------------
# 3. Runtime Error Codes Coverage (E-RUN-01..04, E-DOM-05..07)
# ----------------------------------------------------------------------


def test_e_run_01_modulo_by_zero() -> None:
    res = _run_source("LET x : NUMBER = 10 % (2 - 2);")
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-RUN-01"]


def test_e_run_02_dynamic_parameter_type_error() -> None:
    source = """
    FUNCTION addOne(x) {
        RETURN x + 1;
    }
    PRINT(addOne("oops"));
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-RUN-02"]


def test_e_run_03_non_integer_repeat_count() -> None:
    source = """
    LET n : NUMBER = 2.5;
    REPEAT (n) {
        PRINT("bad");
    }
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-RUN-03"]


def test_e_run_04_while_step_limit() -> None:
    source = """
    LET i : NUMBER = 0;
    WHILE (TRUE) {
        SET i = i + 1;
    }
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-RUN-04"]


def test_e_run_04_recursion_depth_limit() -> None:
    source = """
    FUNCTION recurse(n : NUMBER) {
        RETURN recurse(n + 1);
    }
    PRINT(recurse(0));
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-RUN-04"]


def test_e_dom_05_unsatisfied_dependency() -> None:
    source = """
    AGENT W;
    TASK A WITH W;
    TASK B WITH W DEPENDS (A);
    RUN B;
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-DOM-05"]


def test_e_dom_06_hook_depth_exceeded() -> None:
    source = """
    AGENT W;
    TASK Ping WITH W;
    TASK Pong WITH W;
    AFTER Ping SUCCESS { RUN Pong; }
    AFTER Pong SUCCESS { RUN Ping; }
    RUN Ping;
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-DOM-06"]


def test_e_dom_07_dynamic_non_integer_fail_times() -> None:
    source = """
    FUNCTION frac() { RETURN 1.5; }
    LET f : NUMBER = frac();
    AGENT W;
    TASK T WITH W SIMULATE FAIL_TIMES(f);
    RUN T;
    """
    res = _run_source(source)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-DOM-07"]


# ----------------------------------------------------------------------
# 4. Semantics & Determinism Tests
# ----------------------------------------------------------------------


def test_determinism_identical_trace_and_output_across_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = EXAMPLES_DIR / "run_retry.awf"
    exit1 = cli_main(["--run", "--trace", str(path)])
    out1 = capsys.readouterr().out
    exit2 = cli_main(["--run", "--trace", str(path)])
    out2 = capsys.readouterr().out

    assert exit1 == 0
    assert exit2 == 0
    assert out1 == out2


def test_retry_value_is_frozen_at_task_registration() -> None:
    source = """
    LET r : NUMBER = 2;
    AGENT W;
    TASK T WITH W RETRY r SIMULATE FAIL_TIMES(2);
    SET r = 0;
    RUN T;
    PRINT(STATUS(T));
    PRINT(ATTEMPTS(T));
    """
    res = _run_source(source)
    assert res.ok
    assert res.outputs == ("SUCCESS", "3")


def test_execute_workflow_skips_dependents_of_failed_task_and_runs_independent() -> None:
    source = """
    AGENT W;
    TASK FailRoot WITH W SIMULATE FAILURE;
    TASK BlockedChild WITH W DEPENDS (FailRoot) SIMULATE SUCCESS;
    TASK Independent WITH W SIMULATE SUCCESS;
    EXECUTE WORKFLOW;
    PRINT(STATUS(FailRoot));
    PRINT(STATUS(BlockedChild));
    PRINT(STATUS(Independent));
    """
    res = _run_source(source)
    assert res.ok
    assert res.workflow_status == "FAILED"
    assert res.outputs == ("FAILED", "PENDING", "SUCCESS")
    assert "TASK_SKIPPED" in format_trace(res.trace)


def test_base_language_scoping_recursion_void_and_short_circuit() -> None:
    source = """
    LET x : NUMBER = 10;
    IF (TRUE) {
        LET x : NUMBER = 99;
        PRINT(x);
    }
    PRINT(x);

    FUNCTION fact(n : NUMBER) {
        IF (n <= 1) {
            RETURN 1;
        } ELSE {
            RETURN n * fact(n - 1);
        }
    }
    FUNCTION greet(name : STRING) {
        PRINT("Hello, " + name);
    }
    greet("AgentFlow");
    PRINT(fact(5));

    // Short-circuit prevents division by zero on right side
    LET safe : BOOLEAN = FALSE AND (1 / 0 == 1);
    PRINT(safe);
    """
    res = _run_source(source)
    assert res.ok
    assert res.outputs == ("99", "10", "Hello, AgentFlow", "120", "FALSE")
