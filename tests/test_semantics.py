"""Tests for AgentFlow semantic analyzer, DAG validator, CLI --check, and invalid fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentflow.cli import main as cli_main
from agentflow.lexer import tokenize
from agentflow.parser import parse_tokens
from agentflow.semantics import AnalysisResult, ValueType, analyze

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "invalid"
EXAMPLES_DIR = REPO_ROOT / "examples"


def _analyze_source(source: str, filename: str = "<test>") -> AnalysisResult:
    lex_res = tokenize(source, filename=filename)
    assert lex_res.ok, f"Unexpected lex errors: {lex_res.diagnostics}"
    parse_res = parse_tokens(lex_res.tokens, filename=filename)
    assert parse_res.ok, f"Unexpected parse errors: {parse_res.diagnostics}"
    return analyze(parse_res.program)


# ----------------------------------------------------------------------
# 1. All 18 Invalid Fixtures from INVALID_PROGRAMS.md (Loaded from Disk)
# ----------------------------------------------------------------------

STATIC_REJECT_FIXTURES: list[tuple[str, str, int]] = [
    ("01-lex-unexpected-char.awf", "E-LEX-01", 1),
    ("02-lex-unterminated-string.awf", "E-LEX-02", 1),
    ("03-syn-missing-semicolon.awf", "E-SYN-01", 2),
    ("04-syn-invalid-domain-task.awf", "E-SYN-04", 2),
    ("05-sem-type-mismatch.awf", "E-SEM-03", 3),
    ("06-sem-void-in-expr.awf", "E-SEM-03", 3),
    ("07-sem-missing-return.awf", "E-SEM-05", 3),
    ("08-sem-task-as-value.awf", "E-SEM-03", 3),
    ("11-dom-undefined-agent.awf", "E-DOM-01", 3),
    ("12-dom-status-string-arg.awf", "E-DOM-02", 3),
    ("13-dom-cyclic-dependency.awf", "E-DOM-03", 3),
    ("14-dom-non-global-decl.awf", "E-DOM-04", 3),
    ("15-dom-decl-after-run.awf", "E-DOM-04", 3),
]

RUNTIME_ONLY_FIXTURES: list[str] = [
    "09-run-div-by-zero.awf",
    "10-run-negative-repeat.awf",
    "16-dom-unsatisfied-dep.awf",
    "17-dom-hook-depth.awf",
    "18-dom-dynamic-negative-retry.awf",
]


def test_all_18_fixtures_exist_on_disk() -> None:
    on_disk = sorted(p.name for p in FIXTURES_DIR.glob("*.awf"))
    expected = sorted(
        [name for name, _, _ in STATIC_REJECT_FIXTURES] + RUNTIME_ONLY_FIXTURES
    )
    assert on_disk == expected
    assert (FIXTURES_DIR / "EXPECTED.md").is_file()


@pytest.mark.parametrize(
    ("filename", "expected_code", "expected_exit"),
    STATIC_REJECT_FIXTURES,
)
def test_static_invalid_fixture_rejected_by_check(
    filename: str,
    expected_code: str,
    expected_exit: int,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = FIXTURES_DIR / filename
    exit_code = cli_main(["--check", str(path)])
    captured = capsys.readouterr()

    assert exit_code == expected_exit
    assert f"[{expected_code}]" in captured.err
    assert "^" in captured.err


@pytest.mark.parametrize("filename", RUNTIME_ONLY_FIXTURES)
def test_runtime_only_fixture_passes_static_check(
    filename: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runtime-only error codes (E-RUN-*, E-DOM-05..07) MUST NOT be raised statically."""
    path = FIXTURES_DIR / filename
    exit_code = cli_main(["--check", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0, f"Expected 0 diagnostics for runtime fixture {filename}, stderr={captured.err}"
    assert captured.err == ""
    assert captured.out.startswith("OK:")


def test_cyclic_dependency_fixture_reports_exact_cycle_path() -> None:
    source = (FIXTURES_DIR / "13-dom-cyclic-dependency.awf").read_text(encoding="utf-8")
    res = _analyze_source(source, filename="13-dom-cyclic-dependency.awf")
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E-DOM-03"]
    assert "StepA -> StepB -> StepC -> StepA" in res.diagnostics[0].message


# ----------------------------------------------------------------------
# 2. Positive Tests (Valid Programs & Validated Symbol Model)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "example_name",
    ["valid_full.awf", "hello.awf", "parse_ok.awf"],
)
def test_valid_examples_pass_check_with_zero_diagnostics(
    example_name: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = EXAMPLES_DIR / example_name
    exit_code = cli_main(["--check", str(path)])
    captured = capsys.readouterr()

    assert exit_code == 0, f"Unexpected stderr for {example_name}:\n{captured.err}"
    assert captured.err == ""
    assert captured.out.startswith("OK:")


def test_valid_full_populates_complete_symbol_model() -> None:
    source = (EXAMPLES_DIR / "valid_full.awf").read_text(encoding="utf-8")
    res = _analyze_source(source, filename="valid_full.awf")
    assert res.ok

    model = res.model
    assert set(model.agents) == {"Researcher", "Analyst", "Writer", "Reviewer"}
    assert set(model.tasks) == {"CollectSources", "VerifyMetrics", "DraftReport", "FinalReview"}
    assert set(model.functions) == {"formatHeader", "isHighQuality", "logBanner"}
    assert model.functions["formatHeader"].return_type == ValueType.STRING
    assert model.functions["isHighQuality"].return_type == ValueType.BOOLEAN
    assert model.functions["logBanner"].return_type == ValueType.VOID
    assert model.dependencies["FinalReview"] == ("DraftReport", "VerifyMetrics")
    assert len(model.after_hooks) == 3


def test_positive_scoping_shadowing_recursion_and_dynamic_params() -> None:
    source = """
    LET x : NUMBER = 10;
    IF (TRUE) {
        LET x : STRING = "shadowed";
        PRINT(x);
    }
    PRINT(x + 5);

    FUNCTION fact(n : NUMBER) {
        IF (n <= 1) {
            RETURN 1;
        } ELSE {
            RETURN n * fact(n - 1);
        }
    }

    FUNCTION identity(v) {
        RETURN v;
    }

    LET f : NUMBER = fact(5);
    LET d = identity("ok");
    PRINT(f);
    PRINT(d);
    """
    res = _analyze_source(source)
    assert res.ok
    assert res.model.functions["fact"].return_type == ValueType.NUMBER
    assert res.model.functions["identity"].return_type == ValueType.DYNAMIC


# ----------------------------------------------------------------------
# 3. Static Rules Not Covered by the 18 Fixtures
# ----------------------------------------------------------------------


def test_e_sem_01_undefined_variable_and_function() -> None:
    source = """
    PRINT(missingVar);
    SET ghost = 1;
    unknownFunc(42);
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-SEM-01", "E-SEM-01", "E-SEM-01"]


def test_e_sem_02_duplicate_and_shadowing_domain_or_builtin() -> None:
    source = """
    AGENT Worker;
    TASK Job WITH Worker;
    LET x : NUMBER = 1;
    LET x : NUMBER = 2;
    LET Worker : NUMBER = 3;
    FUNCTION STATUS(a : NUMBER) { RETURN a; }
    FUNCTION f(Job : NUMBER) {
        LET STATUS : NUMBER = 1;
        RETURN 1;
    }
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == [
        "E-SEM-02",
        "E-SEM-02",
        "E-SEM-02",
        "E-SEM-02",
        "E-SEM-02",
    ]


def test_e_sem_03_operators_control_flow_and_agent_value() -> None:
    source = """
    AGENT Bot;
    LET a = "hi" + 1;
    LET b = NOT 5;
    IF (123) { PRINT("no"); }
    WHILE ("yes") { PRINT("no"); }
    REPEAT (TRUE) { PRINT("no"); }
    LET c = Bot;
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == [
        "E-SEM-03",
        "E-SEM-03",
        "E-SEM-03",
        "E-SEM-03",
        "E-SEM-03",
        "E-SEM-03",
    ]


def test_e_sem_03_inconsistent_return_types_and_void_print() -> None:
    source = """
    FUNCTION mixed(flag : BOOLEAN) {
        IF (flag) {
            RETURN 1;
        } ELSE {
            RETURN "one";
        }
    }
    FUNCTION noop() {
        PRINT("hi");
    }
    PRINT(noop());
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-SEM-03", "E-SEM-03"]


def test_e_sem_03_non_number_in_retry_and_fail_times() -> None:
    source = """
    AGENT Worker;
    TASK T1 WITH Worker RETRY "two" SIMULATE FAIL_TIMES(TRUE);
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-SEM-03", "E-SEM-03"]


def test_e_sem_04_call_non_function_and_wrong_arity() -> None:
    source = """
    AGENT Worker;
    TASK T1 WITH Worker;
    LET n : NUMBER = 5;
    FUNCTION add(a : NUMBER, b : NUMBER) { RETURN a + b; }

    n(1);
    add(1);
    PRINT(STATUS(T1, T1));
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-SEM-04", "E-SEM-04", "E-SEM-04"]


def test_e_sem_05_top_level_return_and_mixed_bare_valued_return() -> None:
    source = """
    RETURN 1;
    FUNCTION badMix(flag : BOOLEAN) {
        IF (flag) {
            RETURN;
        } ELSE {
            RETURN 42;
        }
    }
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-SEM-05", "E-SEM-05"]


def test_e_dom_01_agent_declared_after_task() -> None:
    source = """
    TASK EarlyTask WITH LateAgent;
    AGENT LateAgent;
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-DOM-01"]


def test_e_dom_02_undefined_task_in_depends_after_run_and_builtin() -> None:
    source = """
    AGENT Worker;
    TASK A WITH Worker;
    DEPENDS A ON Ghost;
    AFTER Missing SUCCESS { PRINT("x"); }
    RUN Nobody;
    PRINT(SUCCEEDED(UnknownTask));
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == [
        "E-DOM-02",
        "E-DOM-02",
        "E-DOM-02",
        "E-DOM-02",
    ]


def test_e_dom_03_self_dependency_cycle() -> None:
    source = """
    AGENT Worker;
    TASK LoopTask WITH Worker;
    DEPENDS LoopTask ON LoopTask;
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-DOM-03"]
    assert "LoopTask -> LoopTask" in res.diagnostics[0].message


def test_e_dom_04_duplicate_clauses_and_const_invalid_retry_fail_times() -> None:
    source = """
    AGENT Worker;
    TASK T1 WITH Worker RETRY -1 RETRY 2 SIMULATE FAIL_TIMES(1.5) SIMULATE SUCCESS;
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == [
        "E-DOM-04",
        "E-DOM-04",
        "E-DOM-04",
        "E-DOM-04",
    ]


def test_e_dom_04_decl_after_execute_workflow() -> None:
    source = """
    AGENT Worker;
    TASK T1 WITH Worker;
    EXECUTE WORKFLOW;
    TASK T2 WITH Worker;
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-DOM-04"]


def test_forward_call_to_hoisted_void_function_rejected() -> None:
    source = """
    LET x = laterVoid();
    FUNCTION laterVoid() {
        PRINT("side effect only");
    }
    """
    res = _analyze_source(source)
    assert [d.code for d in res.diagnostics] == ["E-SEM-03"]
