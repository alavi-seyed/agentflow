"""Unit and CLI tests for the AgentFlow AST and Recursive Descent Parser."""

from __future__ import annotations

from pathlib import Path

from agentflow.ast import (
    AfterStmt,
    AgentDecl,
    AssignmentStmt,
    BinaryExpr,
    CallExpr,
    DependsClause,
    DependsStmt,
    ExecuteWorkflowStmt,
    Expr,
    ExprStmt,
    FunctionDecl,
    GroupingExpr,
    IdentifierExpr,
    IfStmt,
    LiteralExpr,
    PrintStmt,
    RepeatStmt,
    RetryClause,
    ReturnStmt,
    RunStmt,
    SimulateClause,
    SimulateFailTimesSpec,
    SimulateOutcomeSpec,
    TaskDecl,
    UnaryExpr,
    VariableDecl,
    WhileStmt,
)
from agentflow.cli import main as cli_main
from agentflow.diagnostics import Severity, render_diagnostic
from agentflow.lexer import tokenize
from agentflow.parser import ParseResult, parse_tokens

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_source(source: str, filename: str = "test.awf") -> ParseResult:
    lex = tokenize(source, filename=filename)
    assert lex.ok, f"Unexpected lexical errors: {lex.diagnostics}"
    return parse_tokens(lex.tokens, filename=filename)


def _parse_single_expr(expr_source: str) -> Expr:
    res = _parse_source(f"LET _x = {expr_source};")
    assert res.ok, f"Unexpected syntax errors: {res.diagnostics}"
    decl = res.program.declarations[0]
    assert isinstance(decl, VariableDecl)
    return decl.initializer


def test_function_decl_statement() -> None:
    res = _parse_source(
        "FUNCTION add(a : NUMBER, b) { RETURN a + b; }"
    )
    assert res.ok
    fn = res.program.declarations[0]
    assert isinstance(fn, FunctionDecl)
    assert fn.name == "add"
    assert len(fn.parameters) == 2
    assert fn.parameters[0].name == "a"
    assert fn.parameters[0].type_name == "NUMBER"
    assert fn.parameters[1].name == "b"
    assert fn.parameters[1].type_name is None
    assert len(fn.body.statements) == 1
    assert isinstance(fn.body.statements[0], ReturnStmt)


def test_variable_decl_statement() -> None:
    res = _parse_source('LET count : NUMBER = 10; LET msg = "ok";')
    assert res.ok
    d0, d1 = res.program.declarations
    assert isinstance(d0, VariableDecl)
    assert d0.name == "count"
    assert d0.type_name == "NUMBER"
    assert isinstance(d0.initializer, LiteralExpr)
    assert d0.initializer.value == 10
    assert isinstance(d1, VariableDecl)
    assert d1.name == "msg"
    assert d1.type_name is None


def test_assignment_statement() -> None:
    res = _parse_source("SET count = 42;")
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, AssignmentStmt)
    assert stmt.name == "count"
    assert isinstance(stmt.value, LiteralExpr)
    assert stmt.value.value == 42


def test_if_else_statement() -> None:
    res = _parse_source(
        'IF (TRUE) { PRINT("yes"); } ELSE { PRINT("no"); }'
    )
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, IfStmt)
    assert len(stmt.then_branch.statements) == 1
    assert stmt.else_branch is not None
    assert len(stmt.else_branch.statements) == 1


def test_while_statement() -> None:
    res = _parse_source("WHILE (x < 5) { SET x = x + 1; }")
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, WhileStmt)
    assert isinstance(stmt.condition, BinaryExpr)
    assert len(stmt.body.statements) == 1


def test_repeat_statement() -> None:
    res = _parse_source('REPEAT (3) { PRINT("hi"); }')
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, RepeatStmt)
    assert isinstance(stmt.count, LiteralExpr)
    assert stmt.count.value == 3


def test_print_statement() -> None:
    res = _parse_source('PRINT("hello");')
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, PrintStmt)
    assert isinstance(stmt.expression, LiteralExpr)
    assert stmt.expression.value == "hello"


def test_return_statement_bare_and_valued() -> None:
    res = _parse_source("RETURN; RETURN 99;")
    assert res.ok
    r0, r1 = res.program.declarations
    assert isinstance(r0, ReturnStmt)
    assert r0.value is None
    assert isinstance(r1, ReturnStmt)
    assert isinstance(r1.value, LiteralExpr)
    assert r1.value.value == 99


def test_expression_statement_function_call() -> None:
    res = _parse_source('notify("done", 1);')
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, ExprStmt)
    assert isinstance(stmt.call, CallExpr)
    assert stmt.call.callee == "notify"
    assert len(stmt.call.arguments) == 2


def test_domain_agent_decl() -> None:
    res = _parse_source('AGENT Researcher ROLE "Search"; AGENT Writer;')
    assert res.ok
    a0, a1 = res.program.declarations
    assert isinstance(a0, AgentDecl)
    assert a0.name == "Researcher"
    assert a0.role == "Search"
    assert isinstance(a1, AgentDecl)
    assert a1.name == "Writer"
    assert a1.role is None


def test_domain_task_decl_with_all_clauses() -> None:
    res = _parse_source(
        "TASK Fetch WITH Bot DEPENDS (Init, Auth) RETRY 2 SIMULATE FAIL_TIMES(1);"
        "TASK Backup WITH Bot SIMULATE FAILURE;"
    )
    assert res.ok
    t0, t1 = res.program.declarations
    assert isinstance(t0, TaskDecl)
    assert t0.name == "Fetch"
    assert t0.agent_name == "Bot"
    assert len(t0.clauses) == 3
    assert isinstance(t0.clauses[0], DependsClause)
    assert t0.clauses[0].dependencies == ("Init", "Auth")
    assert isinstance(t0.clauses[1], RetryClause)
    assert isinstance(t0.clauses[2], SimulateClause)
    assert isinstance(t0.clauses[2].spec, SimulateFailTimesSpec)
    assert isinstance(t1, TaskDecl)
    assert isinstance(t1.clauses[0], SimulateClause)
    assert isinstance(t1.clauses[0].spec, SimulateOutcomeSpec)
    assert t1.clauses[0].spec.outcome == "FAILURE"


def test_domain_depends_statement() -> None:
    res = _parse_source("DEPENDS Report ON Search, Verify;")
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, DependsStmt)
    assert stmt.task_name == "Report"
    assert stmt.dependencies == ("Search", "Verify")


def test_domain_after_statement() -> None:
    res = _parse_source("AFTER Search FAILURE { RUN Fallback; }")
    assert res.ok
    stmt = res.program.declarations[0]
    assert isinstance(stmt, AfterStmt)
    assert stmt.task_name == "Search"
    assert stmt.outcome == "FAILURE"
    assert len(stmt.body.statements) == 1
    assert isinstance(stmt.body.statements[0], RunStmt)


def test_domain_run_and_execute_workflow() -> None:
    res = _parse_source("RUN Search; EXECUTE WORKFLOW;")
    assert res.ok
    s0, s1 = res.program.declarations
    assert isinstance(s0, RunStmt)
    assert s0.task_name == "Search"
    assert isinstance(s1, ExecuteWorkflowStmt)


def test_logical_or_and_operators() -> None:
    expr = _parse_single_expr("a OR b AND c")
    assert isinstance(expr, BinaryExpr)
    assert expr.operator == "OR"
    assert isinstance(expr.left, IdentifierExpr)
    assert isinstance(expr.right, BinaryExpr)
    assert expr.right.operator == "AND"


def test_equality_and_comparison_operators() -> None:
    expr = _parse_single_expr("1 < 2 == 3 >= 2")
    assert isinstance(expr, BinaryExpr)
    assert expr.operator == "=="
    assert isinstance(expr.left, BinaryExpr)
    assert expr.left.operator == "<"
    assert isinstance(expr.right, BinaryExpr)
    assert expr.right.operator == ">="


def test_additive_and_multiplicative_precedence() -> None:
    expr = _parse_single_expr("1 + 2 * 3 - 4 / 2 % 2")
    assert isinstance(expr, BinaryExpr)
    assert expr.operator == "-"
    assert isinstance(expr.left, BinaryExpr)
    assert expr.left.operator == "+"
    assert isinstance(expr.left.right, BinaryExpr)
    assert expr.left.right.operator == "*"
    assert isinstance(expr.right, BinaryExpr)
    assert expr.right.operator == "%"
    assert isinstance(expr.right.left, BinaryExpr)
    assert expr.right.left.operator == "/"


def test_left_associativity_subtraction_and_division() -> None:
    sub = _parse_single_expr("10 - 3 - 2")
    assert isinstance(sub, BinaryExpr)
    assert sub.operator == "-"
    assert isinstance(sub.left, BinaryExpr)
    assert sub.left.operator == "-"
    assert isinstance(sub.right, LiteralExpr)
    assert sub.right.value == 2

    div = _parse_single_expr("20 / 4 / 2")
    assert isinstance(div, BinaryExpr)
    assert div.operator == "/"
    assert isinstance(div.left, BinaryExpr)
    assert div.left.operator == "/"


def test_unary_right_associativity_and_grouping() -> None:
    expr = _parse_single_expr("NOT NOT (-(1 + 2))")
    assert isinstance(expr, UnaryExpr)
    assert expr.operator == "NOT"
    assert isinstance(expr.operand, UnaryExpr)
    assert expr.operand.operator == "NOT"
    assert isinstance(expr.operand.operand, GroupingExpr)
    inner = expr.operand.operand.expression
    assert isinstance(inner, UnaryExpr)
    assert inner.operator == "-"
    assert isinstance(inner.operand, GroupingExpr)


def test_error_e_syn_01_missing_delimiter() -> None:
    source = "LET x = 10\nPRINT(x);"
    res = _parse_source(source, "s1.awf")
    assert not res.ok
    assert res.diagnostics[0].code == "E-SYN-01"
    assert res.diagnostics[0].severity == Severity.ERROR
    assert res.diagnostics[0].span.line == 2
    rendered = render_diagnostic(res.diagnostics[0], source)
    assert "[E-SYN-01]" in rendered


def test_error_e_syn_02_invalid_expression() -> None:
    source = "LET x = 5 + ;"
    res = _parse_source(source, "s2.awf")
    assert not res.ok
    assert res.diagnostics[0].code == "E-SYN-02"
    assert res.diagnostics[0].span.line == 1
    assert res.diagnostics[0].span.column == 13


def test_error_e_syn_03_invalid_statement() -> None:
    source = "SET = 10;\nAGENT OkBot;"
    res = _parse_source(source, "s3.awf")
    assert not res.ok
    assert res.diagnostics[0].code == "E-SYN-03"
    assert len(res.program.declarations) == 1
    assert isinstance(res.program.declarations[0], AgentDecl)


def test_error_e_syn_04_invalid_domain_syntax() -> None:
    source = "AGENT Researcher;\nTASK Search Researcher;"
    res = _parse_source(source, "s4.awf")
    assert not res.ok
    assert res.diagnostics[0].code == "E-SYN-04"
    assert res.diagnostics[0].span.line == 2
    assert res.diagnostics[0].span.column == 13


def test_end_to_end_parse_ok_fixture() -> None:
    fixture = PROJECT_ROOT / "examples" / "parse_ok.awf"
    source = fixture.read_text(encoding="utf-8")
    res = _parse_source(source, str(fixture))
    assert res.ok
    assert len(res.diagnostics) == 0
    assert len(res.program.declarations) == 12
    assert cli_main(["--ast", str(fixture)]) == 0


def test_end_to_end_syntax_error_fixture_cli() -> None:
    fixture = PROJECT_ROOT / "examples" / "syntax_error.awf"
    assert cli_main(["--ast", str(fixture)]) == 2
