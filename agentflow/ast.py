"""Immutable Abstract Syntax Tree (AST) nodes for AgentFlow (.awf)."""

from __future__ import annotations

from dataclasses import dataclass

from agentflow.diagnostics import SourceSpan
from agentflow.tokens import LiteralValue


# ----------------------------------------------------------------------
# Expressions
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class LiteralExpr:
    """NUMBER, STRING, or BOOLEAN literal expression."""

    value: LiteralValue
    span: SourceSpan


@dataclass(frozen=True)
class IdentifierExpr:
    """Variable or contextual Task identifier reference."""

    name: str
    span: SourceSpan


@dataclass(frozen=True)
class GroupingExpr:
    """Parenthesized expression: '(' expression ')'."""

    expression: Expr
    span: SourceSpan


@dataclass(frozen=True)
class UnaryExpr:
    """Unary operator expression: ('NOT' | '-') unary."""

    operator: str
    operand: Expr
    span: SourceSpan


@dataclass(frozen=True)
class BinaryExpr:
    """Binary operator expression (arithmetic, comparison, equality, logical)."""

    left: Expr
    operator: str
    right: Expr
    span: SourceSpan


@dataclass(frozen=True)
class CallExpr:
    """Function call expression: IDENTIFIER '(' arguments? ')'."""

    callee: str
    arguments: tuple[Expr, ...]
    span: SourceSpan


Expr = (
    LiteralExpr
    | IdentifierExpr
    | GroupingExpr
    | UnaryExpr
    | BinaryExpr
    | CallExpr
)


# ----------------------------------------------------------------------
# Blocks & Declarations (Base Grammar)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Parameter:
    """Function parameter: IDENTIFIER (':' type)?."""

    name: str
    type_name: str | None
    span: SourceSpan


@dataclass(frozen=True)
class Block:
    """Braced statement sequence: '{' statement* '}'."""

    statements: tuple[Stmt, ...]
    span: SourceSpan


@dataclass(frozen=True)
class FunctionDecl:
    """Function declaration: 'FUNCTION' IDENTIFIER '(' parameters? ')' block."""

    name: str
    parameters: tuple[Parameter, ...]
    body: Block
    span: SourceSpan


# ----------------------------------------------------------------------
# Base Statements
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class VariableDecl:
    """Variable declaration: 'LET' IDENTIFIER (':' type)? '=' expression ';'."""

    name: str
    type_name: str | None
    initializer: Expr
    span: SourceSpan


@dataclass(frozen=True)
class AssignmentStmt:
    """Variable assignment: 'SET' IDENTIFIER '=' expression ';'."""

    name: str
    value: Expr
    span: SourceSpan


@dataclass(frozen=True)
class IfStmt:
    """Conditional statement: 'IF' '(' expression ')' block ('ELSE' block)?."""

    condition: Expr
    then_branch: Block
    else_branch: Block | None
    span: SourceSpan


@dataclass(frozen=True)
class WhileStmt:
    """While loop: 'WHILE' '(' expression ')' block."""

    condition: Expr
    body: Block
    span: SourceSpan


@dataclass(frozen=True)
class RepeatStmt:
    """Count-controlled loop: 'REPEAT' '(' expression ')' block."""

    count: Expr
    body: Block
    span: SourceSpan


@dataclass(frozen=True)
class PrintStmt:
    """Print statement: 'PRINT' '(' expression ')' ';'."""

    expression: Expr
    span: SourceSpan


@dataclass(frozen=True)
class ReturnStmt:
    """Return statement: 'RETURN' expression? ';'."""

    value: Expr | None
    span: SourceSpan


@dataclass(frozen=True)
class ExprStmt:
    """Expression statement: function_call ';'."""

    call: CallExpr
    span: SourceSpan


# ----------------------------------------------------------------------
# Domain Statements & Clauses (AgentFlow)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class DependsClause:
    """Inline task dependency clause: 'DEPENDS' '(' identifier_list ')'."""

    dependencies: tuple[str, ...]
    span: SourceSpan


@dataclass(frozen=True)
class RetryClause:
    """Task retry policy clause: 'RETRY' expression."""

    count: Expr
    span: SourceSpan


@dataclass(frozen=True)
class SimulateOutcomeSpec:
    """Deterministic simulation outcome: 'SUCCESS' | 'FAILURE'."""

    outcome: str
    span: SourceSpan


@dataclass(frozen=True)
class SimulateFailTimesSpec:
    """Deterministic simulation spec: 'FAIL_TIMES' '(' expression ')'."""

    times: Expr
    span: SourceSpan


SimulateSpec = SimulateOutcomeSpec | SimulateFailTimesSpec


@dataclass(frozen=True)
class SimulateClause:
    """Task simulation clause: 'SIMULATE' simulate_spec."""

    spec: SimulateSpec
    span: SourceSpan


TaskClause = DependsClause | RetryClause | SimulateClause


@dataclass(frozen=True)
class AgentDecl:
    """Agent declaration: 'AGENT' IDENTIFIER ('ROLE' STRING_LITERAL)? ';'."""

    name: str
    role: str | None
    span: SourceSpan


@dataclass(frozen=True)
class TaskDecl:
    """Task declaration: 'TASK' IDENTIFIER 'WITH' IDENTIFIER task_clause* ';'."""

    name: str
    agent_name: str
    clauses: tuple[TaskClause, ...]
    span: SourceSpan


@dataclass(frozen=True)
class DependsStmt:
    """Standalone dependency: 'DEPENDS' IDENTIFIER 'ON' identifier_list ';'."""

    task_name: str
    dependencies: tuple[str, ...]
    span: SourceSpan


@dataclass(frozen=True)
class AfterStmt:
    """Event hook: 'AFTER' IDENTIFIER ('SUCCESS' | 'FAILURE') block."""

    task_name: str
    outcome: str
    body: Block
    span: SourceSpan


@dataclass(frozen=True)
class RunStmt:
    """Imperative task execution: 'RUN' IDENTIFIER ';'."""

    task_name: str
    span: SourceSpan


@dataclass(frozen=True)
class ExecuteWorkflowStmt:
    """Declarative DAG execution: 'EXECUTE' 'WORKFLOW' ';'."""

    span: SourceSpan


DomainStmt = (
    AgentDecl
    | TaskDecl
    | DependsStmt
    | AfterStmt
    | RunStmt
    | ExecuteWorkflowStmt
)

Stmt = (
    VariableDecl
    | AssignmentStmt
    | IfStmt
    | WhileStmt
    | RepeatStmt
    | PrintStmt
    | ReturnStmt
    | ExprStmt
    | DomainStmt
)

Decl = FunctionDecl | Stmt


@dataclass(frozen=True)
class Program:
    """Root AST node: declaration* EOF."""

    declarations: tuple[Decl, ...]
    span: SourceSpan


# ----------------------------------------------------------------------
# Structural AST Pretty-Printer (for CLI `--ast` inspection)
# ----------------------------------------------------------------------


def format_ast(program: Program) -> str:
    """Format a Program AST as a readable indented tree."""
    lines: list[str] = []
    _format_node(program, 0, lines)
    return "\n".join(lines)


def _format_node(node: object, indent: int, out: list[str]) -> None:
    pad = "  " * indent
    match node:
        case Program(declarations=decls, span=sp):
            out.append(f"{pad}Program ({sp.line}:{sp.column})")
            for decl in decls:
                _format_node(decl, indent + 1, out)
        case FunctionDecl(name=name, parameters=params, body=body, span=sp):
            param_str = ", ".join(
                f"{p.name}: {p.type_name}" if p.type_name else p.name for p in params
            )
            out.append(f"{pad}FunctionDecl {name}({param_str}) ({sp.line}:{sp.column})")
            _format_node(body, indent + 1, out)
        case Block(statements=stmts, span=sp):
            out.append(f"{pad}Block ({sp.line}:{sp.column})")
            for stmt in stmts:
                _format_node(stmt, indent + 1, out)
        case VariableDecl(name=name, type_name=tname, initializer=init, span=sp):
            t_suffix = f": {tname}" if tname else ""
            out.append(f"{pad}VariableDecl {name}{t_suffix} ({sp.line}:{sp.column})")
            _format_node(init, indent + 1, out)
        case AssignmentStmt(name=name, value=val, span=sp):
            out.append(f"{pad}AssignmentStmt {name} ({sp.line}:{sp.column})")
            _format_node(val, indent + 1, out)
        case IfStmt(condition=cond, then_branch=then_b, else_branch=else_b, span=sp):
            out.append(f"{pad}IfStmt ({sp.line}:{sp.column})")
            _format_node(cond, indent + 1, out)
            _format_node(then_b, indent + 1, out)
            if else_b is not None:
                out.append(f"{pad}  Else")
                _format_node(else_b, indent + 2, out)
        case WhileStmt(condition=cond, body=body, span=sp):
            out.append(f"{pad}WhileStmt ({sp.line}:{sp.column})")
            _format_node(cond, indent + 1, out)
            _format_node(body, indent + 1, out)
        case RepeatStmt(count=count, body=body, span=sp):
            out.append(f"{pad}RepeatStmt ({sp.line}:{sp.column})")
            _format_node(count, indent + 1, out)
            _format_node(body, indent + 1, out)
        case PrintStmt(expression=expr, span=sp):
            out.append(f"{pad}PrintStmt ({sp.line}:{sp.column})")
            _format_node(expr, indent + 1, out)
        case ReturnStmt(value=val, span=sp):
            out.append(f"{pad}ReturnStmt ({sp.line}:{sp.column})")
            if val is not None:
                _format_node(val, indent + 1, out)
        case ExprStmt(call=call, span=sp):
            out.append(f"{pad}ExprStmt ({sp.line}:{sp.column})")
            _format_node(call, indent + 1, out)
        case AgentDecl(name=name, role=role, span=sp):
            role_part = f" ROLE {role!r}" if role is not None else ""
            out.append(f"{pad}AgentDecl {name}{role_part} ({sp.line}:{sp.column})")
        case TaskDecl(name=name, agent_name=agent, clauses=clauses, span=sp):
            out.append(f"{pad}TaskDecl {name} WITH {agent} ({sp.line}:{sp.column})")
            for clause in clauses:
                _format_node(clause, indent + 1, out)
        case DependsClause(dependencies=deps, span=sp):
            out.append(
                f"{pad}DependsClause ({', '.join(deps)}) ({sp.line}:{sp.column})"
            )
        case RetryClause(count=count, span=sp):
            out.append(f"{pad}RetryClause ({sp.line}:{sp.column})")
            _format_node(count, indent + 1, out)
        case SimulateClause(spec=spec, span=sp):
            out.append(f"{pad}SimulateClause ({sp.line}:{sp.column})")
            _format_node(spec, indent + 1, out)
        case SimulateOutcomeSpec(outcome=outcome, span=sp):
            out.append(f"{pad}SimulateOutcome {outcome} ({sp.line}:{sp.column})")
        case SimulateFailTimesSpec(times=times, span=sp):
            out.append(f"{pad}SimulateFailTimes ({sp.line}:{sp.column})")
            _format_node(times, indent + 1, out)
        case DependsStmt(task_name=task, dependencies=deps, span=sp):
            out.append(
                f"{pad}DependsStmt {task} ON ({', '.join(deps)}) ({sp.line}:{sp.column})"
            )
        case AfterStmt(task_name=task, outcome=outcome, body=body, span=sp):
            out.append(f"{pad}AfterStmt {task} {outcome} ({sp.line}:{sp.column})")
            _format_node(body, indent + 1, out)
        case RunStmt(task_name=task, span=sp):
            out.append(f"{pad}RunStmt {task} ({sp.line}:{sp.column})")
        case ExecuteWorkflowStmt(span=sp):
            out.append(f"{pad}ExecuteWorkflowStmt ({sp.line}:{sp.column})")
        case BinaryExpr(left=left, operator=op, right=right, span=sp):
            out.append(f"{pad}BinaryExpr '{op}' ({sp.line}:{sp.column})")
            _format_node(left, indent + 1, out)
            _format_node(right, indent + 1, out)
        case UnaryExpr(operator=op, operand=operand, span=sp):
            out.append(f"{pad}UnaryExpr '{op}' ({sp.line}:{sp.column})")
            _format_node(operand, indent + 1, out)
        case GroupingExpr(expression=expr, span=sp):
            out.append(f"{pad}GroupingExpr ({sp.line}:{sp.column})")
            _format_node(expr, indent + 1, out)
        case CallExpr(callee=callee, arguments=args, span=sp):
            out.append(f"{pad}CallExpr {callee} ({sp.line}:{sp.column})")
            for arg in args:
                _format_node(arg, indent + 1, out)
        case IdentifierExpr(name=name, span=sp):
            out.append(f"{pad}IdentifierExpr {name} ({sp.line}:{sp.column})")
        case LiteralExpr(value=val, span=sp):
            out.append(f"{pad}LiteralExpr {val!r} ({sp.line}:{sp.column})")
        case _:
            out.append(f"{pad}{node!r}")
