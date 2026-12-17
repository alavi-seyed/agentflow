"""Deterministic tree-walking interpreter and workflow engine for AgentFlow (.awf)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from agentflow.ast import (
    AfterStmt,
    AgentDecl,
    AssignmentStmt,
    BinaryExpr,
    Block,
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
    Program,
    RepeatStmt,
    RetryClause,
    ReturnStmt,
    RunStmt,
    SimulateClause,
    SimulateFailTimesSpec,
    SimulateOutcomeSpec,
    Stmt,
    TaskDecl,
    UnaryExpr,
    VariableDecl,
    WhileStmt,
)
from agentflow.diagnostics import Diagnostic, Severity, SourceSpan

MAX_CALL_DEPTH = 200
MAX_WHILE_STEPS = 10_000
MAX_HOOK_DEPTH = 50


# ----------------------------------------------------------------------
# Runtime Values & Formatting
# ----------------------------------------------------------------------


class _VoidType:
    """Singleton marker representing the absence of a return value."""

    def __repr__(self) -> str:
        return "VOID"


VOID = _VoidType()
RuntimeValue = int | float | str | bool | _VoidType


def _is_number(value: RuntimeValue) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_bool(value: RuntimeValue) -> bool:
    return isinstance(value, bool)


def _is_string(value: RuntimeValue) -> bool:
    return isinstance(value, str)


def _runtime_type_name(value: RuntimeValue) -> str:
    if isinstance(value, _VoidType):
        return "VOID"
    if isinstance(value, bool):
        return "BOOLEAN"
    if isinstance(value, (int, float)):
        return "NUMBER"
    return "STRING"


def format_value(value: RuntimeValue) -> str:
    """Format an AgentFlow runtime value deterministically for PRINT output."""
    if isinstance(value, _VoidType):
        return "VOID"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# ----------------------------------------------------------------------
# Control-Flow Signals
# ----------------------------------------------------------------------


class _ReturnSignal(Exception):
    """Internal exception used solely to unwind FUNCTION calls on RETURN."""

    def __init__(self, value: RuntimeValue) -> None:
        super().__init__()
        self.value = value


class _RuntimeErrorSignal(Exception):
    """Internal exception carrying a structured runtime Diagnostic."""

    def __init__(self, diagnostic: Diagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


# ----------------------------------------------------------------------
# Lexical Environment
# ----------------------------------------------------------------------


class Environment:
    """Lexical variable environment chain."""

    def __init__(self, parent: Environment | None = None) -> None:
        self.parent = parent
        self._values: dict[str, RuntimeValue] = {}

    def define(self, name: str, value: RuntimeValue) -> None:
        self._values[name] = value

    def get(self, name: str) -> RuntimeValue | None:
        if name in self._values:
            return self._values[name]
        if self.parent is not None:
            return self.parent.get(name)
        return None

    def assign(self, name: str, value: RuntimeValue) -> bool:
        if name in self._values:
            self._values[name] = value
            return True
        if self.parent is not None:
            return self.parent.assign(name, value)
        return False


# ----------------------------------------------------------------------
# Workflow Engine State & Trace Structures
# ----------------------------------------------------------------------


@dataclass
class AgentState:
    """Runtime representation of an AGENT."""

    name: str
    role: str
    completed_tasks: int = 0


@dataclass
class TaskState:
    """Runtime representation and state machine of a TASK."""

    name: str
    agent_name: str
    dependencies: list[str] = field(default_factory=list)
    retry_limit: int = 0
    simulate_mode: str = "SUCCESS"  # "SUCCESS" | "FAILURE" | "FAIL_TIMES"
    simulate_fail_times: int = 0
    status: str = "PENDING"  # "PENDING" | "RUNNING" | "SUCCESS" | "FAILED"
    attempts: int = 0


@dataclass(frozen=True)
class AfterHook:
    """Registered AFTER event hook."""

    task_name: str
    outcome: str  # "SUCCESS" | "FAILURE"
    body: Block
    span: SourceSpan


@dataclass(frozen=True)
class TraceEvent:
    """Single deterministic execution trace record."""

    seq: int
    kind: str
    message: str
    task_name: str | None = None
    attempt: int | None = None
    status: str | None = None
    hook_depth: int | None = None


@dataclass(frozen=True)
class ExecutionResult:
    """Final result of running an AgentFlow program."""

    outputs: tuple[str, ...]
    trace: tuple[TraceEvent, ...]
    diagnostics: tuple[Diagnostic, ...]
    workflow_status: str  # "SUCCESS" | "FAILED"
    tasks: dict[str, TaskState]
    agents: dict[str, AgentState]

    @property
    def ok(self) -> bool:
        return len(self.diagnostics) == 0


def format_trace(trace: tuple[TraceEvent, ...]) -> str:
    """Format an ordered execution trace as deterministic human-readable lines."""
    lines: list[str] = ["--- EXECUTION TRACE ---"]
    for event in trace:
        lines.append(f"[{event.seq:03d}] {event.kind}: {event.message}")
    return "\n".join(lines)


def format_summary(result: ExecutionResult) -> str:
    """Format a concise final execution summary for CLI --run output."""
    succeeded = sum(1 for t in result.tasks.values() if t.status == "SUCCESS")
    failed = sum(1 for t in result.tasks.values() if t.status == "FAILED")
    pending = sum(1 for t in result.tasks.values() if t.status == "PENDING")
    return (
        f"[Workflow Summary] status={result.workflow_status} "
        f"tasks={len(result.tasks)} (succeeded={succeeded}, failed={failed}, pending={pending})"
    )


# ----------------------------------------------------------------------
# Tree-Walking Interpreter
# ----------------------------------------------------------------------


class Interpreter:
    """Deterministic tree-walking interpreter for AgentFlow (.awf)."""

    def __init__(
        self,
        program: Program,
        *,
        on_print: Callable[[str], None] | None = None,
    ) -> None:
        self._program = program
        self._on_print = on_print

        self._global_env = Environment()
        self._env = self._global_env
        self._functions: dict[str, FunctionDecl] = {}

        # Workflow engine state
        self._agents: dict[str, AgentState] = {}
        self._tasks: dict[str, TaskState] = {}
        self._task_order: list[str] = []
        self._after_hooks: list[AfterHook] = []

        # Safety counters
        self._call_depth = 0
        self._active_hook_depth = 0

        # Outputs & deterministic trace
        self._outputs: list[str] = []
        self._trace: list[TraceEvent] = []
        self._diagnostics: list[Diagnostic] = []
        self._workflow_failed = False
        self._workflow_executed = False

    def execute(self) -> ExecutionResult:
        """Execute the validated Program AST without eval/exec or side effects."""
        try:
            # Step 1: Register all top-level FUNCTION declarations
            for decl in self._program.declarations:
                if isinstance(decl, FunctionDecl):
                    self._functions[decl.name] = decl

            # Step 2: Execute top-level statements in source order
            for decl in self._program.declarations:
                if not isinstance(decl, FunctionDecl):
                    self._exec_stmt(decl)

            final_status = self._compute_workflow_status()
            if self._workflow_executed or self._tasks:
                self._emit_trace(
                    "WORKFLOW_END",
                    f"workflow completed with status {final_status}",
                    status=final_status,
                )
        except _RuntimeErrorSignal as err:
            self._diagnostics.append(err.diagnostic)
            self._workflow_failed = True
            self._emit_trace(
                "WORKFLOW_ABORTED",
                f"{err.diagnostic.code}: {err.diagnostic.message}",
                status="FAILED",
            )
            final_status = "FAILED"

        return ExecutionResult(
            outputs=tuple(self._outputs),
            trace=tuple(self._trace),
            diagnostics=tuple(self._diagnostics),
            workflow_status=final_status,
            tasks=dict(self._tasks),
            agents=dict(self._agents),
        )

    def _compute_workflow_status(self) -> str:
        if self._workflow_failed:
            return "FAILED"
        if any(task.status == "FAILED" for task in self._tasks.values()):
            return "FAILED"
        return "SUCCESS"

    def _emit_trace(
        self,
        kind: str,
        message: str,
        *,
        task_name: str | None = None,
        attempt: int | None = None,
        status: str | None = None,
        hook_depth: int | None = None,
    ) -> None:
        self._trace.append(
            TraceEvent(
                seq=len(self._trace) + 1,
                kind=kind,
                message=message,
                task_name=task_name,
                attempt=attempt,
                status=status,
                hook_depth=hook_depth,
            )
        )

    def _raise_error(
        self,
        code: str,
        message: str,
        span: SourceSpan,
        hint: str | None = None,
    ) -> None:
        raise _RuntimeErrorSignal(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                span=span,
                hint=hint,
            )
        )

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------

    def _exec_stmt(self, stmt: Stmt) -> None:
        match stmt:
            case VariableDecl():
                value = self._eval_expr(stmt.initializer)
                self._require_not_void(value, stmt.initializer.span, f"LET {stmt.name}")
                self._env.define(stmt.name, value)

            case AssignmentStmt():
                value = self._eval_expr(stmt.value)
                self._require_not_void(value, stmt.value.span, f"SET {stmt.name}")
                self._env.assign(stmt.name, value)

            case IfStmt():
                cond = self._eval_expr(stmt.condition)
                self._require_bool(cond, stmt.condition.span, "IF condition")
                if cond:
                    self._exec_block(stmt.then_branch)
                elif stmt.else_branch is not None:
                    self._exec_block(stmt.else_branch)

            case WhileStmt():
                steps = 0
                while True:
                    cond = self._eval_expr(stmt.condition)
                    self._require_bool(cond, stmt.condition.span, "WHILE condition")
                    if not cond:
                        break
                    steps += 1
                    if steps > MAX_WHILE_STEPS:
                        self._raise_error(
                            "E-RUN-04",
                            f"WHILE loop exceeded maximum step limit ({MAX_WHILE_STEPS}).",
                            stmt.span,
                            hint="Check that the loop condition eventually becomes FALSE.",
                        )
                    self._exec_block(stmt.body)

            case RepeatStmt():
                count_val = self._eval_expr(stmt.count)
                if not _is_number(count_val):
                    self._raise_error(
                        "E-RUN-02",
                        f"REPEAT count must be NUMBER, got {_runtime_type_name(count_val)}.",
                        stmt.count.span,
                    )
                assert isinstance(count_val, (int, float))
                if count_val < 0 or not float(count_val).is_integer():
                    self._raise_error(
                        "E-RUN-03",
                        f"REPEAT count must be a non-negative integer, got {format_value(count_val)}.",
                        stmt.count.span,
                    )
                for _ in range(int(count_val)):
                    self._exec_block(stmt.body)

            case PrintStmt():
                value = self._eval_expr(stmt.expression)
                self._require_not_void(value, stmt.expression.span, "PRINT")
                rendered = format_value(value)
                self._outputs.append(rendered)
                if self._on_print is not None:
                    self._on_print(rendered)

            case ReturnStmt():
                ret_val: RuntimeValue = VOID
                if stmt.value is not None:
                    ret_val = self._eval_expr(stmt.value)
                    self._require_not_void(ret_val, stmt.value.span, "RETURN")
                raise _ReturnSignal(ret_val)

            case ExprStmt():
                self._eval_call(stmt.call)

            case AgentDecl():
                role = stmt.role if stmt.role is not None else "General Agent"
                self._agents[stmt.name] = AgentState(name=stmt.name, role=role)

            case TaskDecl():
                self._register_task(stmt)

            case DependsStmt():
                task = self._tasks[stmt.task_name]
                for dep_name in stmt.dependencies:
                    if dep_name not in task.dependencies:
                        task.dependencies.append(dep_name)

            case AfterStmt():
                self._after_hooks.append(
                    AfterHook(
                        task_name=stmt.task_name,
                        outcome=stmt.outcome,
                        body=stmt.body,
                        span=stmt.span,
                    )
                )

            case RunStmt():
                self._workflow_executed = True
                self._run_task(stmt.task_name, stmt.span, check_dependencies=True)

            case ExecuteWorkflowStmt():
                self._workflow_executed = True
                self._execute_workflow()

    def _exec_block(self, block: Block, *, parent_env: Environment | None = None) -> None:
        prev_env = self._env
        self._env = Environment(parent=parent_env if parent_env is not None else prev_env)
        try:
            for stmt in block.statements:
                self._exec_stmt(stmt)
        finally:
            self._env = prev_env

    # ------------------------------------------------------------------
    # Workflow Engine Operations
    # ------------------------------------------------------------------

    def _register_task(self, decl: TaskDecl) -> None:
        """Register a Task and freeze its RETRY / FAIL_TIMES parameters."""
        deps: list[str] = []
        retry_limit = 0
        simulate_mode = "SUCCESS"
        simulate_fail_times = 0

        for clause in decl.clauses:
            if isinstance(clause, DependsClause):
                for dep_name in clause.dependencies:
                    if dep_name not in deps:
                        deps.append(dep_name)
            elif isinstance(clause, RetryClause):
                retry_limit = self._eval_non_negative_int_param(clause.count, "RETRY")
            elif isinstance(clause, SimulateClause):
                if isinstance(clause.spec, SimulateOutcomeSpec):
                    simulate_mode = clause.spec.outcome
                elif isinstance(clause.spec, SimulateFailTimesSpec):
                    simulate_mode = "FAIL_TIMES"
                    simulate_fail_times = self._eval_non_negative_int_param(
                        clause.spec.times, "FAIL_TIMES"
                    )

        self._tasks[decl.name] = TaskState(
            name=decl.name,
            agent_name=decl.agent_name,
            dependencies=deps,
            retry_limit=retry_limit,
            simulate_mode=simulate_mode,
            simulate_fail_times=simulate_fail_times,
        )
        self._task_order.append(decl.name)

    def _eval_non_negative_int_param(self, expr: Expr, clause_name: str) -> int:
        val = self._eval_expr(expr)
        if not _is_number(val):
            self._raise_error(
                "E-RUN-02",
                f"{clause_name} expects a NUMBER value, got {_runtime_type_name(val)}.",
                expr.span,
            )
        assert isinstance(val, (int, float))
        if val < 0 or not float(val).is_integer():
            self._raise_error(
                "E-DOM-07",
                f"{clause_name} evaluated to invalid value {format_value(val)}; "
                "must be a non-negative integer.",
                expr.span,
            )
        return int(val)

    def _simulate_attempt_succeeds(self, task: TaskState, attempt_in_run: int) -> bool:
        if task.simulate_mode == "SUCCESS":
            return True
        if task.simulate_mode == "FAILURE":
            return False
        # FAIL_TIMES(n): attempts 1..n fail, attempt n+1 and beyond succeed
        return attempt_in_run > task.simulate_fail_times

    def _run_task(
        self,
        task_name: str,
        span: SourceSpan,
        *,
        check_dependencies: bool,
    ) -> None:
        task = self._tasks[task_name]

        if check_dependencies:
            for dep_name in task.dependencies:
                dep_task = self._tasks[dep_name]
                if dep_task.status != "SUCCESS":
                    self._raise_error(
                        "E-DOM-05",
                        f"Cannot RUN task '{task.name}': prerequisite '{dep_name}' "
                        f"has status '{dep_task.status}' (expected 'SUCCESS').",
                        span,
                        hint=f"Run '{dep_name}' successfully first, or use EXECUTE WORKFLOW.",
                    )

        task.status = "RUNNING"
        self._emit_trace(
            "TASK_START",
            f"task={task.name} agent={task.agent_name} retry_limit={task.retry_limit}",
            task_name=task.name,
            status="RUNNING",
        )

        max_attempts = 1 + task.retry_limit
        succeeded = False
        for attempt_idx in range(1, max_attempts + 1):
            task.attempts += 1
            if self._simulate_attempt_succeeds(task, attempt_idx):
                task.status = "SUCCESS"
                self._agents[task.agent_name].completed_tasks += 1
                self._emit_trace(
                    "TASK_SUCCESS",
                    f"task={task.name} attempt={attempt_idx}/{max_attempts}",
                    task_name=task.name,
                    attempt=attempt_idx,
                    status="SUCCESS",
                )
                succeeded = True
                break
            else:
                if attempt_idx < max_attempts:
                    self._emit_trace(
                        "TASK_RETRY",
                        f"task={task.name} attempt={attempt_idx}/{max_attempts} failed; retrying",
                        task_name=task.name,
                        attempt=attempt_idx,
                        status="RUNNING",
                    )
                else:
                    task.status = "FAILED"
                    self._emit_trace(
                        "TASK_FAILED",
                        f"task={task.name} attempt={attempt_idx}/{max_attempts} failed",
                        task_name=task.name,
                        attempt=attempt_idx,
                        status="FAILED",
                    )

        if not succeeded:
            task.status = "FAILED"

        # Status is now final (SUCCESS or FAILED) before AFTER hooks fire.
        self._fire_after_hooks(task)

    def _fire_after_hooks(self, task: TaskState) -> None:
        expected_outcome = "SUCCESS" if task.status == "SUCCESS" else "FAILURE"
        matching_hooks = [
            h
            for h in self._after_hooks
            if h.task_name == task.name and h.outcome == expected_outcome
        ]
        for hook in matching_hooks:
            self._active_hook_depth += 1
            if self._active_hook_depth > MAX_HOOK_DEPTH:
                self._raise_error(
                    "E-DOM-06",
                    f"AFTER hook recursion depth exceeded maximum ({MAX_HOOK_DEPTH}) "
                    f"while triggering hook for '{hook.task_name}' ({hook.outcome}).",
                    hook.span,
                    hint="Break cyclic AFTER ... { RUN ...; } hook chains.",
                )
            self._emit_trace(
                "HOOK_ENTER",
                f"after={hook.task_name} outcome={hook.outcome} depth={self._active_hook_depth}",
                task_name=hook.task_name,
                status=hook.outcome,
                hook_depth=self._active_hook_depth,
            )
            try:
                self._exec_block(hook.body, parent_env=self._global_env)
            finally:
                self._active_hook_depth -= 1
            self._emit_trace(
                "HOOK_EXIT",
                f"after={hook.task_name} outcome={hook.outcome}",
                task_name=hook.task_name,
                status=hook.outcome,
            )

    def _execute_workflow(self) -> None:
        """Execute all PENDING tasks using deterministic Kahn's topological order."""
        self._emit_trace("WORKFLOW_START", f"tasks={len(self._task_order)}")
        processed: set[str] = set()

        while True:
            next_task_name: str | None = None
            for name in self._task_order:
                if name in processed:
                    continue
                task = self._tasks[name]
                if all(dep in processed for dep in task.dependencies):
                    next_task_name = name
                    break

            if next_task_name is None:
                break

            processed.add(next_task_name)
            task = self._tasks[next_task_name]

            # Skip tasks already executed by an earlier RUN or AFTER hook
            if task.status != "PENDING":
                continue

            if all(self._tasks[dep].status == "SUCCESS" for dep in task.dependencies):
                self._run_task(task.name, SourceSpan("<workflow>", 1, 1, 1), check_dependencies=False)
            else:
                self._workflow_failed = True
                self._emit_trace(
                    "TASK_SKIPPED",
                    f"task={task.name} skipped due to unsatisfied prerequisite",
                    task_name=task.name,
                    status="PENDING",
                )

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    def _eval_expr(self, expr: Expr) -> RuntimeValue:
        match expr:
            case LiteralExpr(value=lit_val):
                if lit_val is None:
                    return VOID
                return lit_val

            case GroupingExpr(expression=inner):
                return self._eval_expr(inner)

            case IdentifierExpr(name=name, span=span):
                found = self._env.get(name)
                if found is None:
                    self._raise_error(
                        "E-RUN-02",
                        f"Identifier '{name}' has no runtime value.",
                        span,
                    )
                assert found is not None
                return found

            case UnaryExpr(operator=op, operand=operand, span=span):
                return self._eval_unary(op, operand, span)

            case BinaryExpr(left=left, operator=op, right=right, span=span):
                return self._eval_binary(left, op, right, span)

            case CallExpr():
                return self._eval_call(expr)

    def _eval_unary(self, op: str, operand: Expr, span: SourceSpan) -> RuntimeValue:
        val = self._eval_expr(operand)
        if op == "-":
            if not _is_number(val):
                self._raise_error(
                    "E-RUN-02",
                    f"Unary '-' requires NUMBER, got {_runtime_type_name(val)}.",
                    span,
                )
            assert isinstance(val, (int, float))
            return -val
        if op == "NOT":
            if not _is_bool(val):
                self._raise_error(
                    "E-RUN-02",
                    f"Unary 'NOT' requires BOOLEAN, got {_runtime_type_name(val)}.",
                    span,
                )
            assert isinstance(val, bool)
            return not val
        self._raise_error("E-RUN-02", f"Unsupported unary operator '{op}'.", span)
        return VOID

    def _eval_binary(
        self,
        left_expr: Expr,
        op: str,
        right_expr: Expr,
        span: SourceSpan,
    ) -> RuntimeValue:
        # Short-circuit evaluation for logical operators
        if op == "AND":
            left_val = self._eval_expr(left_expr)
            self._require_bool(left_val, left_expr.span, "AND left operand")
            if not left_val:
                return False
            right_val = self._eval_expr(right_expr)
            self._require_bool(right_val, right_expr.span, "AND right operand")
            return bool(right_val)

        if op == "OR":
            left_val = self._eval_expr(left_expr)
            self._require_bool(left_val, left_expr.span, "OR left operand")
            if left_val:
                return True
            right_val = self._eval_expr(right_expr)
            self._require_bool(right_val, right_expr.span, "OR right operand")
            return bool(right_val)

        left = self._eval_expr(left_expr)
        right = self._eval_expr(right_expr)
        self._require_not_void(left, left_expr.span, f"operator '{op}'")
        self._require_not_void(right, right_expr.span, f"operator '{op}'")

        if op == "+":
            if _is_number(left) and _is_number(right):
                assert isinstance(left, (int, float)) and isinstance(right, (int, float))
                return left + right
            if _is_string(left) and _is_string(right):
                assert isinstance(left, str) and isinstance(right, str)
                return left + right
            self._raise_error(
                "E-RUN-02",
                f"Operator '+' requires two NUMBERs or two STRINGs, got "
                f"{_runtime_type_name(left)} and {_runtime_type_name(right)}.",
                span,
            )

        if op in ("-", "*", "/", "%"):
            if not (_is_number(left) and _is_number(right)):
                self._raise_error(
                    "E-RUN-02",
                    f"Operator '{op}' requires NUMBER operands, got "
                    f"{_runtime_type_name(left)} and {_runtime_type_name(right)}.",
                    span,
                )
            assert isinstance(left, (int, float)) and isinstance(right, (int, float))
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            if op == "/":
                if right == 0:
                    self._raise_error(
                        "E-RUN-01",
                        "Division by zero.",
                        span,
                        hint="Ensure the divisor evaluates to a non-zero NUMBER.",
                    )
                result = left / right
                return int(result) if result.is_integer() else result
            if op == "%":
                if right == 0:
                    self._raise_error(
                        "E-RUN-01",
                        "Modulo by zero.",
                        span,
                        hint="Ensure the divisor evaluates to a non-zero NUMBER.",
                    )
                return left % right

        if op in ("<", "<=", ">", ">="):
            if not (_is_number(left) and _is_number(right)):
                self._raise_error(
                    "E-RUN-02",
                    f"Operator '{op}' requires NUMBER operands, got "
                    f"{_runtime_type_name(left)} and {_runtime_type_name(right)}.",
                    span,
                )
            assert isinstance(left, (int, float)) and isinstance(right, (int, float))
            if op == "<":
                return left < right
            if op == "<=":
                return left <= right
            if op == ">":
                return left > right
            return left >= right

        if op in ("==", "!="):
            if _runtime_type_name(left) != _runtime_type_name(right):
                self._raise_error(
                    "E-RUN-02",
                    f"Operator '{op}' requires matching operand types, got "
                    f"{_runtime_type_name(left)} and {_runtime_type_name(right)}.",
                    span,
                )
            return (left == right) if op == "==" else (left != right)

        self._raise_error("E-RUN-02", f"Unsupported binary operator '{op}'.", span)
        return VOID

    def _eval_call(self, call: CallExpr) -> RuntimeValue:
        # Built-in task query functions (contextual special forms)
        if call.callee in ("STATUS", "SUCCEEDED", "FAILED", "ATTEMPTS"):
            arg = call.arguments[0]
            assert isinstance(arg, IdentifierExpr)
            task = self._tasks[arg.name]
            if call.callee == "STATUS":
                return task.status
            if call.callee == "SUCCEEDED":
                return task.status == "SUCCESS"
            if call.callee == "FAILED":
                return task.status == "FAILED"
            return task.attempts

        # User-defined function call
        func_decl = self._functions[call.callee]
        arg_values: list[RuntimeValue] = []
        for arg_expr in call.arguments:
            arg_val = self._eval_expr(arg_expr)
            self._require_not_void(arg_val, arg_expr.span, f"argument to {call.callee}")
            arg_values.append(arg_val)

        self._call_depth += 1
        if self._call_depth > MAX_CALL_DEPTH:
            self._raise_error(
                "E-RUN-04",
                f"Maximum function call recursion depth ({MAX_CALL_DEPTH}) exceeded "
                f"while calling '{call.callee}'.",
                call.span,
            )

        prev_env = self._env
        call_env = Environment(parent=self._global_env)
        for param, val in zip(func_decl.parameters, arg_values):
            call_env.define(param.name, val)

        self._env = call_env
        try:
            for stmt in func_decl.body.statements:
                self._exec_stmt(stmt)
            return VOID
        except _ReturnSignal as sig:
            return sig.value
        finally:
            self._env = prev_env
            self._call_depth -= 1

    # ------------------------------------------------------------------
    # Runtime Type Guards
    # ------------------------------------------------------------------

    def _require_bool(self, value: RuntimeValue, span: SourceSpan, context: str) -> None:
        if not _is_bool(value):
            self._raise_error(
                "E-RUN-02",
                f"{context} must evaluate to BOOLEAN, got {_runtime_type_name(value)}.",
                span,
            )

    def _require_not_void(self, value: RuntimeValue, span: SourceSpan, context: str) -> None:
        if isinstance(value, _VoidType):
            self._raise_error(
                "E-RUN-02",
                f"VOID value cannot be used in {context}.",
                span,
            )


def execute(
    program: Program,
    *,
    on_print: Callable[[str], None] | None = None,
) -> ExecutionResult:
    """Execute a semantically valid AgentFlow Program AST."""
    return Interpreter(program, on_print=on_print).execute()
