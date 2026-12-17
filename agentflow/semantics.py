"""Semantic analyzer, symbol tables, and static DAG validator for AgentFlow (.awf)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from agentflow.ast import (
    AfterStmt,
    AgentDecl,
    AssignmentStmt,
    BinaryExpr,
    Block,
    CallExpr,
    Decl,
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


class ValueType(Enum):
    """Static value types tracked by the AgentFlow semantic analyzer."""

    NUMBER = "NUMBER"
    STRING = "STRING"
    BOOLEAN = "BOOLEAN"
    VOID = "VOID"
    DYNAMIC = "DYNAMIC"
    ERROR = "ERROR"


BUILTIN_TASK_FUNCTIONS: dict[str, ValueType] = {
    "STATUS": ValueType.STRING,
    "SUCCEEDED": ValueType.BOOLEAN,
    "FAILED": ValueType.BOOLEAN,
    "ATTEMPTS": ValueType.NUMBER,
}

_TYPE_MAP: dict[str, ValueType] = {
    "NUMBER": ValueType.NUMBER,
    "STRING": ValueType.STRING,
    "BOOLEAN": ValueType.BOOLEAN,
}


# ----------------------------------------------------------------------
# Validated Symbol Model
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class AgentSymbol:
    """Validated global Agent declaration."""

    name: str
    role: str | None
    span: SourceSpan


@dataclass(frozen=True)
class TaskSymbol:
    """Validated global Task declaration."""

    name: str
    agent_name: str
    dependencies: tuple[str, ...]
    has_retry: bool
    has_simulate: bool
    span: SourceSpan


@dataclass(frozen=True)
class VarSymbol:
    """Validated variable declaration."""

    name: str
    value_type: ValueType
    span: SourceSpan


@dataclass(frozen=True)
class ParamSymbol:
    """Validated function parameter."""

    name: str
    value_type: ValueType
    span: SourceSpan


@dataclass(frozen=True)
class FuncSymbol:
    """Validated global function declaration with inferred return type."""

    name: str
    parameters: tuple[ParamSymbol, ...]
    return_type: ValueType
    span: SourceSpan


@dataclass(frozen=True)
class DependencyEdge:
    """Directed execution-order edge: prerequisite must succeed before dependent."""

    prerequisite: str
    dependent: str
    span: SourceSpan


@dataclass(frozen=True)
class AfterHookSymbol:
    """Validated AFTER event hook registration."""

    task_name: str
    outcome: str
    span: SourceSpan


@dataclass(frozen=True)
class SemanticModel:
    """Validated static symbol tables and dependency DAG."""

    agents: dict[str, AgentSymbol]
    tasks: dict[str, TaskSymbol]
    variables: dict[str, VarSymbol]
    functions: dict[str, FuncSymbol]
    dependency_edges: tuple[DependencyEdge, ...]
    dependencies: dict[str, tuple[str, ...]]
    dependents: dict[str, tuple[str, ...]]
    after_hooks: tuple[AfterHookSymbol, ...]


@dataclass(frozen=True)
class AnalysisResult:
    """Result of semantic analysis: validated model and collected diagnostics."""

    model: SemanticModel
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return len(self.diagnostics) == 0


# ----------------------------------------------------------------------
# Internal Analysis State Helpers
# ----------------------------------------------------------------------


@dataclass
class _MutableFuncEntry:
    """Internal mutable tracker for hoisted functions during return-type inference."""

    name: str
    parameters: tuple[ParamSymbol, ...]
    span: SourceSpan
    return_type: ValueType | None = None
    analyzing: bool = False
    analyzed: bool = False


@dataclass
class _ReturnContext:
    """Tracks RETURN statements seen inside the currently analyzed function."""

    has_bare_return: bool = False
    has_value_return: bool = False
    inferred_type: ValueType | None = None


@dataclass(frozen=True)
class _DeferredVoidCheck:
    """Call site to a forward-declared function whose return type wasn't known yet."""

    callee: str
    span: SourceSpan
    value_required: bool


class _DFSColor(Enum):
    UNVISITED = 0
    VISITING = 1
    VISITED = 2


# ----------------------------------------------------------------------
# Semantic Analyzer
# ----------------------------------------------------------------------


class SemanticAnalyzer:
    """Three-pass static semantic analyzer and DAG validator for AgentFlow."""

    def __init__(self, program: Program) -> None:
        self._program = program
        self._diagnostics: list[Diagnostic] = []

        # Global tables (unified global namespace tracked via _global_names)
        self._global_names: dict[str, tuple[str, SourceSpan]] = {}
        self._agents: dict[str, AgentSymbol] = {}
        self._tasks: dict[str, TaskSymbol] = {}
        self._global_vars: dict[str, VarSymbol] = {}
        self._functions: dict[str, _MutableFuncEntry] = {}

        # Pre-scanned global domain names to forbid shadowing in functions/blocks
        self._all_global_domain_names: set[str] = set()

        # Lexical scope stack for variables: index 0 is global scope
        self._scopes: list[dict[str, VarSymbol]] = [{}]
        self._scope_depth: int = 0
        self._execution_started: bool = False
        self._return_ctx: _ReturnContext | None = None

        # Dependency tracking and AFTER hooks
        self._task_deps: dict[str, list[str]] = {}
        self._dependency_edges: list[DependencyEdge] = []
        self._edge_keys: set[tuple[str, str]] = set()
        self._after_hooks: list[AfterHookSymbol] = []

        # Deferred VOID checks for forward calls to hoisted functions
        self._deferred_void_checks: list[_DeferredVoidCheck] = []

    def analyze(self) -> AnalysisResult:
        """Run all three static analysis passes and return AnalysisResult."""
        self._prescan_global_domain_names()
        self._pass1_hoist_functions()
        self._pass2_analyze_declarations()
        self._resolve_deferred_void_checks()
        self._pass3_validate_dag()

        model = self._build_model()
        return AnalysisResult(model=model, diagnostics=tuple(self._diagnostics))

    # ------------------------------------------------------------------
    # Diagnostic Helper
    # ------------------------------------------------------------------

    def _error(
        self,
        code: str,
        message: str,
        span: SourceSpan,
        hint: str | None = None,
    ) -> None:
        self._diagnostics.append(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                span=span,
                hint=hint,
            )
        )

    # ------------------------------------------------------------------
    # Pre-scan & Pass 1: Function Hoisting
    # ------------------------------------------------------------------

    def _prescan_global_domain_names(self) -> None:
        """Collect top-level AGENT and TASK names so local scopes cannot shadow them."""
        for decl in self._program.declarations:
            if isinstance(decl, (AgentDecl, TaskDecl)):
                self._all_global_domain_names.add(decl.name)

    def _pass1_hoist_functions(self) -> None:
        """Hoist all top-level FUNCTION signatures into the global namespace."""
        for decl in self._program.declarations:
            if not isinstance(decl, FunctionDecl):
                continue

            if decl.name in BUILTIN_TASK_FUNCTIONS:
                self._error(
                    "E-SEM-02",
                    f"Cannot redefine built-in function '{decl.name}'.",
                    decl.span,
                    hint="Choose a function name other than STATUS, SUCCEEDED, FAILED, or ATTEMPTS.",
                )
                continue

            if decl.name in self._global_names:
                prev_kind, prev_span = self._global_names[decl.name]
                self._error(
                    "E-SEM-02",
                    f"Duplicate global declaration '{decl.name}' "
                    f"(previously declared as {prev_kind} at line {prev_span.line}).",
                    decl.span,
                )
                continue

            params: list[ParamSymbol] = []
            seen_params: set[str] = set()
            for param in decl.parameters:
                if param.name in BUILTIN_TASK_FUNCTIONS:
                    self._error(
                        "E-SEM-02",
                        f"Parameter '{param.name}' cannot shadow built-in function '{param.name}'.",
                        param.span,
                    )
                    continue
                if param.name in self._all_global_domain_names:
                    self._error(
                        "E-SEM-02",
                        f"Parameter '{param.name}' cannot shadow global AGENT/TASK '{param.name}'.",
                        param.span,
                    )
                    continue
                if param.name in seen_params:
                    self._error(
                        "E-SEM-02",
                        f"Duplicate parameter '{param.name}' in function '{decl.name}'.",
                        param.span,
                    )
                    continue
                seen_params.add(param.name)
                ptype = (
                    _TYPE_MAP[param.type_name]
                    if param.type_name is not None
                    else ValueType.DYNAMIC
                )
                params.append(ParamSymbol(name=param.name, value_type=ptype, span=param.span))

            self._global_names[decl.name] = ("FUNCTION", decl.span)
            self._functions[decl.name] = _MutableFuncEntry(
                name=decl.name,
                parameters=tuple(params),
                span=decl.span,
            )

    # ------------------------------------------------------------------
    # Pass 2: Top-Level Declarations & Statement Analysis
    # ------------------------------------------------------------------

    def _pass2_analyze_declarations(self) -> None:
        """Analyze top-level declarations in source order."""
        for decl in self._program.declarations:
            self._analyze_decl(decl)

    def _analyze_decl(self, decl: Decl) -> None:
        if isinstance(decl, FunctionDecl):
            self._analyze_function_decl(decl)
        else:
            self._analyze_stmt(decl)

    def _analyze_function_decl(self, decl: FunctionDecl) -> None:
        entry = self._functions.get(decl.name)
        if entry is None or entry.span != decl.span:
            # Duplicate function rejected in Pass 1; skip body to avoid noise.
            return

        entry.analyzing = True
        prev_return_ctx = self._return_ctx
        return_ctx = _ReturnContext()
        self._return_ctx = return_ctx

        self._push_scope()
        for param in entry.parameters:
            self._scopes[-1][param.name] = VarSymbol(
                name=param.name,
                value_type=param.value_type,
                span=param.span,
            )

        for stmt in decl.body.statements:
            self._analyze_stmt(stmt)

        self._pop_scope()
        self._return_ctx = prev_return_ctx
        entry.analyzing = False
        entry.analyzed = True

        # Infer return type and validate return-path completeness (Issue H)
        if return_ctx.has_bare_return and return_ctx.has_value_return:
            self._error(
                "E-SEM-05",
                f"Function '{decl.name}' mixes bare 'RETURN;' with valued 'RETURN expr;'.",
                decl.span,
                hint="Either return a value on all paths or use bare 'RETURN;' only.",
            )
            entry.return_type = ValueType.ERROR
        elif return_ctx.has_value_return:
            if not _guarantees_return(decl.body):
                self._error(
                    "E-SEM-05",
                    f"Value-returning function '{decl.name}' does not guarantee a RETURN on all control-flow paths.",
                    decl.span,
                    hint="Ensure every branch (including ELSE or end of function) ends with RETURN.",
                )
            entry.return_type = return_ctx.inferred_type or ValueType.DYNAMIC
        else:
            entry.return_type = ValueType.VOID

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------

    def _analyze_stmt(self, stmt: Stmt) -> None:
        match stmt:
            case VariableDecl():
                self._analyze_var_decl(stmt)
            case AssignmentStmt():
                self._analyze_assignment(stmt)
            case IfStmt():
                self._analyze_if(stmt)
            case WhileStmt():
                self._analyze_while(stmt)
            case RepeatStmt():
                self._analyze_repeat(stmt)
            case PrintStmt():
                self._analyze_print(stmt)
            case ReturnStmt():
                self._analyze_return(stmt)
            case ExprStmt():
                self._analyze_expr_stmt(stmt)
            case AgentDecl():
                self._analyze_agent_decl(stmt)
            case TaskDecl():
                self._analyze_task_decl(stmt)
            case DependsStmt():
                self._analyze_depends_stmt(stmt)
            case AfterStmt():
                self._analyze_after_stmt(stmt)
            case RunStmt():
                self._analyze_run_stmt(stmt)
            case ExecuteWorkflowStmt():
                self._analyze_execute_workflow(stmt)

    def _analyze_var_decl(self, stmt: VariableDecl) -> None:
        init_type = self._analyze_expr(stmt.initializer, value_required=True)

        # Check reserved built-in names and domain shadowing
        if stmt.name in BUILTIN_TASK_FUNCTIONS:
            self._error(
                "E-SEM-02",
                f"Variable '{stmt.name}' cannot shadow built-in function '{stmt.name}'.",
                stmt.span,
            )
            return

        if self._scope_depth == 0:
            if stmt.name in self._global_names:
                prev_kind, prev_span = self._global_names[stmt.name]
                self._error(
                    "E-SEM-02",
                    f"Duplicate global declaration '{stmt.name}' "
                    f"(previously declared as {prev_kind} at line {prev_span.line}).",
                    stmt.span,
                )
                return
        else:
            if stmt.name in self._all_global_domain_names:
                self._error(
                    "E-SEM-02",
                    f"Local variable '{stmt.name}' cannot shadow global AGENT/TASK '{stmt.name}'.",
                    stmt.span,
                )
                return
            if stmt.name in self._scopes[-1]:
                prev = self._scopes[-1][stmt.name]
                self._error(
                    "E-SEM-02",
                    f"Duplicate variable '{stmt.name}' in the same scope "
                    f"(previously declared at line {prev.span.line}).",
                    stmt.span,
                )
                return

        if init_type == ValueType.VOID:
            self._error(
                "E-SEM-03",
                f"Cannot initialize variable '{stmt.name}' with a VOID expression.",
                stmt.initializer.span,
                hint="VOID functions can only be called as standalone statements.",
            )
            final_type = ValueType.ERROR
        elif stmt.type_name is not None:
            declared_type = _TYPE_MAP[stmt.type_name]
            if not _types_compatible(declared_type, init_type):
                self._error(
                    "E-SEM-03",
                    f"Type mismatch in declaration of '{stmt.name}': "
                    f"expected {declared_type.value}, got {init_type.value}.",
                    stmt.span,
                )
            final_type = declared_type
        else:
            final_type = init_type

        sym = VarSymbol(name=stmt.name, value_type=final_type, span=stmt.span)
        self._scopes[-1][stmt.name] = sym
        if self._scope_depth == 0:
            self._global_names[stmt.name] = ("VARIABLE", stmt.span)
            self._global_vars[stmt.name] = sym

    def _analyze_assignment(self, stmt: AssignmentStmt) -> None:
        val_type = self._analyze_expr(stmt.value, value_required=True)

        if stmt.name in self._agents or stmt.name in self._tasks:
            kind = "AGENT" if stmt.name in self._agents else "TASK"
            self._error(
                "E-SEM-03",
                f"Cannot assign to domain entity '{stmt.name}' ({kind}); "
                "Agent and Task are not mutable variables.",
                stmt.span,
            )
            return

        if stmt.name in self._functions or stmt.name in BUILTIN_TASK_FUNCTIONS:
            self._error(
                "E-SEM-03",
                f"Cannot assign to function '{stmt.name}'.",
                stmt.span,
            )
            return

        var_sym = self._lookup_var(stmt.name)
        if var_sym is None:
            self._error(
                "E-SEM-01",
                f"Undefined variable '{stmt.name}' in SET statement.",
                stmt.span,
                hint=f"Declare '{stmt.name}' with LET before assigning to it.",
            )
            return

        if val_type == ValueType.VOID:
            self._error(
                "E-SEM-03",
                f"Cannot assign a VOID expression to variable '{stmt.name}'.",
                stmt.value.span,
            )
            return

        if not _types_compatible(var_sym.value_type, val_type):
            self._error(
                "E-SEM-03",
                f"Type mismatch in assignment to '{stmt.name}': "
                f"expected {var_sym.value_type.value}, got {val_type.value}.",
                stmt.span,
            )

    def _analyze_if(self, stmt: IfStmt) -> None:
        cond_type = self._analyze_expr(stmt.condition, value_required=True)
        if cond_type not in (ValueType.BOOLEAN, ValueType.DYNAMIC, ValueType.ERROR):
            self._error(
                "E-SEM-03",
                f"IF condition must be BOOLEAN, got {cond_type.value}.",
                stmt.condition.span,
            )
        self._analyze_block(stmt.then_branch)
        if stmt.else_branch is not None:
            self._analyze_block(stmt.else_branch)

    def _analyze_while(self, stmt: WhileStmt) -> None:
        cond_type = self._analyze_expr(stmt.condition, value_required=True)
        if cond_type not in (ValueType.BOOLEAN, ValueType.DYNAMIC, ValueType.ERROR):
            self._error(
                "E-SEM-03",
                f"WHILE condition must be BOOLEAN, got {cond_type.value}.",
                stmt.condition.span,
            )
        self._analyze_block(stmt.body)

    def _analyze_repeat(self, stmt: RepeatStmt) -> None:
        count_type = self._analyze_expr(stmt.count, value_required=True)
        if count_type not in (ValueType.NUMBER, ValueType.DYNAMIC, ValueType.ERROR):
            self._error(
                "E-SEM-03",
                f"REPEAT count must be NUMBER, got {count_type.value}.",
                stmt.count.span,
            )
        self._analyze_block(stmt.body)

    def _analyze_print(self, stmt: PrintStmt) -> None:
        expr_type = self._analyze_expr(stmt.expression, value_required=True)
        if expr_type == ValueType.VOID:
            self._error(
                "E-SEM-03",
                "Cannot PRINT a VOID expression.",
                stmt.expression.span,
            )

    def _analyze_return(self, stmt: ReturnStmt) -> None:
        if self._return_ctx is None:
            self._error(
                "E-SEM-05",
                "RETURN statement is only allowed inside a FUNCTION body.",
                stmt.span,
            )
            if stmt.value is not None:
                self._analyze_expr(stmt.value, value_required=True)
            return

        if stmt.value is None:
            self._return_ctx.has_bare_return = True
            return

        val_type = self._analyze_expr(stmt.value, value_required=True)
        self._return_ctx.has_value_return = True

        if val_type == ValueType.VOID:
            self._error(
                "E-SEM-03",
                "Cannot RETURN a VOID expression.",
                stmt.value.span,
            )
            return

        if val_type == ValueType.ERROR:
            return

        if self._return_ctx.inferred_type is None:
            self._return_ctx.inferred_type = val_type
        elif self._return_ctx.inferred_type == ValueType.DYNAMIC:
            if val_type != ValueType.DYNAMIC:
                self._return_ctx.inferred_type = val_type
        elif val_type != ValueType.DYNAMIC and self._return_ctx.inferred_type != val_type:
            self._error(
                "E-SEM-03",
                f"Inconsistent RETURN types in function: expected "
                f"{self._return_ctx.inferred_type.value}, got {val_type.value}.",
                stmt.span,
            )

    def _analyze_expr_stmt(self, stmt: ExprStmt) -> None:
        # Standalone function call statement may be VOID or value-returning.
        self._analyze_call(stmt.call, value_required=False)

    def _analyze_block(self, block: Block) -> None:
        self._push_scope()
        for stmt in block.statements:
            self._analyze_stmt(stmt)
        self._pop_scope()

    # ------------------------------------------------------------------
    # Domain Statements
    # ------------------------------------------------------------------

    def _check_domain_decl_placement(self, keyword: str, span: SourceSpan) -> bool:
        """Enforce Global-Scope-only and declaration-before-first-RUN/EXECUTE WORKFLOW."""
        if self._scope_depth > 0:
            self._error(
                "E-DOM-04",
                f"Domain declaration '{keyword}' is only allowed in Global Scope.",
                span,
                hint="Move AGENT, TASK, DEPENDS, and AFTER declarations to top-level scope.",
            )
            return False
        if self._execution_started:
            self._error(
                "E-DOM-04",
                f"Domain declaration '{keyword}' cannot appear after workflow execution "
                "(RUN or EXECUTE WORKFLOW) has started.",
                span,
                hint="Place all AGENT, TASK, DEPENDS, and AFTER declarations before the first top-level RUN or EXECUTE WORKFLOW.",
            )
            return False
        return True

    def _analyze_agent_decl(self, stmt: AgentDecl) -> None:
        if not self._check_domain_decl_placement("AGENT", stmt.span):
            return

        if stmt.name in BUILTIN_TASK_FUNCTIONS:
            self._error(
                "E-SEM-02",
                f"AGENT '{stmt.name}' cannot reuse built-in function name '{stmt.name}'.",
                stmt.span,
            )
            return

        if stmt.name in self._global_names:
            prev_kind, prev_span = self._global_names[stmt.name]
            self._error(
                "E-SEM-02",
                f"Duplicate global declaration '{stmt.name}' "
                f"(previously declared as {prev_kind} at line {prev_span.line}).",
                stmt.span,
            )
            return

        self._global_names[stmt.name] = ("AGENT", stmt.span)
        self._agents[stmt.name] = AgentSymbol(name=stmt.name, role=stmt.role, span=stmt.span)

    def _analyze_task_decl(self, stmt: TaskDecl) -> None:
        if not self._check_domain_decl_placement("TASK", stmt.span):
            return

        if stmt.name in BUILTIN_TASK_FUNCTIONS:
            self._error(
                "E-SEM-02",
                f"TASK '{stmt.name}' cannot reuse built-in function name '{stmt.name}'.",
                stmt.span,
            )
            return

        if stmt.name in self._global_names:
            prev_kind, prev_span = self._global_names[stmt.name]
            self._error(
                "E-SEM-02",
                f"Duplicate global declaration '{stmt.name}' "
                f"(previously declared as {prev_kind} at line {prev_span.line}).",
                stmt.span,
            )
            return

        # Verify referenced Agent exists (and was declared prior to this TASK)
        if stmt.agent_name not in self._agents:
            self._error(
                "E-DOM-01",
                f"Task '{stmt.name}' references undefined agent '{stmt.agent_name}'.",
                stmt.span,
                hint=f"Declare 'AGENT {stmt.agent_name};' before this TASK.",
            )

        seen_depends = False
        seen_retry = False
        seen_simulate = False
        inline_deps: list[str] = []

        for clause in stmt.clauses:
            if isinstance(clause, DependsClause):
                if seen_depends:
                    self._error(
                        "E-DOM-04",
                        f"Duplicate DEPENDS clause in TASK '{stmt.name}'.",
                        clause.span,
                    )
                    continue
                seen_depends = True
                for dep_name in clause.dependencies:
                    if dep_name == stmt.name:
                        # Self-dependency: record edge so DAG check reports E-DOM-03
                        inline_deps.append(dep_name)
                    elif dep_name not in self._tasks:
                        self._error(
                            "E-DOM-02",
                            f"Task '{stmt.name}' depends on undefined task '{dep_name}'.",
                            clause.span,
                            hint=f"Declare 'TASK {dep_name} WITH ...;' before referencing it.",
                        )
                    else:
                        inline_deps.append(dep_name)

            elif isinstance(clause, RetryClause):
                if seen_retry:
                    self._error(
                        "E-DOM-04",
                        f"Duplicate RETRY clause in TASK '{stmt.name}'.",
                        clause.span,
                    )
                    continue
                seen_retry = True
                self._validate_non_negative_int_param(clause.count, "RETRY")

            elif isinstance(clause, SimulateClause):
                if seen_simulate:
                    self._error(
                        "E-DOM-04",
                        f"Duplicate SIMULATE clause in TASK '{stmt.name}'.",
                        clause.span,
                    )
                    continue
                seen_simulate = True
                if isinstance(clause.spec, SimulateFailTimesSpec):
                    self._validate_non_negative_int_param(clause.spec.times, "FAIL_TIMES")
                elif isinstance(clause.spec, SimulateOutcomeSpec):
                    pass

        self._global_names[stmt.name] = ("TASK", stmt.span)
        self._tasks[stmt.name] = TaskSymbol(
            name=stmt.name,
            agent_name=stmt.agent_name,
            dependencies=tuple(inline_deps),
            has_retry=seen_retry,
            has_simulate=seen_simulate,
            span=stmt.span,
        )
        self._task_deps[stmt.name] = []
        for dep_name in inline_deps:
            self._add_dependency_edge(prerequisite=dep_name, dependent=stmt.name, span=stmt.span)

    def _validate_non_negative_int_param(self, expr: Expr, clause_name: str) -> None:
        """Validate RETRY / FAIL_TIMES expression type and compile-time constants (Issue G)."""
        expr_type = self._analyze_expr(expr, value_required=True)
        if expr_type not in (ValueType.NUMBER, ValueType.DYNAMIC, ValueType.ERROR):
            self._error(
                "E-SEM-03",
                f"{clause_name} expects a NUMBER expression, got {expr_type.value}.",
                expr.span,
            )
            return

        const_val = _eval_const_number(expr)
        if const_val is not None:
            if const_val < 0 or not const_val.is_integer():
                self._error(
                    "E-DOM-04",
                    f"{clause_name} requires a non-negative integer, got constant value {const_val:g}.",
                    expr.span,
                    hint=f"Use a non-negative integer (0, 1, 2, ...) for {clause_name}.",
                )

    def _analyze_depends_stmt(self, stmt: DependsStmt) -> None:
        if not self._check_domain_decl_placement("DEPENDS", stmt.span):
            return

        target_valid = True
        if stmt.task_name not in self._tasks:
            self._error(
                "E-DOM-02",
                f"DEPENDS references undefined task '{stmt.task_name}'.",
                stmt.span,
                hint=f"Declare 'TASK {stmt.task_name} WITH ...;' before DEPENDS.",
            )
            target_valid = False

        for dep_name in stmt.dependencies:
            if dep_name not in self._tasks:
                self._error(
                    "E-DOM-02",
                    f"DEPENDS references undefined prerequisite task '{dep_name}'.",
                    stmt.span,
                    hint=f"Declare 'TASK {dep_name} WITH ...;' before DEPENDS.",
                )
            elif target_valid:
                self._add_dependency_edge(
                    prerequisite=dep_name,
                    dependent=stmt.task_name,
                    span=stmt.span,
                )

    def _analyze_after_stmt(self, stmt: AfterStmt) -> None:
        if not self._check_domain_decl_placement("AFTER", stmt.span):
            return

        if stmt.task_name not in self._tasks:
            self._error(
                "E-DOM-02",
                f"AFTER hook references undefined task '{stmt.task_name}'.",
                stmt.span,
                hint=f"Declare 'TASK {stmt.task_name} WITH ...;' before this AFTER hook.",
            )
        else:
            self._after_hooks.append(
                AfterHookSymbol(
                    task_name=stmt.task_name,
                    outcome=stmt.outcome,
                    span=stmt.span,
                )
            )

        # Analyze hook body in a new block scope (outside any FUNCTION)
        prev_return_ctx = self._return_ctx
        self._return_ctx = None
        self._analyze_block(stmt.body)
        self._return_ctx = prev_return_ctx

    def _analyze_run_stmt(self, stmt: RunStmt) -> None:
        if self._scope_depth == 0:
            self._execution_started = True

        if stmt.task_name not in self._tasks:
            self._error(
                "E-DOM-02",
                f"RUN references undefined task '{stmt.task_name}'.",
                stmt.span,
                hint=f"Declare 'TASK {stmt.task_name} WITH ...;' before RUN.",
            )

    def _analyze_execute_workflow(self, stmt: ExecuteWorkflowStmt) -> None:
        _ = stmt
        if self._scope_depth == 0:
            self._execution_started = True

    def _add_dependency_edge(
        self,
        prerequisite: str,
        dependent: str,
        span: SourceSpan,
    ) -> None:
        key = (prerequisite, dependent)
        if key in self._edge_keys:
            return
        self._edge_keys.add(key)
        self._dependency_edges.append(
            DependencyEdge(prerequisite=prerequisite, dependent=dependent, span=span)
        )
        self._task_deps.setdefault(dependent, []).append(prerequisite)

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    def _analyze_expr(self, expr: Expr, *, value_required: bool) -> ValueType:
        match expr:
            case LiteralExpr(value=val):
                if isinstance(val, bool):
                    return ValueType.BOOLEAN
                if isinstance(val, (int, float)):
                    return ValueType.NUMBER
                return ValueType.STRING

            case GroupingExpr(expression=inner):
                return self._analyze_expr(inner, value_required=value_required)

            case IdentifierExpr(name=name, span=span):
                return self._analyze_identifier(name, span)

            case UnaryExpr(operator=op, operand=operand, span=span):
                return self._analyze_unary(op, operand, span)

            case BinaryExpr(left=left, operator=op, right=right, span=span):
                return self._analyze_binary(left, op, right, span)

            case CallExpr():
                return self._analyze_call(expr, value_required=value_required)

    def _analyze_identifier(self, name: str, span: SourceSpan) -> ValueType:
        var_sym = self._lookup_var(name)
        if var_sym is not None:
            return var_sym.value_type

        if name in self._tasks:
            self._error(
                "E-SEM-03",
                f"Domain entity '{name}' (Task) cannot be used as a general expression value.",
                span,
                hint="Tasks are only referenced by name in DEPENDS, AFTER, RUN, or STATUS/SUCCEEDED/FAILED/ATTEMPTS.",
            )
            return ValueType.ERROR

        if name in self._agents:
            self._error(
                "E-SEM-03",
                f"Domain entity '{name}' (Agent) cannot be used as a general expression value.",
                span,
                hint="Agents are only referenced in 'TASK <name> WITH <agent>'.",
            )
            return ValueType.ERROR

        if name in self._functions or name in BUILTIN_TASK_FUNCTIONS:
            self._error(
                "E-SEM-03",
                f"Function '{name}' cannot be used as a value without calling it.",
                span,
                hint=f"Call the function with parentheses: {name}(...).",
            )
            return ValueType.ERROR

        self._error(
            "E-SEM-01",
            f"Undefined identifier '{name}'.",
            span,
        )
        return ValueType.ERROR

    def _analyze_unary(self, op: str, operand: Expr, span: SourceSpan) -> ValueType:
        operand_type = self._analyze_expr(operand, value_required=True)
        if operand_type == ValueType.ERROR:
            return ValueType.ERROR

        if op == "-":
            if operand_type in (ValueType.NUMBER, ValueType.DYNAMIC):
                return ValueType.NUMBER
            self._error(
                "E-SEM-03",
                f"Unary '-' requires NUMBER operand, got {operand_type.value}.",
                span,
            )
            return ValueType.ERROR

        if op == "NOT":
            if operand_type in (ValueType.BOOLEAN, ValueType.DYNAMIC):
                return ValueType.BOOLEAN
            self._error(
                "E-SEM-03",
                f"Unary 'NOT' requires BOOLEAN operand, got {operand_type.value}.",
                span,
            )
            return ValueType.ERROR

        return ValueType.ERROR

    def _analyze_binary(
        self,
        left: Expr,
        op: str,
        right: Expr,
        span: SourceSpan,
    ) -> ValueType:
        left_type = self._analyze_expr(left, value_required=True)
        right_type = self._analyze_expr(right, value_required=True)

        if left_type == ValueType.ERROR or right_type == ValueType.ERROR:
            return ValueType.ERROR

        if left_type == ValueType.VOID or right_type == ValueType.VOID:
            self._error(
                "E-SEM-03",
                f"Operator '{op}' cannot be applied to a VOID expression.",
                span,
            )
            return ValueType.ERROR

        if op == "+":
            if left_type == ValueType.NUMBER and right_type == ValueType.NUMBER:
                return ValueType.NUMBER
            if left_type == ValueType.STRING and right_type == ValueType.STRING:
                return ValueType.STRING
            if left_type == ValueType.DYNAMIC and right_type in (
                ValueType.NUMBER,
                ValueType.STRING,
            ):
                return right_type
            if right_type == ValueType.DYNAMIC and left_type in (
                ValueType.NUMBER,
                ValueType.STRING,
            ):
                return left_type
            if left_type == ValueType.DYNAMIC and right_type == ValueType.DYNAMIC:
                return ValueType.DYNAMIC
            self._error(
                "E-SEM-03",
                f"Operator '+' requires two NUMBERs or two STRINGs, got "
                f"{left_type.value} and {right_type.value}.",
                span,
            )
            return ValueType.ERROR

        if op in ("-", "*", "/", "%"):
            if left_type in (ValueType.NUMBER, ValueType.DYNAMIC) and right_type in (
                ValueType.NUMBER,
                ValueType.DYNAMIC,
            ):
                return ValueType.NUMBER
            self._error(
                "E-SEM-03",
                f"Arithmetic operator '{op}' requires NUMBER operands, got "
                f"{left_type.value} and {right_type.value}.",
                span,
            )
            return ValueType.ERROR

        if op in ("<", "<=", ">", ">="):
            if left_type in (ValueType.NUMBER, ValueType.DYNAMIC) and right_type in (
                ValueType.NUMBER,
                ValueType.DYNAMIC,
            ):
                return ValueType.BOOLEAN
            self._error(
                "E-SEM-03",
                f"Comparison operator '{op}' requires NUMBER operands, got "
                f"{left_type.value} and {right_type.value}.",
                span,
            )
            return ValueType.ERROR

        if op in ("==", "!="):
            if (
                left_type == right_type
                or left_type == ValueType.DYNAMIC
                or right_type == ValueType.DYNAMIC
            ):
                return ValueType.BOOLEAN
            self._error(
                "E-SEM-03",
                f"Equality operator '{op}' requires matching operand types, got "
                f"{left_type.value} and {right_type.value}.",
                span,
            )
            return ValueType.ERROR

        if op in ("AND", "OR"):
            if left_type in (ValueType.BOOLEAN, ValueType.DYNAMIC) and right_type in (
                ValueType.BOOLEAN,
                ValueType.DYNAMIC,
            ):
                return ValueType.BOOLEAN
            self._error(
                "E-SEM-03",
                f"Logical operator '{op}' requires BOOLEAN operands, got "
                f"{left_type.value} and {right_type.value}.",
                span,
            )
            return ValueType.ERROR

        return ValueType.ERROR

    def _analyze_call(self, call: CallExpr, *, value_required: bool) -> ValueType:
        # 1. Contextual special-form resolution for built-in task query functions (Issue A)
        if call.callee in BUILTIN_TASK_FUNCTIONS:
            expected_return = BUILTIN_TASK_FUNCTIONS[call.callee]
            if len(call.arguments) != 1:
                self._error(
                    "E-SEM-04",
                    f"Built-in function '{call.callee}' expects exactly 1 argument, "
                    f"got {len(call.arguments)}.",
                    call.span,
                )
                return expected_return

            arg = call.arguments[0]
            if not isinstance(arg, IdentifierExpr):
                self._error(
                    "E-DOM-02",
                    f"Built-in function '{call.callee}' requires a direct Task identifier, "
                    "not a literal or expression.",
                    arg.span,
                    hint=f"Pass the task name directly, e.g. {call.callee}(MyTask).",
                )
                return expected_return

            if arg.name not in self._tasks:
                self._error(
                    "E-DOM-02",
                    f"Built-in function '{call.callee}' references undefined task '{arg.name}'.",
                    arg.span,
                    hint=f"Declare 'TASK {arg.name} WITH ...;' before calling {call.callee}({arg.name}).",
                )
                return expected_return

            return expected_return

        # 2. User-defined function call
        func_entry = self._functions.get(call.callee)
        if func_entry is None:
            # Check if callee refers to a non-function symbol (variable, agent, task)
            if (
                self._lookup_var(call.callee) is not None
                or call.callee in self._agents
                or call.callee in self._tasks
            ):
                self._error(
                    "E-SEM-04",
                    f"'{call.callee}' is not a function and cannot be called.",
                    call.span,
                )
            else:
                self._error(
                    "E-SEM-01",
                    f"Undefined function '{call.callee}'.",
                    call.span,
                )
            for arg in call.arguments:
                self._analyze_expr(arg, value_required=True)
            return ValueType.ERROR

        if len(call.arguments) != len(func_entry.parameters):
            self._error(
                "E-SEM-04",
                f"Function '{call.callee}' expects {len(func_entry.parameters)} argument(s), "
                f"got {len(call.arguments)}.",
                call.span,
            )

        for arg, param in zip(call.arguments, func_entry.parameters):
            arg_type = self._analyze_expr(arg, value_required=True)
            if arg_type == ValueType.VOID:
                self._error(
                    "E-SEM-03",
                    f"Cannot pass a VOID expression as argument '{param.name}' "
                    f"to function '{call.callee}'.",
                    arg.span,
                )
            elif not _types_compatible(param.value_type, arg_type):
                self._error(
                    "E-SEM-03",
                    f"Argument '{param.name}' of function '{call.callee}' expects "
                    f"{param.value_type.value}, got {arg_type.value}.",
                    arg.span,
                )

        # Analyze any extra arguments beyond declared arity so nested errors aren't missed
        for extra_arg in call.arguments[len(func_entry.parameters) :]:
            self._analyze_expr(extra_arg, value_required=True)

        if func_entry.analyzed and func_entry.return_type is not None:
            return func_entry.return_type

        if not func_entry.analyzing:
            self._deferred_void_checks.append(
                _DeferredVoidCheck(
                    callee=call.callee,
                    span=call.span,
                    value_required=value_required,
                )
            )
        return ValueType.DYNAMIC

    def _resolve_deferred_void_checks(self) -> None:
        """Validate forward calls to hoisted functions once all return types are known."""
        for check in self._deferred_void_checks:
            if not check.value_required:
                continue
            entry = self._functions.get(check.callee)
            if entry is not None and entry.return_type == ValueType.VOID:
                self._error(
                    "E-SEM-03",
                    f"Function '{check.callee}' has VOID return type and cannot be used "
                    "in a value expression.",
                    check.span,
                    hint="Call VOID functions as standalone statements only.",
                )

    # ------------------------------------------------------------------
    # Pass 3: Static DAG Cycle Detection (3-Color DFS)
    # ------------------------------------------------------------------

    def _pass3_validate_dag(self) -> None:
        """Detect circular dependencies in the task DEPENDS graph via 3-color DFS."""
        # Build execution-order adjacency list: prerequisite -> list[(dependent, edge_span)]
        adj: dict[str, list[tuple[str, SourceSpan]]] = {name: [] for name in self._tasks}
        for edge in self._dependency_edges:
            if edge.prerequisite in adj and edge.dependent in adj:
                adj[edge.prerequisite].append((edge.dependent, edge.span))

        color: dict[str, _DFSColor] = {name: _DFSColor.UNVISITED for name in self._tasks}
        stack: list[str] = []
        reported_cycles: set[tuple[str, ...]] = set()

        def dfs(node: str) -> None:
            color[node] = _DFSColor.VISITING
            stack.append(node)
            for nxt, edge_span in adj[node]:
                if color[nxt] == _DFSColor.VISITING:
                    cycle_start = stack.index(nxt)
                    cycle_nodes = stack[cycle_start:] + [nxt]
                    canonical = tuple(sorted(stack[cycle_start:]))
                    if canonical not in reported_cycles:
                        reported_cycles.add(canonical)
                        cycle_str = " -> ".join(cycle_nodes)
                        self._error(
                            "E-DOM-03",
                            f"Circular dependency detected in workflow DAG: {cycle_str}.",
                            edge_span,
                            hint="Remove or break one of the DEPENDS edges in the cycle.",
                        )
                elif color[nxt] == _DFSColor.UNVISITED:
                    dfs(nxt)
            stack.pop()
            color[node] = _DFSColor.VISITED

        for task_name in self._tasks:
            if color[task_name] == _DFSColor.UNVISITED:
                dfs(task_name)

    # ------------------------------------------------------------------
    # Scope & Model Construction Helpers
    # ------------------------------------------------------------------

    def _push_scope(self) -> None:
        self._scopes.append({})
        self._scope_depth += 1

    def _pop_scope(self) -> None:
        self._scopes.pop()
        self._scope_depth -= 1

    def _lookup_var(self, name: str) -> VarSymbol | None:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        return None

    def _build_model(self) -> SemanticModel:
        final_tasks: dict[str, TaskSymbol] = {}
        dependencies: dict[str, tuple[str, ...]] = {}
        dependents_lists: dict[str, list[str]] = {name: [] for name in self._tasks}

        for name, sym in self._tasks.items():
            deps = tuple(self._task_deps.get(name, ()))
            dependencies[name] = deps
            final_tasks[name] = TaskSymbol(
                name=sym.name,
                agent_name=sym.agent_name,
                dependencies=deps,
                has_retry=sym.has_retry,
                has_simulate=sym.has_simulate,
                span=sym.span,
            )

        for edge in self._dependency_edges:
            if edge.prerequisite in dependents_lists:
                dependents_lists[edge.prerequisite].append(edge.dependent)

        final_funcs: dict[str, FuncSymbol] = {
            name: FuncSymbol(
                name=entry.name,
                parameters=entry.parameters,
                return_type=entry.return_type or ValueType.VOID,
                span=entry.span,
            )
            for name, entry in self._functions.items()
        }

        return SemanticModel(
            agents=dict(self._agents),
            tasks=final_tasks,
            variables=dict(self._global_vars),
            functions=final_funcs,
            dependency_edges=tuple(self._dependency_edges),
            dependencies=dependencies,
            dependents={k: tuple(v) for k, v in dependents_lists.items()},
            after_hooks=tuple(self._after_hooks),
        )


# ----------------------------------------------------------------------
# Pure Static Helpers
# ----------------------------------------------------------------------


def _types_compatible(expected: ValueType, actual: ValueType) -> bool:
    if expected in (ValueType.DYNAMIC, ValueType.ERROR):
        return True
    if actual in (ValueType.DYNAMIC, ValueType.ERROR):
        return True
    return expected == actual


def _guarantees_return(block: Block) -> bool:
    """Return True iff every control-flow path through `block` executes a RETURN."""
    for stmt in block.statements:
        if isinstance(stmt, ReturnStmt):
            return True
        if isinstance(stmt, IfStmt):
            if (
                stmt.else_branch is not None
                and _guarantees_return(stmt.then_branch)
                and _guarantees_return(stmt.else_branch)
            ):
                return True
    return False


def _eval_const_number(expr: Expr) -> float | None:
    """Evaluate a pure compile-time numeric constant expression, or return None."""
    match expr:
        case LiteralExpr(value=val):
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
            return None
        case GroupingExpr(expression=inner):
            return _eval_const_number(inner)
        case UnaryExpr(operator="-", operand=operand):
            inner_val = _eval_const_number(operand)
            return -inner_val if inner_val is not None else None
        case BinaryExpr(left=left, operator=op, right=right):
            lval = _eval_const_number(left)
            rval = _eval_const_number(right)
            if lval is None or rval is None:
                return None
            if op == "+":
                return lval + rval
            if op == "-":
                return lval - rval
            if op == "*":
                return lval * rval
            if op == "/":
                return None if rval == 0 else lval / rval
            if op == "%":
                return None if rval == 0 else lval % rval
            return None
        case _:
            return None


def analyze(program: Program) -> AnalysisResult:
    """Run semantic analysis and static DAG validation on a parsed Program AST."""
    return SemanticAnalyzer(program).analyze()
