"""Hand-written Recursive Descent Parser for AgentFlow (.awf)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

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
    DomainStmt,
    ExecuteWorkflowStmt,
    Expr,
    ExprStmt,
    FunctionDecl,
    GroupingExpr,
    IdentifierExpr,
    IfStmt,
    LiteralExpr,
    Parameter,
    PrintStmt,
    Program,
    RepeatStmt,
    RetryClause,
    ReturnStmt,
    RunStmt,
    SimulateClause,
    SimulateFailTimesSpec,
    SimulateOutcomeSpec,
    SimulateSpec,
    Stmt,
    TaskClause,
    TaskDecl,
    UnaryExpr,
    VariableDecl,
    WhileStmt,
)
from agentflow.diagnostics import Diagnostic, Severity, SourceSpan
from agentflow.tokens import Token, TokenType

_SYNC_KEYWORDS: frozenset[TokenType] = frozenset(
    {
        TokenType.KW_FUNCTION,
        TokenType.KW_LET,
        TokenType.KW_SET,
        TokenType.KW_IF,
        TokenType.KW_WHILE,
        TokenType.KW_REPEAT,
        TokenType.KW_PRINT,
        TokenType.KW_RETURN,
        TokenType.KW_AGENT,
        TokenType.KW_TASK,
        TokenType.KW_DEPENDS,
        TokenType.KW_AFTER,
        TokenType.KW_RUN,
        TokenType.KW_EXECUTE,
    }
)

_TYPE_TOKENS: frozenset[TokenType] = frozenset(
    {
        TokenType.KW_NUMBER,
        TokenType.KW_STRING,
        TokenType.KW_BOOLEAN,
    }
)

_DOMAIN_START_TOKENS: frozenset[TokenType] = frozenset(
    {
        TokenType.KW_AGENT,
        TokenType.KW_TASK,
        TokenType.KW_DEPENDS,
        TokenType.KW_AFTER,
        TokenType.KW_RUN,
        TokenType.KW_EXECUTE,
    }
)


class _ParseError(Exception):
    """Internal control-flow signal for panic-mode syntax error recovery."""


@dataclass(frozen=True)
class ParseResult:
    """Output of syntax analysis: root Program AST and collected diagnostics."""

    program: Program
    diagnostics: list[Diagnostic]

    @property
    def ok(self) -> bool:
        """Return True when parsing produced no errors."""
        return not any(d.severity == Severity.ERROR for d in self.diagnostics)


class Parser:
    """Hand-written LL(1)/LL(2) Recursive Descent Parser for AgentFlow."""

    def __init__(self, tokens: Sequence[Token], filename: str = "<stdin>") -> None:
        self._tokens: Sequence[Token] = tokens
        self._filename: str = filename
        self._pos: int = 0
        self._diagnostics: list[Diagnostic] = []

    def parse(self) -> ParseResult:
        """Parse the complete token stream into a Program AST."""
        program = self._parse_program()
        return ParseResult(program=program, diagnostics=self._diagnostics)

    # ------------------------------------------------------------------
    # Token cursor & error helpers
    # ------------------------------------------------------------------

    def _peek(self, lookahead: int = 0) -> Token:
        idx = self._pos + lookahead
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _previous(self) -> Token:
        return self._tokens[self._pos - 1]

    def _is_at_end(self) -> bool:
        return self._peek().kind == TokenType.EOF

    def _check(self, kind: TokenType) -> bool:
        return self._peek().kind == kind

    def _advance(self) -> Token:
        if not self._is_at_end():
            self._pos += 1
        return self._previous()

    def _match(self, *kinds: TokenType) -> bool:
        for kind in kinds:
            if self._check(kind):
                self._advance()
                return True
        return False

    def _span_from_token(self, tok: Token) -> SourceSpan:
        return SourceSpan(
            file=self._filename,
            line=tok.line,
            column=tok.column,
            length=max(1, len(tok.lexeme)),
            offset=tok.offset,
        )

    def _span_between(self, start: Token, end: Token) -> SourceSpan:
        end_pos = end.offset + max(1, len(end.lexeme))
        length = max(1, end_pos - start.offset)
        return SourceSpan(
            file=self._filename,
            line=start.line,
            column=start.column,
            length=length,
            offset=start.offset,
        )

    def _error(
        self,
        code: str,
        message: str,
        token: Token,
        hint: str | None = None,
    ) -> _ParseError:
        self._diagnostics.append(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                span=self._span_from_token(token),
                hint=hint,
            )
        )
        return _ParseError()

    def _expect(
        self,
        kind: TokenType,
        code: str,
        message: str,
        hint: str | None = None,
    ) -> Token:
        if self._check(kind):
            return self._advance()
        raise self._error(code, message, self._peek(), hint=hint)

    def _synchronize(self) -> None:
        """Advance past malformed tokens to the next safe statement boundary."""
        if not self._is_at_end():
            self._advance()

        while not self._is_at_end():
            if self._previous().kind == TokenType.SEMICOLON:
                return
            if self._peek().kind in _SYNC_KEYWORDS or self._peek().kind == TokenType.RBRACE:
                return
            self._advance()

    # ------------------------------------------------------------------
    # Grammar Non-Terminals — Section A: Base Grammar
    # ------------------------------------------------------------------

    def _parse_program(self) -> Program:
        """program ::= declaration* EOF ;"""
        start_tok = self._peek()
        declarations: list[Decl] = []

        while not self._is_at_end():
            try:
                declarations.append(self._parse_declaration())
            except _ParseError:
                self._synchronize()

        end_tok = self._peek()
        return Program(
            declarations=tuple(declarations),
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_declaration(self) -> Decl:
        """declaration ::= function_decl | statement ;"""
        if self._check(TokenType.KW_FUNCTION):
            return self._parse_function_decl()
        return self._parse_statement()

    def _parse_function_decl(self) -> FunctionDecl:
        """function_decl ::= 'FUNCTION' IDENTIFIER '(' parameters? ')' block ;"""
        start_tok = self._expect(
            TokenType.KW_FUNCTION,
            "E-SYN-03",
            "Expected 'FUNCTION' keyword.",
        )
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-03",
            f"Expected function name after 'FUNCTION', got '{self._peek().lexeme}'.",
            hint="Syntax: FUNCTION myFunc(param : NUMBER) { ... }",
        )
        self._expect(
            TokenType.LPAREN,
            "E-SYN-01",
            f"Expected '(' after function name '{name_tok.lexeme}'.",
        )
        params: tuple[Parameter, ...] = ()
        if not self._check(TokenType.RPAREN):
            params = self._parse_parameters()
        self._expect(
            TokenType.RPAREN,
            "E-SYN-01",
            "Expected ')' after function parameter list.",
        )
        body = self._parse_block()
        return FunctionDecl(
            name=name_tok.lexeme,
            parameters=params,
            body=body,
            span=self._span_between(start_tok, self._previous()),
        )

    def _parse_parameters(self) -> tuple[Parameter, ...]:
        """parameters ::= parameter ( ',' parameter )* ;"""
        params: list[Parameter] = [self._parse_parameter()]
        while self._match(TokenType.COMMA):
            params.append(self._parse_parameter())
        return tuple(params)

    def _parse_parameter(self) -> Parameter:
        """parameter ::= IDENTIFIER ( ':' type )? ;"""
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-03",
            f"Expected parameter name, got '{self._peek().lexeme}'.",
        )
        type_name: str | None = None
        if self._match(TokenType.COLON):
            type_tok = self._parse_type()
            type_name = type_tok.lexeme
        return Parameter(
            name=name_tok.lexeme,
            type_name=type_name,
            span=self._span_between(name_tok, self._previous()),
        )

    def _parse_type(self) -> Token:
        """type ::= 'NUMBER' | 'STRING' | 'BOOLEAN' ;"""
        tok = self._peek()
        if tok.kind in _TYPE_TOKENS:
            return self._advance()
        raise self._error(
            "E-SYN-03",
            f"Expected primitive type (NUMBER, STRING, BOOLEAN), got '{tok.lexeme}'.",
            tok,
            hint="Valid base types are NUMBER, STRING, and BOOLEAN.",
        )

    def _parse_block(self) -> Block:
        """block ::= '{' statement* '}' ;"""
        start_tok = self._expect(
            TokenType.LBRACE,
            "E-SYN-01",
            f"Expected '{{' to start block, got '{self._peek().lexeme}'.",
        )
        stmts: list[Stmt] = []
        while not self._check(TokenType.RBRACE) and not self._is_at_end():
            try:
                stmts.append(self._parse_statement())
            except _ParseError:
                self._synchronize()

        end_tok = self._expect(
            TokenType.RBRACE,
            "E-SYN-01",
            "Expected '}' to close block.",
        )
        return Block(
            statements=tuple(stmts),
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_statement(self) -> Stmt:
        """statement ::= variable_decl | assignment | if_statement
                       | while_statement | repeat_statement | print_statement
                       | return_statement | expression_statement
                       | domain_statement ;"""
        kind = self._peek().kind
        if kind == TokenType.KW_LET:
            return self._parse_variable_decl()
        if kind == TokenType.KW_SET:
            return self._parse_assignment()
        if kind == TokenType.KW_IF:
            return self._parse_if_statement()
        if kind == TokenType.KW_WHILE:
            return self._parse_while_statement()
        if kind == TokenType.KW_REPEAT:
            return self._parse_repeat_statement()
        if kind == TokenType.KW_PRINT:
            return self._parse_print_statement()
        if kind == TokenType.KW_RETURN:
            return self._parse_return_statement()
        if kind in _DOMAIN_START_TOKENS:
            return self._parse_domain_statement()
        if kind == TokenType.IDENTIFIER and self._peek(1).kind == TokenType.LPAREN:
            return self._parse_expression_statement()

        tok = self._peek()
        raise self._error(
            "E-SYN-03",
            f"Unexpected token '{tok.lexeme}' at start of statement.",
            tok,
            hint="Start a statement with a valid keyword (LET, SET, IF, AGENT, TASK, RUN, ...) or function call.",
        )

    def _parse_variable_decl(self) -> VariableDecl:
        """variable_decl ::= 'LET' IDENTIFIER ( ':' type )? '=' expression ';' ;"""
        start_tok = self._expect(TokenType.KW_LET, "E-SYN-03", "Expected 'LET'.")
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-03",
            f"Expected variable name after 'LET', got '{self._peek().lexeme}'.",
        )
        type_name: str | None = None
        if self._match(TokenType.COLON):
            type_name = self._parse_type().lexeme
        self._expect(
            TokenType.EQUAL,
            "E-SYN-03",
            f"Expected '=' in variable declaration for '{name_tok.lexeme}'.",
        )
        initializer = self._parse_expression()
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after variable declaration.",
        )
        return VariableDecl(
            name=name_tok.lexeme,
            type_name=type_name,
            initializer=initializer,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_assignment(self) -> AssignmentStmt:
        """assignment ::= 'SET' IDENTIFIER '=' expression ';' ;"""
        start_tok = self._expect(TokenType.KW_SET, "E-SYN-03", "Expected 'SET'.")
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-03",
            f"Expected variable name after 'SET', got '{self._peek().lexeme}'.",
        )
        self._expect(
            TokenType.EQUAL,
            "E-SYN-03",
            f"Expected '=' after '{name_tok.lexeme}' in SET statement.",
        )
        value = self._parse_expression()
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after SET statement.",
        )
        return AssignmentStmt(
            name=name_tok.lexeme,
            value=value,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_if_statement(self) -> IfStmt:
        """if_statement ::= 'IF' '(' expression ')' block ( 'ELSE' block )? ;"""
        start_tok = self._expect(TokenType.KW_IF, "E-SYN-03", "Expected 'IF'.")
        self._expect(TokenType.LPAREN, "E-SYN-01", "Expected '(' after 'IF'.")
        condition = self._parse_expression()
        self._expect(TokenType.RPAREN, "E-SYN-01", "Expected ')' after IF condition.")
        then_branch = self._parse_block()
        else_branch: Block | None = None
        if self._match(TokenType.KW_ELSE):
            else_branch = self._parse_block()
        return IfStmt(
            condition=condition,
            then_branch=then_branch,
            else_branch=else_branch,
            span=self._span_between(start_tok, self._previous()),
        )

    def _parse_while_statement(self) -> WhileStmt:
        """while_statement ::= 'WHILE' '(' expression ')' block ;"""
        start_tok = self._expect(TokenType.KW_WHILE, "E-SYN-03", "Expected 'WHILE'.")
        self._expect(TokenType.LPAREN, "E-SYN-01", "Expected '(' after 'WHILE'.")
        condition = self._parse_expression()
        self._expect(
            TokenType.RPAREN, "E-SYN-01", "Expected ')' after WHILE condition."
        )
        body = self._parse_block()
        return WhileStmt(
            condition=condition,
            body=body,
            span=self._span_between(start_tok, self._previous()),
        )

    def _parse_repeat_statement(self) -> RepeatStmt:
        """repeat_statement ::= 'REPEAT' '(' expression ')' block ;"""
        start_tok = self._expect(TokenType.KW_REPEAT, "E-SYN-03", "Expected 'REPEAT'.")
        self._expect(TokenType.LPAREN, "E-SYN-01", "Expected '(' after 'REPEAT'.")
        count = self._parse_expression()
        self._expect(
            TokenType.RPAREN, "E-SYN-01", "Expected ')' after REPEAT count."
        )
        body = self._parse_block()
        return RepeatStmt(
            count=count,
            body=body,
            span=self._span_between(start_tok, self._previous()),
        )

    def _parse_print_statement(self) -> PrintStmt:
        """print_statement ::= 'PRINT' '(' expression ')' ';' ;"""
        start_tok = self._expect(TokenType.KW_PRINT, "E-SYN-03", "Expected 'PRINT'.")
        self._expect(TokenType.LPAREN, "E-SYN-01", "Expected '(' after 'PRINT'.")
        expr = self._parse_expression()
        self._expect(TokenType.RPAREN, "E-SYN-01", "Expected ')' after PRINT argument.")
        end_tok = self._expect(
            TokenType.SEMICOLON, "E-SYN-01", "Expected ';' after PRINT statement."
        )
        return PrintStmt(
            expression=expr,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_return_statement(self) -> ReturnStmt:
        """return_statement ::= 'RETURN' expression? ';' ;"""
        start_tok = self._expect(TokenType.KW_RETURN, "E-SYN-03", "Expected 'RETURN'.")
        value: Expr | None = None
        if not self._check(TokenType.SEMICOLON):
            value = self._parse_expression()
        end_tok = self._expect(
            TokenType.SEMICOLON, "E-SYN-01", "Expected ';' after RETURN statement."
        )
        return ReturnStmt(
            value=value,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_expression_statement(self) -> ExprStmt:
        """expression_statement ::= function_call ';' ;"""
        start_tok = self._peek()
        call = self._parse_function_call()
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after function call statement.",
        )
        return ExprStmt(
            call=call,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_function_call(self) -> CallExpr:
        """function_call ::= IDENTIFIER '(' arguments? ')' ;"""
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-03",
            "Expected function name.",
        )
        self._expect(
            TokenType.LPAREN,
            "E-SYN-01",
            f"Expected '(' after function name '{name_tok.lexeme}'.",
        )
        args: tuple[Expr, ...] = ()
        if not self._check(TokenType.RPAREN):
            args = self._parse_arguments()
        end_tok = self._expect(
            TokenType.RPAREN,
            "E-SYN-01",
            "Expected ')' after function call arguments.",
        )
        return CallExpr(
            callee=name_tok.lexeme,
            arguments=args,
            span=self._span_between(name_tok, end_tok),
        )

    def _parse_arguments(self) -> tuple[Expr, ...]:
        """arguments ::= expression ( ',' expression )* ;"""
        args: list[Expr] = [self._parse_expression()]
        while self._match(TokenType.COMMA):
            args.append(self._parse_expression())
        return tuple(args)

    # ------------------------------------------------------------------
    # Grammar Non-Terminals — Section B: Expression Precedence Hierarchy
    # ------------------------------------------------------------------

    def _parse_expression(self) -> Expr:
        """expression ::= logical_or ;"""
        return self._parse_logical_or()

    def _parse_logical_or(self) -> Expr:
        """logical_or ::= logical_and ( 'OR' logical_and )* ;"""
        expr = self._parse_logical_and()
        while self._match(TokenType.OP_OR):
            op_tok = self._previous()
            right = self._parse_logical_and()
            expr = BinaryExpr(
                left=expr,
                operator=op_tok.lexeme,
                right=right,
                span=SourceSpan(
                    file=self._filename,
                    line=expr.span.line,
                    column=expr.span.column,
                    length=max(1, (right.span.offset + right.span.length) - expr.span.offset),
                    offset=expr.span.offset,
                ),
            )
        return expr

    def _parse_logical_and(self) -> Expr:
        """logical_and ::= equality ( 'AND' equality )* ;"""
        expr = self._parse_equality()
        while self._match(TokenType.OP_AND):
            op_tok = self._previous()
            right = self._parse_equality()
            expr = BinaryExpr(
                left=expr,
                operator=op_tok.lexeme,
                right=right,
                span=SourceSpan(
                    file=self._filename,
                    line=expr.span.line,
                    column=expr.span.column,
                    length=max(1, (right.span.offset + right.span.length) - expr.span.offset),
                    offset=expr.span.offset,
                ),
            )
        return expr

    def _parse_equality(self) -> Expr:
        """equality ::= comparison ( ( '==' | '!=' ) comparison )* ;"""
        expr = self._parse_comparison()
        while self._match(TokenType.EQ_EQ, TokenType.BANG_EQ):
            op_tok = self._previous()
            right = self._parse_comparison()
            expr = BinaryExpr(
                left=expr,
                operator=op_tok.lexeme,
                right=right,
                span=SourceSpan(
                    file=self._filename,
                    line=expr.span.line,
                    column=expr.span.column,
                    length=max(1, (right.span.offset + right.span.length) - expr.span.offset),
                    offset=expr.span.offset,
                ),
            )
        return expr

    def _parse_comparison(self) -> Expr:
        """comparison ::= additive ( ( '<' | '<=' | '>' | '>=' ) additive )* ;"""
        expr = self._parse_additive()
        while self._match(TokenType.LT, TokenType.LT_EQ, TokenType.GT, TokenType.GT_EQ):
            op_tok = self._previous()
            right = self._parse_additive()
            expr = BinaryExpr(
                left=expr,
                operator=op_tok.lexeme,
                right=right,
                span=SourceSpan(
                    file=self._filename,
                    line=expr.span.line,
                    column=expr.span.column,
                    length=max(1, (right.span.offset + right.span.length) - expr.span.offset),
                    offset=expr.span.offset,
                ),
            )
        return expr

    def _parse_additive(self) -> Expr:
        """additive ::= multiplicative ( ( '+' | '-' ) multiplicative )* ;"""
        expr = self._parse_multiplicative()
        while self._match(TokenType.PLUS, TokenType.MINUS):
            op_tok = self._previous()
            right = self._parse_multiplicative()
            expr = BinaryExpr(
                left=expr,
                operator=op_tok.lexeme,
                right=right,
                span=SourceSpan(
                    file=self._filename,
                    line=expr.span.line,
                    column=expr.span.column,
                    length=max(1, (right.span.offset + right.span.length) - expr.span.offset),
                    offset=expr.span.offset,
                ),
            )
        return expr

    def _parse_multiplicative(self) -> Expr:
        """multiplicative ::= unary ( ( '*' | '/' | '%' ) unary )* ;"""
        expr = self._parse_unary()
        while self._match(TokenType.STAR, TokenType.SLASH, TokenType.PERCENT):
            op_tok = self._previous()
            right = self._parse_unary()
            expr = BinaryExpr(
                left=expr,
                operator=op_tok.lexeme,
                right=right,
                span=SourceSpan(
                    file=self._filename,
                    line=expr.span.line,
                    column=expr.span.column,
                    length=max(1, (right.span.offset + right.span.length) - expr.span.offset),
                    offset=expr.span.offset,
                ),
            )
        return expr

    def _parse_unary(self) -> Expr:
        """unary ::= ( 'NOT' | '-' ) unary | primary ;"""
        if self._match(TokenType.OP_NOT, TokenType.MINUS):
            op_tok = self._previous()
            operand = self._parse_unary()
            return UnaryExpr(
                operator=op_tok.lexeme,
                operand=operand,
                span=SourceSpan(
                    file=self._filename,
                    line=op_tok.line,
                    column=op_tok.column,
                    length=max(1, (operand.span.offset + operand.span.length) - op_tok.offset),
                    offset=op_tok.offset,
                ),
            )
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        """primary ::= function_call | NUMBER_LITERAL | STRING_LITERAL
                     | BOOLEAN_LITERAL | IDENTIFIER | '(' expression ')' ;"""
        tok = self._peek()

        if tok.kind == TokenType.IDENTIFIER and self._peek(1).kind == TokenType.LPAREN:
            return self._parse_function_call()

        if tok.kind in (
            TokenType.NUMBER_LITERAL,
            TokenType.STRING_LITERAL,
            TokenType.BOOLEAN_LITERAL,
        ):
            self._advance()
            return LiteralExpr(value=tok.literal, span=self._span_from_token(tok))

        if tok.kind == TokenType.IDENTIFIER:
            self._advance()
            return IdentifierExpr(name=tok.lexeme, span=self._span_from_token(tok))

        if tok.kind == TokenType.LPAREN:
            start_tok = self._advance()
            inner = self._parse_expression()
            end_tok = self._expect(
                TokenType.RPAREN,
                "E-SYN-01",
                "Expected ')' after parenthesized expression.",
            )
            return GroupingExpr(
                expression=inner,
                span=self._span_between(start_tok, end_tok),
            )

        raise self._error(
            "E-SYN-02",
            f"Expected expression, got '{tok.lexeme or 'EOF'}'.",
            tok,
            hint="Provide a literal, identifier, function call, or parenthesized expression.",
        )

    # ------------------------------------------------------------------
    # Grammar Non-Terminals — Section C: Domain-Specific Statements
    # ------------------------------------------------------------------

    def _parse_domain_statement(self) -> DomainStmt:
        """domain_statement ::= agent_decl | task_decl | depends_statement
                              | after_statement | run_statement
                              | execute_workflow_stmt ;"""
        kind = self._peek().kind
        if kind == TokenType.KW_AGENT:
            return self._parse_agent_decl()
        if kind == TokenType.KW_TASK:
            return self._parse_task_decl()
        if kind == TokenType.KW_DEPENDS:
            return self._parse_depends_statement()
        if kind == TokenType.KW_AFTER:
            return self._parse_after_statement()
        if kind == TokenType.KW_RUN:
            return self._parse_run_statement()
        if kind == TokenType.KW_EXECUTE:
            return self._parse_execute_workflow_stmt()
        raise self._error(
            "E-SYN-04",
            f"Invalid domain statement starting with '{self._peek().lexeme}'.",
            self._peek(),
        )

    def _parse_agent_decl(self) -> AgentDecl:
        """agent_decl ::= 'AGENT' IDENTIFIER ( 'ROLE' STRING_LITERAL )? ';' ;"""
        start_tok = self._expect(TokenType.KW_AGENT, "E-SYN-04", "Expected 'AGENT'.")
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected agent name after 'AGENT', got '{self._peek().lexeme}'.",
        )
        role: str | None = None
        if self._match(TokenType.KW_ROLE):
            role_tok = self._expect(
                TokenType.STRING_LITERAL,
                "E-SYN-04",
                f"Expected string literal after 'ROLE', got '{self._peek().lexeme}'.",
                hint='Syntax: AGENT Researcher ROLE "Web Search";',
            )
            role = str(role_tok.literal)
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after AGENT declaration.",
        )
        return AgentDecl(
            name=name_tok.lexeme,
            role=role,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_task_decl(self) -> TaskDecl:
        """task_decl ::= 'TASK' IDENTIFIER 'WITH' IDENTIFIER task_clause* ';' ;"""
        start_tok = self._expect(TokenType.KW_TASK, "E-SYN-04", "Expected 'TASK'.")
        name_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected task name after 'TASK', got '{self._peek().lexeme}'.",
        )
        self._expect(
            TokenType.KW_WITH,
            "E-SYN-04",
            f"Expected 'WITH' after task name '{name_tok.lexeme}', got '{self._peek().lexeme}'.",
            hint="Syntax: TASK Search WITH Researcher;",
        )
        agent_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected agent name after 'WITH', got '{self._peek().lexeme}'.",
        )
        clauses: list[TaskClause] = []
        while self._peek().kind in (
            TokenType.KW_DEPENDS,
            TokenType.KW_RETRY,
            TokenType.KW_SIMULATE,
        ):
            clauses.append(self._parse_task_clause())

        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after TASK declaration.",
        )
        return TaskDecl(
            name=name_tok.lexeme,
            agent_name=agent_tok.lexeme,
            clauses=tuple(clauses),
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_task_clause(self) -> TaskClause:
        """task_clause ::= 'DEPENDS' '(' identifier_list ')'
                         | 'RETRY' expression
                         | 'SIMULATE' simulate_spec ;"""
        tok = self._peek()
        if tok.kind == TokenType.KW_DEPENDS:
            start_tok = self._advance()
            self._expect(
                TokenType.LPAREN,
                "E-SYN-01",
                "Expected '(' after 'DEPENDS' in TASK clause.",
            )
            deps = self._parse_identifier_list()
            end_tok = self._expect(
                TokenType.RPAREN,
                "E-SYN-01",
                "Expected ')' after DEPENDS task list.",
            )
            return DependsClause(
                dependencies=deps,
                span=self._span_between(start_tok, end_tok),
            )

        if tok.kind == TokenType.KW_RETRY:
            start_tok = self._advance()
            count = self._parse_expression()
            return RetryClause(
                count=count,
                span=SourceSpan(
                    file=self._filename,
                    line=start_tok.line,
                    column=start_tok.column,
                    length=max(1, (count.span.offset + count.span.length) - start_tok.offset),
                    offset=start_tok.offset,
                ),
            )

        if tok.kind == TokenType.KW_SIMULATE:
            start_tok = self._advance()
            spec = self._parse_simulate_spec()
            return SimulateClause(
                spec=spec,
                span=SourceSpan(
                    file=self._filename,
                    line=start_tok.line,
                    column=start_tok.column,
                    length=max(1, (spec.span.offset + spec.span.length) - start_tok.offset),
                    offset=start_tok.offset,
                ),
            )

        raise self._error(
            "E-SYN-04",
            f"Unexpected task clause token '{tok.lexeme}'.",
            tok,
        )

    def _parse_simulate_spec(self) -> SimulateSpec:
        """simulate_spec ::= 'SUCCESS' | 'FAILURE' | 'FAIL_TIMES' '(' expression ')' ;"""
        tok = self._peek()
        if tok.kind in (TokenType.KW_SUCCESS, TokenType.KW_FAILURE):
            self._advance()
            return SimulateOutcomeSpec(
                outcome=tok.lexeme,
                span=self._span_from_token(tok),
            )
        if tok.kind == TokenType.KW_FAIL_TIMES:
            start_tok = self._advance()
            self._expect(
                TokenType.LPAREN,
                "E-SYN-01",
                "Expected '(' after 'FAIL_TIMES'.",
            )
            times = self._parse_expression()
            end_tok = self._expect(
                TokenType.RPAREN,
                "E-SYN-01",
                "Expected ')' after FAIL_TIMES count.",
            )
            return SimulateFailTimesSpec(
                times=times,
                span=self._span_between(start_tok, end_tok),
            )
        raise self._error(
            "E-SYN-04",
            f"Expected SUCCESS, FAILURE, or FAIL_TIMES(...) after 'SIMULATE', got '{tok.lexeme}'.",
            tok,
            hint="Valid SIMULATE options: SUCCESS, FAILURE, FAIL_TIMES(n).",
        )

    def _parse_depends_statement(self) -> DependsStmt:
        """depends_statement ::= 'DEPENDS' IDENTIFIER 'ON' identifier_list ';' ;"""
        start_tok = self._expect(TokenType.KW_DEPENDS, "E-SYN-04", "Expected 'DEPENDS'.")
        task_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected task name after 'DEPENDS', got '{self._peek().lexeme}'.",
        )
        self._expect(
            TokenType.KW_ON,
            "E-SYN-04",
            f"Expected 'ON' after task name '{task_tok.lexeme}', got '{self._peek().lexeme}'.",
            hint="Syntax: DEPENDS Report ON Search, Analyze;",
        )
        deps = self._parse_identifier_list()
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after DEPENDS statement.",
        )
        return DependsStmt(
            task_name=task_tok.lexeme,
            dependencies=deps,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_after_statement(self) -> AfterStmt:
        """after_statement ::= 'AFTER' IDENTIFIER task_outcome block ;"""
        start_tok = self._expect(TokenType.KW_AFTER, "E-SYN-04", "Expected 'AFTER'.")
        task_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected task name after 'AFTER', got '{self._peek().lexeme}'.",
        )
        outcome_tok = self._parse_task_outcome()
        body = self._parse_block()
        return AfterStmt(
            task_name=task_tok.lexeme,
            outcome=outcome_tok.lexeme,
            body=body,
            span=self._span_between(start_tok, self._previous()),
        )

    def _parse_task_outcome(self) -> Token:
        """task_outcome ::= 'SUCCESS' | 'FAILURE' ;"""
        tok = self._peek()
        if tok.kind in (TokenType.KW_SUCCESS, TokenType.KW_FAILURE):
            return self._advance()
        raise self._error(
            "E-SYN-04",
            f"Expected 'SUCCESS' or 'FAILURE' in AFTER statement, got '{tok.lexeme}'.",
            tok,
            hint="Syntax: AFTER Search SUCCESS { ... }",
        )

    def _parse_run_statement(self) -> RunStmt:
        """run_statement ::= 'RUN' IDENTIFIER ';' ;"""
        start_tok = self._expect(TokenType.KW_RUN, "E-SYN-04", "Expected 'RUN'.")
        task_tok = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected task name after 'RUN', got '{self._peek().lexeme}'.",
        )
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after RUN statement.",
        )
        return RunStmt(
            task_name=task_tok.lexeme,
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_execute_workflow_stmt(self) -> ExecuteWorkflowStmt:
        """execute_workflow_stmt ::= 'EXECUTE' 'WORKFLOW' ';' ;"""
        start_tok = self._expect(TokenType.KW_EXECUTE, "E-SYN-04", "Expected 'EXECUTE'.")
        self._expect(
            TokenType.KW_WORKFLOW,
            "E-SYN-04",
            f"Expected 'WORKFLOW' after 'EXECUTE', got '{self._peek().lexeme}'.",
            hint="Syntax: EXECUTE WORKFLOW;",
        )
        end_tok = self._expect(
            TokenType.SEMICOLON,
            "E-SYN-01",
            "Expected ';' after EXECUTE WORKFLOW statement.",
        )
        return ExecuteWorkflowStmt(
            span=self._span_between(start_tok, end_tok),
        )

    def _parse_identifier_list(self) -> tuple[str, ...]:
        """identifier_list ::= IDENTIFIER ( ',' IDENTIFIER )* ;"""
        first = self._expect(
            TokenType.IDENTIFIER,
            "E-SYN-04",
            f"Expected task identifier in dependency list, got '{self._peek().lexeme}'.",
        )
        names: list[str] = [first.lexeme]
        while self._match(TokenType.COMMA):
            nxt = self._expect(
                TokenType.IDENTIFIER,
                "E-SYN-04",
                f"Expected task identifier after ',', got '{self._peek().lexeme}'.",
            )
            names.append(nxt.lexeme)
        return tuple(names)


def parse_tokens(tokens: Sequence[Token], filename: str = "<stdin>") -> ParseResult:
    """Convenience helper to parse a token stream."""
    return Parser(tokens, filename=filename).parse()
