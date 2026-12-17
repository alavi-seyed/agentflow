"""Unit and CLI tests for the AgentFlow Lexer and Diagnostics core."""

from __future__ import annotations

from pathlib import Path

from agentflow.cli import main as cli_main
from agentflow.diagnostics import Severity, render_diagnostic
from agentflow.lexer import tokenize
from agentflow.tokens import TokenType

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_base_and_logical_keywords() -> None:
    source = (
        "FUNCTION LET SET IF ELSE WHILE REPEAT PRINT RETURN "
        "NUMBER STRING BOOLEAN AND OR NOT"
    )
    res = tokenize(source, "base_kw.awf")
    assert res.ok
    kinds = [t.kind for t in res.tokens]
    assert kinds == [
        TokenType.KW_FUNCTION,
        TokenType.KW_LET,
        TokenType.KW_SET,
        TokenType.KW_IF,
        TokenType.KW_ELSE,
        TokenType.KW_WHILE,
        TokenType.KW_REPEAT,
        TokenType.KW_PRINT,
        TokenType.KW_RETURN,
        TokenType.KW_NUMBER,
        TokenType.KW_STRING,
        TokenType.KW_BOOLEAN,
        TokenType.OP_AND,
        TokenType.OP_OR,
        TokenType.OP_NOT,
        TokenType.EOF,
    ]


def test_domain_keywords() -> None:
    source = (
        "AGENT ROLE TASK WITH DEPENDS ON RETRY SIMULATE FAIL_TIMES "
        "AFTER SUCCESS FAILURE RUN EXECUTE WORKFLOW"
    )
    res = tokenize(source, "domain_kw.awf")
    assert res.ok
    kinds = [t.kind for t in res.tokens]
    assert kinds == [
        TokenType.KW_AGENT,
        TokenType.KW_ROLE,
        TokenType.KW_TASK,
        TokenType.KW_WITH,
        TokenType.KW_DEPENDS,
        TokenType.KW_ON,
        TokenType.KW_RETRY,
        TokenType.KW_SIMULATE,
        TokenType.KW_FAIL_TIMES,
        TokenType.KW_AFTER,
        TokenType.KW_SUCCESS,
        TokenType.KW_FAILURE,
        TokenType.KW_RUN,
        TokenType.KW_EXECUTE,
        TokenType.KW_WORKFLOW,
        TokenType.EOF,
    ]


def test_identifiers_case_sensitivity_and_builtins() -> None:
    source = "agent Task_1 _private STATUS SUCCEEDED FAILED ATTEMPTS"
    res = tokenize(source, "idents.awf")
    assert res.ok
    non_eof = res.tokens[:-1]
    assert all(t.kind == TokenType.IDENTIFIER for t in non_eof)
    assert [t.lexeme for t in non_eof] == [
        "agent",
        "Task_1",
        "_private",
        "STATUS",
        "SUCCEEDED",
        "FAILED",
        "ATTEMPTS",
    ]


def test_number_literals() -> None:
    source = "0 42 3.14 100.05"
    res = tokenize(source, "numbers.awf")
    assert res.ok
    non_eof = res.tokens[:-1]
    assert [t.kind for t in non_eof] == [TokenType.NUMBER_LITERAL] * 4
    assert [t.literal for t in non_eof] == [0, 42, 3.14, 100.05]
    assert isinstance(non_eof[1].literal, int)
    assert isinstance(non_eof[2].literal, float)


def test_string_literals_and_escapes() -> None:
    source = r'"hello" "line1\nline2\t\"quoted\"\\end"'
    res = tokenize(source, "strings.awf")
    assert res.ok
    non_eof = res.tokens[:-1]
    assert [t.kind for t in non_eof] == [
        TokenType.STRING_LITERAL,
        TokenType.STRING_LITERAL,
    ]
    assert non_eof[0].literal == "hello"
    assert non_eof[1].literal == 'line1\nline2\t"quoted"\\end'


def test_boolean_literals() -> None:
    source = "TRUE FALSE"
    res = tokenize(source, "booleans.awf")
    assert res.ok
    non_eof = res.tokens[:-1]
    assert [t.kind for t in non_eof] == [
        TokenType.BOOLEAN_LITERAL,
        TokenType.BOOLEAN_LITERAL,
    ]
    assert [t.literal for t in non_eof] == [True, False]


def test_operators() -> None:
    source = "+ - * / % == != < <= > >= ="
    res = tokenize(source, "ops.awf")
    assert res.ok
    assert [t.kind for t in res.tokens] == [
        TokenType.PLUS,
        TokenType.MINUS,
        TokenType.STAR,
        TokenType.SLASH,
        TokenType.PERCENT,
        TokenType.EQ_EQ,
        TokenType.BANG_EQ,
        TokenType.LT,
        TokenType.LT_EQ,
        TokenType.GT,
        TokenType.GT_EQ,
        TokenType.EQUAL,
        TokenType.EOF,
    ]


def test_delimiters() -> None:
    source = "( ) { } , : ;"
    res = tokenize(source, "delims.awf")
    assert res.ok
    assert [t.kind for t in res.tokens] == [
        TokenType.LPAREN,
        TokenType.RPAREN,
        TokenType.LBRACE,
        TokenType.RBRACE,
        TokenType.COMMA,
        TokenType.COLON,
        TokenType.SEMICOLON,
        TokenType.EOF,
    ]


def test_comments_and_whitespace_skipped() -> None:
    source = (
        "// header comment\n"
        "AGENT /* inline comment */ Researcher;\n"
        "/* multi\nline\ncomment */\n"
        "RUN Search;"
    )
    res = tokenize(source, "comments.awf")
    assert res.ok
    assert [t.kind for t in res.tokens] == [
        TokenType.KW_AGENT,
        TokenType.IDENTIFIER,
        TokenType.SEMICOLON,
        TokenType.KW_RUN,
        TokenType.IDENTIFIER,
        TokenType.SEMICOLON,
        TokenType.EOF,
    ]


def test_error_e_lex_01_unexpected_character() -> None:
    source = "LET @priority : NUMBER = 1;"
    res = tokenize(source, "e1.awf")
    assert not res.ok
    assert len(res.diagnostics) == 1
    diag = res.diagnostics[0]
    assert diag.code == "E-LEX-01"
    assert diag.severity == Severity.ERROR
    assert diag.span.line == 1
    assert diag.span.column == 5
    assert diag.span.length == 1
    rendered = render_diagnostic(diag, source)
    assert "[E-LEX-01]" in rendered
    assert "    ^" in rendered


def test_error_e_lex_02_unterminated_string() -> None:
    source = 'AGENT Writer ROLE "Unclosed;\nAGENT Next;'
    res = tokenize(source, "e2.awf")
    assert not res.ok
    assert any(d.code == "E-LEX-02" for d in res.diagnostics)
    diag = res.diagnostics[0]
    assert diag.span.line == 1
    assert diag.span.column == 19
    assert diag.span.length == 10


def test_error_e_lex_03_malformed_number() -> None:
    source = "LET rate = 3.14.15;\nLET bad = 12.;"
    res = tokenize(source, "e3.awf")
    assert not res.ok
    codes = [d.code for d in res.diagnostics]
    assert codes == ["E-LEX-03", "E-LEX-03"]
    assert res.diagnostics[0].span.line == 1
    assert res.diagnostics[0].span.column == 12
    assert res.diagnostics[0].span.length == 7
    assert res.diagnostics[1].span.line == 2
    assert res.diagnostics[1].span.column == 11
    assert res.diagnostics[1].span.length == 3


def test_error_e_lex_04_invalid_escape() -> None:
    source = r'LET s = "bad\qescape";'
    res = tokenize(source, "e4.awf")
    assert not res.ok
    assert len(res.diagnostics) == 1
    diag = res.diagnostics[0]
    assert diag.code == "E-LEX-04"
    assert diag.span.line == 1
    assert diag.span.column == 13
    assert diag.span.length == 2


def test_error_e_lex_05_unterminated_block_comment() -> None:
    source = "AGENT A;\n/* missing close"
    res = tokenize(source, "e5.awf")
    assert not res.ok
    assert len(res.diagnostics) == 1
    diag = res.diagnostics[0]
    assert diag.code == "E-LEX-05"
    assert diag.span.line == 2
    assert diag.span.column == 1
    assert diag.span.length == 2


def test_multiline_offsets_lines_and_columns() -> None:
    source = (
        "AGENT Bot;\n"        # offsets 0..10  (line 1)
        "// comment\n"        # offsets 11..21 (line 2)
        "  LET x = 10;\n"     # offsets 22..35 (line 3)
        "RUN Search;"         # offsets 36..46 (line 4)
    )
    res = tokenize(source, "multiline.awf")
    assert res.ok

    expected = [
        (TokenType.KW_AGENT, "AGENT", 1, 1, 0),
        (TokenType.IDENTIFIER, "Bot", 1, 7, 6),
        (TokenType.SEMICOLON, ";", 1, 10, 9),
        (TokenType.KW_LET, "LET", 3, 3, 24),
        (TokenType.IDENTIFIER, "x", 3, 7, 28),
        (TokenType.EQUAL, "=", 3, 9, 30),
        (TokenType.NUMBER_LITERAL, "10", 3, 11, 32),
        (TokenType.SEMICOLON, ";", 3, 13, 34),
        (TokenType.KW_RUN, "RUN", 4, 1, 36),
        (TokenType.IDENTIFIER, "Search", 4, 5, 40),
        (TokenType.SEMICOLON, ";", 4, 11, 46),
        (TokenType.EOF, "", 4, 12, 47),
    ]

    assert len(res.tokens) == len(expected)
    for tok, (kind, lexeme, line, col, offset) in zip(res.tokens, expected):
        assert tok.kind == kind
        assert tok.lexeme == lexeme
        assert tok.line == line
        assert tok.column == col
        assert tok.offset == offset
        if kind != TokenType.EOF:
            assert source[tok.offset : tok.offset + len(tok.lexeme)] == tok.lexeme


def test_cli_tokens_valid_fixture() -> None:
    fixture = PROJECT_ROOT / "examples" / "hello.awf"
    exit_code = cli_main(["--tokens", str(fixture)])
    assert exit_code == 0


def test_cli_tokens_lexical_error_fixture() -> None:
    fixture = PROJECT_ROOT / "examples" / "lex_error.awf"
    exit_code = cli_main(["--tokens", str(fixture)])
    assert exit_code == 1
