"""Hand-written lexical analyzer (scanner) for AgentFlow (.awf)."""

from __future__ import annotations

from dataclasses import dataclass

from agentflow.diagnostics import Diagnostic, Severity, SourceSpan
from agentflow.tokens import KEYWORDS, LiteralValue, Token, TokenType

_SINGLE_CHAR_TOKENS: dict[str, TokenType] = {
    "+": TokenType.PLUS,
    "-": TokenType.MINUS,
    "*": TokenType.STAR,
    "%": TokenType.PERCENT,
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
    "{": TokenType.LBRACE,
    "}": TokenType.RBRACE,
    ",": TokenType.COMMA,
    ":": TokenType.COLON,
    ";": TokenType.SEMICOLON,
}

_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    '"': '"',
    "\\": "\\",
}


@dataclass(frozen=True)
class LexResult:
    """Output of lexical analysis: scanned tokens and collected diagnostics."""

    tokens: list[Token]
    diagnostics: list[Diagnostic]

    @property
    def ok(self) -> bool:
        """Return True when lexical analysis produced no errors."""
        return not any(d.severity == Severity.ERROR for d in self.diagnostics)


class Lexer:
    """Hand-written character-by-character scanner for AgentFlow source code."""

    def __init__(self, source: str, filename: str = "<stdin>") -> None:
        self._source: str = source
        self._filename: str = filename
        self._length: int = len(source)
        self._pos: int = 0
        self._line: int = 1
        self._column: int = 1
        self._tokens: list[Token] = []
        self._diagnostics: list[Diagnostic] = []

    def tokenize(self) -> LexResult:
        """Scan the entire source string into tokens and lexical diagnostics."""
        while not self._is_at_end():
            self._scan_next()

        self._tokens.append(
            Token(
                kind=TokenType.EOF,
                lexeme="",
                literal=None,
                line=self._line,
                column=self._column,
                offset=self._pos,
            )
        )
        return LexResult(tokens=self._tokens, diagnostics=self._diagnostics)

    def _is_at_end(self) -> bool:
        return self._pos >= self._length

    def _peek(self, lookahead: int = 0) -> str:
        idx = self._pos + lookahead
        if idx >= self._length:
            return "\0"
        return self._source[idx]

    def _advance(self) -> str:
        ch = self._source[self._pos]
        self._pos += 1
        if ch == "\n":
            self._line += 1
            self._column = 1
        else:
            self._column += 1
        return ch

    def _match(self, expected: str) -> bool:
        if self._is_at_end() or self._source[self._pos] != expected:
            return False
        self._advance()
        return True

    def _emit_token(
        self,
        kind: TokenType,
        lexeme: str,
        literal: LiteralValue,
        line: int,
        column: int,
        offset: int,
    ) -> None:
        self._tokens.append(
            Token(
                kind=kind,
                lexeme=lexeme,
                literal=literal,
                line=line,
                column=column,
                offset=offset,
            )
        )

    def _emit_error(
        self,
        code: str,
        message: str,
        line: int,
        column: int,
        length: int,
        offset: int,
        hint: str | None = None,
    ) -> None:
        self._diagnostics.append(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                span=SourceSpan(
                    file=self._filename,
                    line=line,
                    column=column,
                    length=max(1, length),
                    offset=offset,
                ),
                hint=hint,
            )
        )

    def _scan_next(self) -> None:
        ch = self._peek()

        if ch in (" ", "\t", "\r", "\n"):
            self._advance()
            return

        start_offset = self._pos
        start_line = self._line
        start_col = self._column

        if ch == "/":
            self._advance()
            if self._match("/"):
                self._skip_line_comment()
                return
            if self._match("*"):
                self._skip_block_comment(start_line, start_col, start_offset)
                return
            self._emit_token(
                TokenType.SLASH, "/", None, start_line, start_col, start_offset
            )
            return

        single_kind = _SINGLE_CHAR_TOKENS.get(ch)
        if single_kind is not None:
            self._advance()
            self._emit_token(
                single_kind, ch, None, start_line, start_col, start_offset
            )
            return

        if ch == "=":
            self._advance()
            if self._match("="):
                self._emit_token(
                    TokenType.EQ_EQ, "==", None, start_line, start_col, start_offset
                )
            else:
                self._emit_token(
                    TokenType.EQUAL, "=", None, start_line, start_col, start_offset
                )
            return

        if ch == "!":
            self._advance()
            if self._match("="):
                self._emit_token(
                    TokenType.BANG_EQ, "!=", None, start_line, start_col, start_offset
                )
            else:
                self._emit_error(
                    code="E-LEX-01",
                    message="Unexpected character '!'.",
                    line=start_line,
                    column=start_col,
                    length=1,
                    offset=start_offset,
                    hint="Use 'NOT' for logical negation or '!=' for inequality.",
                )
            return

        if ch == "<":
            self._advance()
            if self._match("="):
                self._emit_token(
                    TokenType.LT_EQ, "<=", None, start_line, start_col, start_offset
                )
            else:
                self._emit_token(
                    TokenType.LT, "<", None, start_line, start_col, start_offset
                )
            return

        if ch == ">":
            self._advance()
            if self._match("="):
                self._emit_token(
                    TokenType.GT_EQ, ">=", None, start_line, start_col, start_offset
                )
            else:
                self._emit_token(
                    TokenType.GT, ">", None, start_line, start_col, start_offset
                )
            return

        if ch == '"':
            self._scan_string(start_line, start_col, start_offset)
            return

        if self._is_ascii_digit(ch):
            self._scan_number(start_line, start_col, start_offset)
            return

        if self._is_ident_start(ch):
            self._scan_identifier(start_line, start_col, start_offset)
            return

        bad = self._advance()
        self._emit_error(
            code="E-LEX-01",
            message=f"Unexpected character {bad!r}.",
            line=start_line,
            column=start_col,
            length=1,
            offset=start_offset,
            hint="Remove the unrecognized character or enclose text in double quotes.",
        )

    def _skip_line_comment(self) -> None:
        while not self._is_at_end() and self._peek() != "\n":
            self._advance()

    def _skip_block_comment(
        self, start_line: int, start_col: int, start_offset: int
    ) -> None:
        while not self._is_at_end():
            if self._peek() == "*" and self._peek(1) == "/":
                self._advance()
                self._advance()
                return
            self._advance()

        self._emit_error(
            code="E-LEX-05",
            message="Unterminated block comment (missing closing '*/').",
            line=start_line,
            column=start_col,
            length=2,
            offset=start_offset,
            hint="Close the block comment with '*/' before end of file.",
        )

    def _scan_string(
        self, start_line: int, start_col: int, start_offset: int
    ) -> None:
        self._advance()  # Consume opening '"'
        chars: list[str] = []
        had_invalid_escape = False

        while not self._is_at_end():
            ch = self._peek()
            if ch == '"':
                self._advance()  # Consume closing '"'
                lexeme = self._source[start_offset : self._pos]
                if not had_invalid_escape:
                    self._emit_token(
                        TokenType.STRING_LITERAL,
                        lexeme,
                        "".join(chars),
                        start_line,
                        start_col,
                        start_offset,
                    )
                return

            if ch in ("\n", "\r"):
                break

            if ch == "\\":
                esc_line = self._line
                esc_col = self._column
                esc_offset = self._pos
                self._advance()  # Consume '\'
                if self._is_at_end() or self._peek() in ("\n", "\r"):
                    break
                esc_char = self._advance()
                mapped = _ESCAPE_MAP.get(esc_char)
                if mapped is None:
                    had_invalid_escape = True
                    self._emit_error(
                        code="E-LEX-04",
                        message=f"Invalid escape sequence '\\{esc_char}' in string literal.",
                        line=esc_line,
                        column=esc_col,
                        length=2,
                        offset=esc_offset,
                        hint=r"Supported escape sequences are \n, \t, \", and \\.",
                    )
                else:
                    chars.append(mapped)
                continue

            chars.append(self._advance())

        length = self._pos - start_offset
        self._emit_error(
            code="E-LEX-02",
            message="Unterminated string literal.",
            line=start_line,
            column=start_col,
            length=length,
            offset=start_offset,
            hint='Add a closing double quote (") on the same line.',
        )

    def _scan_number(
        self, start_line: int, start_col: int, start_offset: int
    ) -> None:
        while not self._is_at_end() and self._is_ascii_digit(self._peek()):
            self._advance()

        is_float = False
        malformed = False

        if self._peek() == ".":
            is_float = True
            self._advance()  # Consume '.'
            if not self._is_ascii_digit(self._peek()):
                malformed = True
            else:
                while not self._is_at_end() and self._is_ascii_digit(self._peek()):
                    self._advance()

            while self._peek() == ".":
                malformed = True
                self._advance()
                while not self._is_at_end() and self._is_ascii_digit(self._peek()):
                    self._advance()

        lexeme = self._source[start_offset : self._pos]
        if malformed:
            self._emit_error(
                code="E-LEX-03",
                message=f"Malformed numeric literal '{lexeme}'.",
                line=start_line,
                column=start_col,
                length=len(lexeme),
                offset=start_offset,
                hint="Use an integer (e.g., 42) or decimal number with a single dot (e.g., 3.14).",
            )
            return

        literal: int | float = float(lexeme) if is_float else int(lexeme)
        self._emit_token(
            TokenType.NUMBER_LITERAL,
            lexeme,
            literal,
            start_line,
            start_col,
            start_offset,
        )

    def _scan_identifier(
        self, start_line: int, start_col: int, start_offset: int
    ) -> None:
        while not self._is_at_end() and self._is_ident_part(self._peek()):
            self._advance()

        lexeme = self._source[start_offset : self._pos]
        kw_kind = KEYWORDS.get(lexeme)
        if kw_kind is not None:
            literal: LiteralValue = None
            if kw_kind == TokenType.BOOLEAN_LITERAL:
                literal = lexeme == "TRUE"
            self._emit_token(
                kw_kind, lexeme, literal, start_line, start_col, start_offset
            )
            return

        self._emit_token(
            TokenType.IDENTIFIER, lexeme, None, start_line, start_col, start_offset
        )

    @staticmethod
    def _is_ascii_digit(ch: str) -> bool:
        return "0" <= ch <= "9"

    @staticmethod
    def _is_ident_start(ch: str) -> bool:
        return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"

    @staticmethod
    def _is_ident_part(ch: str) -> bool:
        return (
            ("a" <= ch <= "z")
            or ("A" <= ch <= "Z")
            or ("0" <= ch <= "9")
            or ch == "_"
        )


def tokenize(source: str, filename: str = "<stdin>") -> LexResult:
    """Convenience helper to lex a source string."""
    return Lexer(source, filename=filename).tokenize()
