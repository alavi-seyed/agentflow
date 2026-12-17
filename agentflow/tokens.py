"""Token definitions and reserved keyword table for AgentFlow (.awf)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

LiteralValue = int | float | str | bool | None


class TokenType(Enum):
    """Complete token taxonomy matching LEXICAL_SPECIFICATION.md."""

    # Base language keywords (Section 3.1)
    KW_FUNCTION = "KW_FUNCTION"
    KW_LET = "KW_LET"
    KW_SET = "KW_SET"
    KW_IF = "KW_IF"
    KW_ELSE = "KW_ELSE"
    KW_WHILE = "KW_WHILE"
    KW_REPEAT = "KW_REPEAT"
    KW_PRINT = "KW_PRINT"
    KW_RETURN = "KW_RETURN"
    KW_NUMBER = "KW_NUMBER"
    KW_STRING = "KW_STRING"
    KW_BOOLEAN = "KW_BOOLEAN"

    # Logical operator keywords (Section 3.1)
    OP_AND = "OP_AND"
    OP_OR = "OP_OR"
    OP_NOT = "OP_NOT"

    # Domain-specific keywords (Section 3.2)
    KW_AGENT = "KW_AGENT"
    KW_ROLE = "KW_ROLE"
    KW_TASK = "KW_TASK"
    KW_WITH = "KW_WITH"
    KW_DEPENDS = "KW_DEPENDS"
    KW_ON = "KW_ON"
    KW_RETRY = "KW_RETRY"
    KW_SIMULATE = "KW_SIMULATE"
    KW_FAIL_TIMES = "KW_FAIL_TIMES"
    KW_AFTER = "KW_AFTER"
    KW_SUCCESS = "KW_SUCCESS"
    KW_FAILURE = "KW_FAILURE"
    KW_RUN = "KW_RUN"
    KW_EXECUTE = "KW_EXECUTE"
    KW_WORKFLOW = "KW_WORKFLOW"

    # Arithmetic, comparison, and assignment operators (Section 4)
    PLUS = "PLUS"
    MINUS = "MINUS"
    STAR = "STAR"
    SLASH = "SLASH"
    PERCENT = "PERCENT"
    EQ_EQ = "EQ_EQ"
    BANG_EQ = "BANG_EQ"
    LT = "LT"
    LT_EQ = "LT_EQ"
    GT = "GT"
    GT_EQ = "GT_EQ"
    EQUAL = "EQUAL"

    # Delimiters (Section 4)
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LBRACE = "LBRACE"
    RBRACE = "RBRACE"
    COMMA = "COMMA"
    COLON = "COLON"
    SEMICOLON = "SEMICOLON"

    # Identifiers and literals (Section 5)
    IDENTIFIER = "IDENTIFIER"
    NUMBER_LITERAL = "NUMBER_LITERAL"
    STRING_LITERAL = "STRING_LITERAL"
    BOOLEAN_LITERAL = "BOOLEAN_LITERAL"

    # End of file
    EOF = "EOF"


KEYWORDS: dict[str, TokenType] = {
    # Base keywords
    "FUNCTION": TokenType.KW_FUNCTION,
    "LET": TokenType.KW_LET,
    "SET": TokenType.KW_SET,
    "IF": TokenType.KW_IF,
    "ELSE": TokenType.KW_ELSE,
    "WHILE": TokenType.KW_WHILE,
    "REPEAT": TokenType.KW_REPEAT,
    "PRINT": TokenType.KW_PRINT,
    "RETURN": TokenType.KW_RETURN,
    "NUMBER": TokenType.KW_NUMBER,
    "STRING": TokenType.KW_STRING,
    "BOOLEAN": TokenType.KW_BOOLEAN,
    "TRUE": TokenType.BOOLEAN_LITERAL,
    "FALSE": TokenType.BOOLEAN_LITERAL,
    "AND": TokenType.OP_AND,
    "OR": TokenType.OP_OR,
    "NOT": TokenType.OP_NOT,
    # Domain keywords
    "AGENT": TokenType.KW_AGENT,
    "ROLE": TokenType.KW_ROLE,
    "TASK": TokenType.KW_TASK,
    "WITH": TokenType.KW_WITH,
    "DEPENDS": TokenType.KW_DEPENDS,
    "ON": TokenType.KW_ON,
    "RETRY": TokenType.KW_RETRY,
    "SIMULATE": TokenType.KW_SIMULATE,
    "FAIL_TIMES": TokenType.KW_FAIL_TIMES,
    "AFTER": TokenType.KW_AFTER,
    "SUCCESS": TokenType.KW_SUCCESS,
    "FAILURE": TokenType.KW_FAILURE,
    "RUN": TokenType.KW_RUN,
    "EXECUTE": TokenType.KW_EXECUTE,
    "WORKFLOW": TokenType.KW_WORKFLOW,
}


@dataclass(frozen=True)
class Token:
    """Single lexical token with exact source coordinates."""

    kind: TokenType
    lexeme: str
    literal: LiteralValue
    line: int
    column: int
    offset: int
