"""Token definitions and keyword mappings for BreakingLang."""

from dataclasses import dataclass
from typing import Any


KEYWORDS: dict[str, str] = {
    "heisenberg": "KW_HEISENBERG",
    "cook": "KW_COOK",
    "deliver": "KW_DELIVER",
    "crystal": "KW_CRYSTAL",
    "purity": "KW_PURITY",
    "flask": "KW_FLASK",
    "formula": "KW_FORMULA",
    "legit": "KW_LEGIT",
    "ricin": "KW_RICIN",
    "pure": "KW_PURE",
    "bunk": "KW_BUNK",
    "suspect": "KW_SUSPECT",
    "alibi": "KW_ALIBI",
    "cartel": "KW_CARTEL",
    "batch": "KW_BATCH",
    "backup": "KW_BACKUP",
    "distribute": "KW_DISTRIBUTE",
    "cooking": "KW_COOKING",
    "testBatch": "KW_TEST_BATCH",
    "bail": "KW_BAIL",
    "nextCook": "KW_NEXT_COOK",
    "interrogate": "KW_INTERROGATE",
    "broadcast": "KW_BROADCAST",
    "AND": "KW_AND",
    "OR": "KW_OR",
    "NOT": "KW_NOT",
}

OPERATORS_TWO_CHAR: dict[str, str] = {
    "==": "OP_EQ",
    "!=": "OP_NE",
    ">=": "OP_GE",
    "<=": "OP_LE",
}

OPERATORS_SINGLE: dict[str, str] = {
    "+": "OP_PLUS",
    "-": "OP_MINUS",
    "*": "OP_MUL",
    "/": "OP_DIV",
    "%": "OP_MOD",
    ">": "OP_GT",
    "<": "OP_LT",
    "=": "OP_ASSIGN",
}

DELIMITERS: dict[str, str] = {
    "{": "DELIM_LBRACE",
    "}": "DELIM_RBRACE",
    "(": "DELIM_LPAREN",
    ")": "DELIM_RPAREN",
    "[": "DELIM_LBRACKET",
    "]": "DELIM_RBRACKET",
    ";": "DELIM_SEMI",
    ",": "DELIM_COMMA",
    ":": "DELIM_COLON",
}


@dataclass(frozen=True)
class Token:
    """Represents a single lexical token produced by the scanner."""

    kind: str
    lexeme: str
    line: int
    column: int
    value: Any = None

    def grammar_symbol(self) -> str:
        """Map token to its terminal symbol name used in docs/grammar.bnf."""
        if self.kind in ("INT_LIT", "FLOAT_LIT", "CHAR_LIT", "STRING_LIT", "IDENTIFIER", "EOF"):
            return self.kind
        return f'"{self.lexeme}"'
