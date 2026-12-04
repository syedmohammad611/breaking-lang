"""Phase 2: Lexical Analyzer with explicit input buffering and DFA tokenizers."""

from dataclasses import dataclass
from .tokens import DELIMITERS, KEYWORDS, OPERATORS_SINGLE, OPERATORS_TWO_CHAR, Token


class LexicalError(Exception):
    """Raised or recorded when invalid characters or malformed literals are scanned."""


@dataclass
class LexerDiagnostic:
    line: int
    column: int
    message: str


class InputBuffer:
    """Two-buffer / sentinel-style character stream with lexeme begin & forward pointers."""

    def __init__(self, source: str, buffer_size: int = 4096) -> None:
        self.buffer_size = buffer_size
        self._chunks = [
            source[i : i + buffer_size] for i in range(0, len(source), buffer_size)
        ] or [""]
        self._chunk_idx = 0
        self._pos = 0
        self.line = 1
        self.column = 1

    def peek(self, offset: int = 0) -> str:
        """Return character at forward + offset without advancing, or '' at EOF."""
        chunk_idx = self._chunk_idx
        pos = self._pos + offset
        while chunk_idx < len(self._chunks) and pos >= len(self._chunks[chunk_idx]):
            pos -= len(self._chunks[chunk_idx])
            chunk_idx += 1
        if chunk_idx >= len(self._chunks):
            return ""
        return self._chunks[chunk_idx][pos]

    def advance(self) -> str:
        """Consume and return the next character, updating line and column."""
        ch = self.peek(0)
        if ch == "":
            return ""
        self._pos += 1
        if self._pos >= len(self._chunks[self._chunk_idx]) and self._chunk_idx + 1 < len(self._chunks):
            self._chunk_idx += 1
            self._pos = 0
        if ch == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return ch

    def at_eof(self) -> bool:
        return self.peek(0) == ""


class Lexer:
    """Manual DFA-driven lexical analyzer for BreakingLang."""

    ESCAPE_MAP = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'"}

    def __init__(self, source: str, buffer_size: int = 4096) -> None:
        self.buf = InputBuffer(source, buffer_size=buffer_size)
        self.errors: list[LexerDiagnostic] = []

    def tokenize(self) -> list[Token]:
        """Scan the entire input buffer and return tokens ending with EOF."""
        tokens: list[Token] = []
        while not self.buf.at_eof():
            ch = self.buf.peek()
            if ch in (" ", "\t", "\r", "\n"):
                self.buf.advance()
                continue

            # Comments: // single-line or /* multi-line */
            if ch == "/" and self.buf.peek(1) == "/":
                self._skip_line_comment()
                continue
            if ch == "/" and self.buf.peek(1) == "*":
                self._skip_block_comment()
                continue

            start_line, start_col = self.buf.line, self.buf.column

            # DFA 1: Identifiers & Reserved Keywords
            if ch.isalpha() or ch == "_":
                tokens.append(self._scan_identifier_or_keyword(start_line, start_col))
                continue

            # DFA 2: Integer & Float literals (and malformed numeric suffixes like 12abc)
            if ch.isdigit():
                tok = self._scan_number(start_line, start_col)
                if tok is not None:
                    tokens.append(tok)
                continue

            # DFA 3: String & Character literals
            if ch == '"':
                tok = self._scan_string(start_line, start_col)
                if tok is not None:
                    tokens.append(tok)
                continue
            if ch == "'":
                tok = self._scan_char(start_line, start_col)
                if tok is not None:
                    tokens.append(tok)
                continue

            # DFA 4: Two-char relational/equality operators
            two = ch + self.buf.peek(1)
            if two in OPERATORS_TWO_CHAR:
                self.buf.advance()
                self.buf.advance()
                tokens.append(Token(OPERATORS_TWO_CHAR[two], two, start_line, start_col))
                continue

            # DFA 5: Single-char operators & delimiters
            if ch in OPERATORS_SINGLE:
                self.buf.advance()
                tokens.append(Token(OPERATORS_SINGLE[ch], ch, start_line, start_col))
                continue
            if ch in DELIMITERS:
                self.buf.advance()
                tokens.append(Token(DELIMITERS[ch], ch, start_line, start_col))
                continue

            # Unrecognized character -> record lexical error and recover
            bad = self.buf.advance()
            self.errors.append(
                LexerDiagnostic(start_line, start_col, f"Unexpected character '{bad}'")
            )

        tokens.append(Token("EOF", "<EOF>", self.buf.line, self.buf.column))
        return tokens

    def _skip_line_comment(self) -> None:
        self.buf.advance()
        self.buf.advance()
        while not self.buf.at_eof() and self.buf.peek() != "\n":
            self.buf.advance()

    def _skip_block_comment(self) -> None:
        start_line, start_col = self.buf.line, self.buf.column
        self.buf.advance()
        self.buf.advance()
        while not self.buf.at_eof():
            if self.buf.peek() == "*" and self.buf.peek(1) == "/":
                self.buf.advance()
                self.buf.advance()
                return
            self.buf.advance()
        self.errors.append(LexerDiagnostic(start_line, start_col, "Unterminated block comment"))

    def _scan_identifier_or_keyword(self, line: int, col: int) -> Token:
        chars = []
        while self.buf.peek().isalnum() or self.buf.peek() == "_":
            chars.append(self.buf.advance())
        lexeme = "".join(chars)
        if lexeme in KEYWORDS:
            value = True if lexeme == "pure" else False if lexeme == "bunk" else None
            return Token(KEYWORDS[lexeme], lexeme, line, col, value=value)
        return Token("IDENTIFIER", lexeme, line, col)

    def _scan_number(self, line: int, col: int) -> Token | None:
        chars = []
        while self.buf.peek().isdigit():
            chars.append(self.buf.advance())

        is_float = False
        if self.buf.peek() == ".":
            is_float = True
            chars.append(self.buf.advance())
            if not self.buf.peek().isdigit():
                while self.buf.peek().isalnum() or self.buf.peek() == "_":
                    chars.append(self.buf.advance())
                self.errors.append(
                    LexerDiagnostic(line, col, f"Malformed float literal '{''.join(chars)}'")
                )
                return None
            while self.buf.peek().isdigit():
                chars.append(self.buf.advance())

        # Reject trailing identifier characters directly attached to number (e.g., 42abc)
        if self.buf.peek().isalpha() or self.buf.peek() == "_":
            while self.buf.peek().isalnum() or self.buf.peek() == "_":
                chars.append(self.buf.advance())
            self.errors.append(
                LexerDiagnostic(line, col, f"Malformed numeric literal '{''.join(chars)}'")
            )
            return None

        lexeme = "".join(chars)
        if is_float:
            return Token("FLOAT_LIT", lexeme, line, col, value=float(lexeme))
        return Token("INT_LIT", lexeme, line, col, value=int(lexeme))

    def _scan_string(self, line: int, col: int) -> Token | None:
        raw = [self.buf.advance()]  # opening "
        value_chars = []
        while not self.buf.at_eof():
            ch = self.buf.peek()
            if ch == '"':
                raw.append(self.buf.advance())
                return Token("STRING_LIT", "".join(raw), line, col, value="".join(value_chars))
            if ch == "\n":
                self.errors.append(LexerDiagnostic(line, col, "Unterminated string literal"))
                return None
            if ch == "\\":
                raw.append(self.buf.advance())
                esc = self.buf.peek()
                if esc in self.ESCAPE_MAP:
                    raw.append(self.buf.advance())
                    value_chars.append(self.ESCAPE_MAP[esc])
                else:
                    self.errors.append(
                        LexerDiagnostic(line, col, f"Invalid escape sequence '\\{esc}' in string")
                    )
                    if esc:
                        raw.append(self.buf.advance())
                    return None
            else:
                raw.append(self.buf.advance())
                value_chars.append(ch)
        self.errors.append(LexerDiagnostic(line, col, "Unterminated string literal"))
        return None

    def _scan_char(self, line: int, col: int) -> Token | None:
        raw = [self.buf.advance()]  # opening '
        if self.buf.at_eof() or self.buf.peek() == "\n":
            self.errors.append(LexerDiagnostic(line, col, "Unterminated character literal"))
            return None
        ch = self.buf.advance()
        raw.append(ch)
        if ch == "'":
            self.errors.append(LexerDiagnostic(line, col, "Empty character literal ''"))
            return None
        if ch == "\\":
            esc = self.buf.peek()
            if esc not in self.ESCAPE_MAP:
                self.errors.append(LexerDiagnostic(line, col, f"Invalid escape '\\{esc}' in char"))
                return None
            raw.append(self.buf.advance())
            val = self.ESCAPE_MAP[esc]
        else:
            val = ch

        if self.buf.peek() != "'":
            while not self.buf.at_eof() and self.buf.peek() not in ("'", "\n"):
                raw.append(self.buf.advance())
            if self.buf.peek() == "'":
                raw.append(self.buf.advance())
            self.errors.append(
                LexerDiagnostic(line, col, f"Malformed character literal '{''.join(raw)}'")
            )
            return None
        raw.append(self.buf.advance())
        return Token("CHAR_LIT", "".join(raw), line, col, value=val)
