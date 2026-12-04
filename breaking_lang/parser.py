"""Phase 3: Recursive-Descent LL(1) Parser with AST construction & error recovery."""

from dataclasses import dataclass
from .ast_nodes import (
    AssignStmt,
    Block,
    BreakStmt,
    CallExpr,
    ContinueStmt,
    DoWhileStmt,
    Expr,
    ExprStmt,
    ForStmt,
    FunctionDecl,
    IfStmt,
    InputStmt,
    LValue,
    Literal,
    OutputStmt,
    Parameter,
    Program,
    ReturnStmt,
    Statement,
    SwitchCase,
    SwitchStmt,
    UnaryExpr,
    BinaryExpr,
    VarDecl,
    WhileStmt,
)
from .tokens import Token


@dataclass
class SyntaxErrorDiagnostic:
    line: int
    column: int
    message: str


class ParseAbort(Exception):
    """Internal control-flow signal for panic-mode synchronization."""


class Parser:
    """LL(1) recursive-descent parser corresponding 1-to-1 with docs/grammar.bnf."""

    DATA_TYPES = {"crystal", "purity", "flask", "formula", "legit"}
    SYNC_TOKENS = {";", "}", "batch", "backup", "cook", "heisenberg", "<EOF>"}

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.errors: list[SyntaxErrorDiagnostic] = []

    def current(self) -> Token:
        if self.pos >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[self.pos]

    def match_lexeme(self, *lexemes: str) -> bool:
        tok = self.current()
        return tok.kind != "IDENTIFIER" and tok.lexeme in lexemes

    def match_kind(self, *kinds: str) -> bool:
        return self.current().kind in kinds

    def advance(self) -> Token:
        tok = self.current()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect_lexeme(self, lexeme: str) -> Token:
        tok = self.current()
        if tok.kind != "IDENTIFIER" and tok.lexeme == lexeme:
            return self.advance()
        self._error(tok, f"Expected '{lexeme}', got '{tok.lexeme}'")
        raise ParseAbort()

    def expect_kind(self, kind: str, desc: str) -> Token:
        tok = self.current()
        if tok.kind == kind:
            return self.advance()
        self._error(tok, f"Expected {desc}, got '{tok.lexeme}'")
        raise ParseAbort()

    def _error(self, tok: Token, message: str) -> None:
        self.errors.append(SyntaxErrorDiagnostic(tok.line, tok.column, message))

    def _synchronize(self) -> None:
        while not self.match_kind("EOF"):
            tok = self.current()
            if tok.kind != "IDENTIFIER" and tok.lexeme in self.SYNC_TOKENS:
                if tok.lexeme == ";":
                    self.advance()
                return
            self.advance()

    # <program> ::= <function_list> <main_block>
    def parse_program(self) -> Program:
        start = self.current()
        functions: list[FunctionDecl] = []
        while self.match_lexeme("cook"):
            try:
                functions.append(self.parse_function())
            except ParseAbort:
                self._synchronize()

        main_block = Block(self.current().line, self.current().column, [])
        if self.match_lexeme("heisenberg"):
            try:
                main_block = self.parse_main_block()
            except ParseAbort:
                self._synchronize()
        else:
            self._error(self.current(), "Expected 'heisenberg' main entry block")

        if not self.match_kind("EOF"):
            self._error(self.current(), f"Unexpected trailing token '{self.current().lexeme}'")
        return Program(start.line, start.column, functions, main_block)

    # <function> ::= "cook" <return_type> IDENTIFIER "(" <parameters> ")" <block>
    def parse_function(self) -> FunctionDecl:
        kw = self.expect_lexeme("cook")
        ret_type = self.parse_return_type()
        name_tok = self.expect_kind("IDENTIFIER", "function name")
        self.expect_lexeme("(")
        params = self.parse_parameters()
        self.expect_lexeme(")")
        body = self.parse_block()
        return FunctionDecl(kw.line, kw.column, ret_type, name_tok.lexeme, params, body)

    def parse_data_type(self) -> str:
        tok = self.current()
        if tok.kind != "IDENTIFIER" and tok.lexeme in self.DATA_TYPES:
            return self.advance().lexeme
        self._error(tok, f"Expected data type, got '{tok.lexeme}'")
        raise ParseAbort()

    def parse_return_type(self) -> str:
        if self.match_lexeme("ricin"):
            return self.advance().lexeme
        return self.parse_data_type()

    # <parameters> ::= <parameter> <parameter_tail> | ε
    def parse_parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        if self.current().kind != "IDENTIFIER" and self.current().lexeme in self.DATA_TYPES:
            params.append(self._parse_parameter())
            while self.match_lexeme(","):
                self.advance()
                params.append(self._parse_parameter())
        return params

    def _parse_parameter(self) -> Parameter:
        t_tok = self.current()
        ptype = self.parse_data_type()
        name_tok = self.expect_kind("IDENTIFIER", "parameter name")
        return Parameter(t_tok.line, t_tok.column, ptype, name_tok.lexeme)

    # <main_block> ::= "heisenberg" <block>
    def parse_main_block(self) -> Block:
        self.expect_lexeme("heisenberg")
        return self.parse_block()

    # <block> ::= "{" <statement_list> "}"
    def parse_block(self) -> Block:
        open_tok = self.expect_lexeme("{")
        stmts = self.parse_statement_list(stop_lexemes={"}"})
        self.expect_lexeme("}")
        return Block(open_tok.line, open_tok.column, stmts)

    def parse_statement_list(self, stop_lexemes: set[str]) -> list[Statement]:
        stmts: list[Statement] = []
        while not self.match_kind("EOF") and not (
            self.current().kind != "IDENTIFIER" and self.current().lexeme in stop_lexemes
        ):
            try:
                stmts.append(self.parse_statement())
            except ParseAbort:
                self._synchronize()
        return stmts

    def parse_statement(self) -> Statement:
        tok = self.current()
        if tok.kind != "IDENTIFIER" and tok.lexeme in self.DATA_TYPES:
            decl = self.parse_declaration()
            self.expect_lexeme(";")
            return decl
        if tok.kind == "IDENTIFIER":
            return self.parse_identifier_statement()
        if self.match_lexeme("suspect"):
            return self.parse_if_statement()
        if self.match_lexeme("distribute"):
            return self.parse_for_loop()
        if self.match_lexeme("cooking"):
            return self.parse_while_loop()
        if self.match_lexeme("testBatch"):
            return self.parse_do_while_loop()
        if self.match_lexeme("cartel"):
            return self.parse_switch_statement()
        if self.match_lexeme("deliver"):
            return self.parse_return_statement()
        if self.match_lexeme("interrogate"):
            return self.parse_input_statement()
        if self.match_lexeme("broadcast"):
            return self.parse_output_statement()
        if self.match_lexeme("bail"):
            t = self.advance()
            self.expect_lexeme(";")
            return BreakStmt(t.line, t.column)
        if self.match_lexeme("nextCook"):
            t = self.advance()
            self.expect_lexeme(";")
            return ContinueStmt(t.line, t.column)

        self._error(tok, f"Unexpected token '{tok.lexeme}' at start of statement")
        raise ParseAbort()

    # <declaration> ::= <data_type> IDENTIFIER <declaration_tail>
    def parse_declaration(self) -> VarDecl:
        t_tok = self.current()
        vtype = self.parse_data_type()
        name_tok = self.expect_kind("IDENTIFIER", "variable name")

        if self.match_lexeme("="):
            self.advance()
            init_expr = self.parse_expression()
            return VarDecl(t_tok.line, t_tok.column, vtype, name_tok.lexeme, init=init_expr)

        if self.match_lexeme("["):
            self.advance()
            size_tok = self.expect_kind("INT_LIT", "integer array size")
            self.expect_lexeme("]")
            arr_init = None
            if self.match_lexeme("="):
                self.advance()
                self.expect_lexeme("{")
                arr_init = self.parse_expression_list()
                self.expect_lexeme("}")
            return VarDecl(
                t_tok.line,
                t_tok.column,
                vtype,
                name_tok.lexeme,
                array_size=int(size_tok.value),
                array_init=arr_init,
            )

        return VarDecl(t_tok.line, t_tok.column, vtype, name_tok.lexeme)

    # <identifier_statement> ::= IDENTIFIER <identifier_tail> ";"
    def parse_identifier_statement(self) -> Statement:
        id_tok = self.expect_kind("IDENTIFIER", "identifier")
        if self.match_lexeme("="):
            self.advance()
            rhs = self.parse_expression()
            self.expect_lexeme(";")
            return AssignStmt(id_tok.line, id_tok.column, LValue(id_tok.line, id_tok.column, id_tok.lexeme), rhs)

        if self.match_lexeme("["):
            self.advance()
            idx = self.parse_expression()
            self.expect_lexeme("]")
            self.expect_lexeme("=")
            rhs = self.parse_expression()
            self.expect_lexeme(";")
            return AssignStmt(
                id_tok.line, id_tok.column, LValue(id_tok.line, id_tok.column, id_tok.lexeme, idx), rhs
            )

        if self.match_lexeme("("):
            self.advance()
            args = self.parse_arguments()
            self.expect_lexeme(")")
            self.expect_lexeme(";")
            return ExprStmt(
                id_tok.line, id_tok.column, CallExpr(id_tok.line, id_tok.column, id_tok.lexeme, args)
            )

        self._error(self.current(), f"Expected '=', '[' or '(' after identifier '{id_tok.lexeme}'")
        raise ParseAbort()

    def parse_assignment(self) -> AssignStmt:
        id_tok = self.expect_kind("IDENTIFIER", "identifier")
        idx = None
        if self.match_lexeme("["):
            self.advance()
            idx = self.parse_expression()
            self.expect_lexeme("]")
        self.expect_lexeme("=")
        rhs = self.parse_expression()
        return AssignStmt(id_tok.line, id_tok.column, LValue(id_tok.line, id_tok.column, id_tok.lexeme, idx), rhs)

    def parse_lvalue(self) -> LValue:
        id_tok = self.expect_kind("IDENTIFIER", "identifier")
        idx = None
        if self.match_lexeme("["):
            self.advance()
            idx = self.parse_expression()
            self.expect_lexeme("]")
        return LValue(id_tok.line, id_tok.column, id_tok.lexeme, idx)

    def parse_if_statement(self) -> IfStmt:
        kw = self.expect_lexeme("suspect")
        self.expect_lexeme("(")
        cond = self.parse_expression()
        self.expect_lexeme(")")
        then_block = self.parse_block()
        else_branch = None
        if self.match_lexeme("alibi"):
            self.advance()
            if self.match_lexeme("suspect"):
                else_branch = self.parse_if_statement()
            else:
                else_branch = self.parse_block()
        return IfStmt(kw.line, kw.column, cond, then_block, else_branch)

    def parse_for_loop(self) -> ForStmt:
        kw = self.expect_lexeme("distribute")
        self.expect_lexeme("(")
        if self.current().kind != "IDENTIFIER" and self.current().lexeme in self.DATA_TYPES:
            t_tok = self.current()
            vtype = self.parse_data_type()
            name_tok = self.expect_kind("IDENTIFIER", "loop variable")
            init_expr = None
            if self.match_lexeme("="):
                self.advance()
                init_expr = self.parse_expression()
            init_node = VarDecl(t_tok.line, t_tok.column, vtype, name_tok.lexeme, init=init_expr)
        else:
            init_node = self.parse_assignment()
        self.expect_lexeme(";")
        cond = self.parse_expression()
        self.expect_lexeme(";")
        update = self.parse_assignment()
        self.expect_lexeme(")")
        body = self.parse_block()
        return ForStmt(kw.line, kw.column, init_node, cond, update, body)

    def parse_while_loop(self) -> WhileStmt:
        kw = self.expect_lexeme("cooking")
        self.expect_lexeme("(")
        cond = self.parse_expression()
        self.expect_lexeme(")")
        body = self.parse_block()
        return WhileStmt(kw.line, kw.column, cond, body)

    def parse_do_while_loop(self) -> DoWhileStmt:
        kw = self.expect_lexeme("testBatch")
        body = self.parse_block()
        self.expect_lexeme("cooking")
        self.expect_lexeme("(")
        cond = self.parse_expression()
        self.expect_lexeme(")")
        self.expect_lexeme(";")
        return DoWhileStmt(kw.line, kw.column, body, cond)

    def parse_switch_statement(self) -> SwitchStmt:
        kw = self.expect_lexeme("cartel")
        self.expect_lexeme("(")
        selector = self.parse_expression()
        self.expect_lexeme(")")
        self.expect_lexeme("{")

        cases: list[SwitchCase] = []
        if not self.match_lexeme("batch"):
            self._error(self.current(), "Expected at least one 'batch' case in cartel statement")
            raise ParseAbort()

        while self.match_lexeme("batch"):
            c_tok = self.advance()
            val, ctype = self.parse_case_constant()
            self.expect_lexeme(":")
            stmts = self.parse_statement_list(stop_lexemes={"batch", "backup", "}"})
            cases.append(SwitchCase(c_tok.line, c_tok.column, val, ctype, stmts))

        default_stmts = None
        if self.match_lexeme("backup"):
            self.advance()
            self.expect_lexeme(":")
            default_stmts = self.parse_statement_list(stop_lexemes={"}"})

        self.expect_lexeme("}")
        return SwitchStmt(kw.line, kw.column, selector, cases, default_stmts)

    def parse_case_constant(self) -> tuple[object, str]:
        if self.match_kind("INT_LIT"):
            tok = self.advance()
            return int(tok.value), "crystal"
        if self.match_lexeme("-"):
            self.advance()
            tok = self.expect_kind("INT_LIT", "integer literal after '-'")
            return -int(tok.value), "crystal"
        if self.match_kind("CHAR_LIT"):
            tok = self.advance()
            return str(tok.value), "flask"
        self._error(self.current(), f"Expected integer or char constant in 'batch', got '{self.current().lexeme}'")
        raise ParseAbort()

    def parse_return_statement(self) -> ReturnStmt:
        kw = self.expect_lexeme("deliver")
        val = None
        if not self.match_lexeme(";"):
            val = self.parse_expression()
        self.expect_lexeme(";")
        return ReturnStmt(kw.line, kw.column, val)

    def parse_input_statement(self) -> InputStmt:
        kw = self.expect_lexeme("interrogate")
        self.expect_lexeme("(")
        target = self.parse_lvalue()
        self.expect_lexeme(")")
        self.expect_lexeme(";")
        return InputStmt(kw.line, kw.column, target)

    def parse_output_statement(self) -> OutputStmt:
        kw = self.expect_lexeme("broadcast")
        self.expect_lexeme("(")
        expr = self.parse_expression()
        self.expect_lexeme(")")
        self.expect_lexeme(";")
        return OutputStmt(kw.line, kw.column, expr)

    def parse_expression_list(self) -> list[Expr]:
        exprs = [self.parse_expression()]
        while self.match_lexeme(","):
            self.advance()
            exprs.append(self.parse_expression())
        return exprs

    def parse_arguments(self) -> list[Expr]:
        if self.match_lexeme(")"):
            return []
        return self.parse_expression_list()

    # Stratified expression grammar (lowest -> highest precedence)
    def parse_expression(self) -> Expr:
        return self.parse_or()

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.match_lexeme("OR"):
            op_tok = self.advance()
            right = self.parse_and()
            left = BinaryExpr(op_tok.line, op_tok.column, "OR", left, right)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_equality()
        while self.match_lexeme("AND"):
            op_tok = self.advance()
            right = self.parse_equality()
            left = BinaryExpr(op_tok.line, op_tok.column, "AND", left, right)
        return left

    def parse_equality(self) -> Expr:
        left = self.parse_relational()
        if self.match_lexeme("==", "!="):
            op_tok = self.advance()
            right = self.parse_relational()
            return BinaryExpr(op_tok.line, op_tok.column, op_tok.lexeme, left, right)
        return left

    def parse_relational(self) -> Expr:
        left = self.parse_additive()
        if self.match_lexeme(">", "<", ">=", "<="):
            op_tok = self.advance()
            right = self.parse_additive()
            return BinaryExpr(op_tok.line, op_tok.column, op_tok.lexeme, left, right)
        return left

    def parse_additive(self) -> Expr:
        left = self.parse_multiplicative()
        while self.match_lexeme("+", "-"):
            op_tok = self.advance()
            right = self.parse_multiplicative()
            left = BinaryExpr(op_tok.line, op_tok.column, op_tok.lexeme, left, right)
        return left

    def parse_multiplicative(self) -> Expr:
        left = self.parse_unary()
        while self.match_lexeme("*", "/", "%"):
            op_tok = self.advance()
            right = self.parse_unary()
            left = BinaryExpr(op_tok.line, op_tok.column, op_tok.lexeme, left, right)
        return left

    def parse_unary(self) -> Expr:
        if self.match_lexeme("NOT", "-"):
            op_tok = self.advance()
            operand = self.parse_unary()
            return UnaryExpr(op_tok.line, op_tok.column, op_tok.lexeme, operand)
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.current()
        if tok.kind == "INT_LIT":
            self.advance()
            return Literal(tok.line, tok.column, "crystal", tok.value)
        if tok.kind == "FLOAT_LIT":
            self.advance()
            return Literal(tok.line, tok.column, "purity", tok.value)
        if tok.kind == "CHAR_LIT":
            self.advance()
            return Literal(tok.line, tok.column, "flask", tok.value)
        if tok.kind == "STRING_LIT":
            self.advance()
            return Literal(tok.line, tok.column, "formula", tok.value)
        if self.match_lexeme("pure", "bunk"):
            self.advance()
            return Literal(tok.line, tok.column, "legit", tok.lexeme == "pure")
        if tok.kind == "IDENTIFIER":
            self.advance()
            if self.match_lexeme("("):
                self.advance()
                args = self.parse_arguments()
                self.expect_lexeme(")")
                return CallExpr(tok.line, tok.column, tok.lexeme, args)
            if self.match_lexeme("["):
                self.advance()
                idx = self.parse_expression()
                self.expect_lexeme("]")
                return LValue(tok.line, tok.column, tok.lexeme, idx)
            return LValue(tok.line, tok.column, tok.lexeme)
        if self.match_lexeme("("):
            self.advance()
            expr = self.parse_expression()
            self.expect_lexeme(")")
            return expr

        self._error(tok, f"Unexpected token '{tok.lexeme}' in expression")
        raise ParseAbort()
