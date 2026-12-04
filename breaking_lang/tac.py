"""Phase 5: Intermediate Code Generation (Three-Address Code Quadruples)."""

from dataclasses import dataclass
from typing import Any, Optional
from .ast_nodes import (
    AssignStmt,
    BinaryExpr,
    Block,
    BreakStmt,
    CallExpr,
    CastExpr,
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
    Program,
    ReturnStmt,
    Statement,
    SwitchStmt,
    UnaryExpr,
    VarDecl,
    WhileStmt,
)


@dataclass
class TACInstruction:
    """Structured TAC quadruple: (op, arg1, arg2, result)."""

    op: str
    arg1: Any = None
    arg2: Any = None
    result: Optional[str] = None

    def format(self) -> str:
        if self.op == "FUNC_BEGIN":
            return f"FUNC_BEGIN {self.arg1}({', '.join(self.arg2 or [])})"
        if self.op == "FUNC_END":
            return f"FUNC_END {self.arg1}"
        if self.op == "LABEL":
            return f"{self.arg1}:"
        if self.op == "GOTO":
            return f"GOTO {self.arg1}"
        if self.op == "IF_FALSE":
            return f"IF_FALSE {self.arg1} GOTO {self.arg2}"
        if self.op == "IF_TRUE":
            return f"IF_TRUE {self.arg1} GOTO {self.arg2}"
        if self.op == "ASSIGN":
            return f"{self.result} = {self.arg1}"
        if self.op == "DECL":
            return f"DECL {self.result} : {self.arg1}"
        if self.op == "ALLOC_ARR":
            return f"ALLOC_ARR {self.result}[{self.arg1}] : {self.arg2}"
        if self.op == "LOAD_IDX":
            return f"{self.result} = {self.arg1}[{self.arg2}]"
        if self.op == "STORE_IDX":
            return f"{self.result}[{self.arg1}] = {self.arg2}"
        if self.op in ("NEG", "NOT", "I2F"):
            return f"{self.result} = {self.op} {self.arg1}"
        if self.op == "PARAM":
            return f"PARAM {self.arg1}"
        if self.op == "CALL":
            if self.result:
                return f"{self.result} = CALL {self.arg1}, {self.arg2}"
            return f"CALL {self.arg1}, {self.arg2}"
        if self.op == "RET":
            return f"RET {self.arg1}" if self.arg1 is not None else "RET"
        if self.op == "READ":
            return f"READ {self.arg1}"
        if self.op == "READ_IDX":
            return f"READ {self.arg1}[{self.arg2}]"
        if self.op == "PRINT":
            return f"PRINT {self.arg1}"
        return f"{self.result} = {self.arg1} {self.op} {self.arg2}"


@dataclass(frozen=True)
class TACConst:
    """Typed literal operand inside TAC quadruples."""

    lit_type: str
    value: Any

    def __str__(self) -> str:
        if self.lit_type == "legit":
            return "pure" if self.value else "bunk"
        return repr(self.value)


class TACGenerator:
    """Translates a semantically validated BreakingLang AST into TAC quadruples."""

    def __init__(self) -> None:
        self.instructions: list[TACInstruction] = []
        self._temp_counter = 0
        self._label_counter = 0
        self._slot_counter: dict[str, int] = {}
        self._scope_stack: list[dict[str, str]] = []
        self._break_stack: list[str] = []
        self._continue_stack: list[str] = []

    def new_temp(self) -> str:
        self._temp_counter += 1
        return f"t{self._temp_counter}"

    def new_label(self, prefix: str = "L") -> str:
        self._label_counter += 1
        return f"{prefix}{self._label_counter}"

    def _enter_scope(self) -> None:
        self._scope_stack.append({})

    def _exit_scope(self) -> None:
        self._scope_stack.pop()

    def _bind_var(self, name: str) -> str:
        count = self._slot_counter.get(name, 0) + 1
        self._slot_counter[name] = count
        slot = name if count == 1 else f"{name}__{count}"
        self._scope_stack[-1][name] = slot
        return slot

    def _resolve_var(self, name: str) -> str:
        for scope in reversed(self._scope_stack):
            if name in scope:
                return scope[name]
        return name

    def generate(self, program: Program) -> list[TACInstruction]:
        self.instructions = []
        for fn in program.functions:
            self._gen_function(fn)

        self._slot_counter.clear()
        self._scope_stack = [{}]
        self.instructions.append(TACInstruction("FUNC_BEGIN", "heisenberg", []))
        self._gen_block(program.main_block, create_scope=False)
        self.instructions.append(TACInstruction("RET", None))
        self.instructions.append(TACInstruction("FUNC_END", "heisenberg"))
        return self.instructions

    def _gen_function(self, fn: FunctionDecl) -> None:
        self._slot_counter.clear()
        self._scope_stack = [{}]
        param_slots = [self._bind_var(p.name) for p in fn.params]
        self.instructions.append(TACInstruction("FUNC_BEGIN", fn.mangled_name, param_slots))
        self._gen_block(fn.body, create_scope=False)
        if fn.return_type == "ricin":
            self.instructions.append(TACInstruction("RET", None))
        self.instructions.append(TACInstruction("FUNC_END", fn.mangled_name))

    def _gen_block(self, block: Block, create_scope: bool = True) -> None:
        if create_scope:
            self._enter_scope()
        for stmt in block.statements:
            self._gen_stmt(stmt)
        if create_scope:
            self._exit_scope()

    def _gen_stmt(self, stmt: Statement) -> None:
        if isinstance(stmt, VarDecl):
            slot = self._bind_var(stmt.name)
            if stmt.array_size is not None:
                self.instructions.append(TACInstruction("ALLOC_ARR", stmt.array_size, stmt.var_type, slot))
                if stmt.array_init is not None:
                    for idx, item in enumerate(stmt.array_init):
                        val = self._gen_expr(item)
                        self.instructions.append(TACInstruction("STORE_IDX", TACConst("crystal", idx), val, slot))
            else:
                self.instructions.append(TACInstruction("DECL", stmt.var_type, None, slot))
                if stmt.init is not None:
                    val = self._gen_expr(stmt.init)
                    self.instructions.append(TACInstruction("ASSIGN", val, None, slot))

        elif isinstance(stmt, AssignStmt):
            val = self._gen_expr(stmt.value)
            slot = self._resolve_var(stmt.target.name)
            if stmt.target.index is not None:
                idx = self._gen_expr(stmt.target.index)
                self.instructions.append(TACInstruction("STORE_IDX", idx, val, slot))
            else:
                self.instructions.append(TACInstruction("ASSIGN", val, None, slot))

        elif isinstance(stmt, ExprStmt):
            self._gen_expr(stmt.expr)

        elif isinstance(stmt, IfStmt):
            cond = self._gen_expr(stmt.condition)
            else_lbl = self.new_label("L_else_")
            end_lbl = self.new_label("L_endif_")
            self.instructions.append(TACInstruction("IF_FALSE", cond, else_lbl if stmt.else_branch else end_lbl))
            self._gen_block(stmt.then_block, create_scope=True)
            if stmt.else_branch is not None:
                self.instructions.append(TACInstruction("GOTO", end_lbl))
                self.instructions.append(TACInstruction("LABEL", else_lbl))
                if isinstance(stmt.else_branch, Block):
                    self._gen_block(stmt.else_branch, create_scope=True)
                else:
                    self._gen_stmt(stmt.else_branch)
            self.instructions.append(TACInstruction("LABEL", end_lbl))

        elif isinstance(stmt, ForStmt):
            self._enter_scope()
            self._gen_stmt(stmt.init)
            cond_lbl = self.new_label("L_for_cond_")
            upd_lbl = self.new_label("L_for_upd_")
            end_lbl = self.new_label("L_for_end_")
            self.instructions.append(TACInstruction("LABEL", cond_lbl))
            cond = self._gen_expr(stmt.condition)
            self.instructions.append(TACInstruction("IF_FALSE", cond, end_lbl))
            self._break_stack.append(end_lbl)
            self._continue_stack.append(upd_lbl)
            self._gen_block(stmt.body, create_scope=False)
            self._continue_stack.pop()
            self._break_stack.pop()
            self.instructions.append(TACInstruction("LABEL", upd_lbl))
            self._gen_stmt(stmt.update)
            self.instructions.append(TACInstruction("GOTO", cond_lbl))
            self.instructions.append(TACInstruction("LABEL", end_lbl))
            self._exit_scope()

        elif isinstance(stmt, WhileStmt):
            cond_lbl = self.new_label("L_while_cond_")
            end_lbl = self.new_label("L_while_end_")
            self.instructions.append(TACInstruction("LABEL", cond_lbl))
            cond = self._gen_expr(stmt.condition)
            self.instructions.append(TACInstruction("IF_FALSE", cond, end_lbl))
            self._break_stack.append(end_lbl)
            self._continue_stack.append(cond_lbl)
            self._gen_block(stmt.body, create_scope=True)
            self._continue_stack.pop()
            self._break_stack.pop()
            self.instructions.append(TACInstruction("GOTO", cond_lbl))
            self.instructions.append(TACInstruction("LABEL", end_lbl))

        elif isinstance(stmt, DoWhileStmt):
            body_lbl = self.new_label("L_do_body_")
            cond_lbl = self.new_label("L_do_cond_")
            end_lbl = self.new_label("L_do_end_")
            self.instructions.append(TACInstruction("LABEL", body_lbl))
            self._break_stack.append(end_lbl)
            self._continue_stack.append(cond_lbl)
            self._gen_block(stmt.body, create_scope=True)
            self._continue_stack.pop()
            self._break_stack.pop()
            self.instructions.append(TACInstruction("LABEL", cond_lbl))
            cond = self._gen_expr(stmt.condition)
            self.instructions.append(TACInstruction("IF_TRUE", cond, body_lbl))
            self.instructions.append(TACInstruction("LABEL", end_lbl))

        elif isinstance(stmt, SwitchStmt):
            sel = self._gen_expr(stmt.selector)
            case_labels = [self.new_label("L_case_") for _ in stmt.cases]
            default_lbl = self.new_label("L_backup_") if stmt.default_statements is not None else None
            end_lbl = self.new_label("L_switch_end_")

            # Dispatch tests
            for case, lbl in zip(stmt.cases, case_labels):
                t = self.new_temp()
                self.instructions.append(
                    TACInstruction("==", sel, TACConst(case.const_type, case.value), t)
                )
                self.instructions.append(TACInstruction("IF_TRUE", t, lbl))
            self.instructions.append(TACInstruction("GOTO", default_lbl or end_lbl))

            # Case bodies (fallthrough unless bail; executed)
            self._break_stack.append(end_lbl)
            for case, lbl in zip(stmt.cases, case_labels):
                self.instructions.append(TACInstruction("LABEL", lbl))
                self._enter_scope()
                for s in case.statements:
                    self._gen_stmt(s)
                self._exit_scope()
            if stmt.default_statements is not None and default_lbl is not None:
                self.instructions.append(TACInstruction("LABEL", default_lbl))
                self._enter_scope()
                for s in stmt.default_statements:
                    self._gen_stmt(s)
                self._exit_scope()
            self._break_stack.pop()
            self.instructions.append(TACInstruction("LABEL", end_lbl))

        elif isinstance(stmt, ReturnStmt):
            val = self._gen_expr(stmt.value) if stmt.value is not None else None
            self.instructions.append(TACInstruction("RET", val))

        elif isinstance(stmt, InputStmt):
            slot = self._resolve_var(stmt.target.name)
            if stmt.target.index is not None:
                idx = self._gen_expr(stmt.target.index)
                self.instructions.append(TACInstruction("READ_IDX", slot, idx))
            else:
                self.instructions.append(TACInstruction("READ", slot))

        elif isinstance(stmt, OutputStmt):
            val = self._gen_expr(stmt.expr)
            self.instructions.append(TACInstruction("PRINT", val))

        elif isinstance(stmt, BreakStmt):
            self.instructions.append(TACInstruction("GOTO", self._break_stack[-1]))

        elif isinstance(stmt, ContinueStmt):
            self.instructions.append(TACInstruction("GOTO", self._continue_stack[-1]))

    def _gen_expr(self, expr: Expr) -> Any:
        if isinstance(expr, Literal):
            return TACConst(expr.lit_type, expr.value)

        if isinstance(expr, LValue):
            slot = self._resolve_var(expr.name)
            if expr.index is not None:
                idx = self._gen_expr(expr.index)
                t = self.new_temp()
                self.instructions.append(TACInstruction("LOAD_IDX", slot, idx, t))
                return t
            return slot

        if isinstance(expr, CastExpr):
            val = self._gen_expr(expr.operand)
            t = self.new_temp()
            self.instructions.append(TACInstruction("I2F", val, None, t))
            return t

        if isinstance(expr, UnaryExpr):
            val = self._gen_expr(expr.operand)
            t = self.new_temp()
            op = "NEG" if expr.op == "-" else "NOT"
            self.instructions.append(TACInstruction(op, val, None, t))
            return t

        if isinstance(expr, BinaryExpr):
            if expr.op == "AND":
                res = self.new_temp()
                false_lbl = self.new_label("L_and_false_")
                end_lbl = self.new_label("L_and_end_")
                lval = self._gen_expr(expr.left)
                self.instructions.append(TACInstruction("IF_FALSE", lval, false_lbl))
                rval = self._gen_expr(expr.right)
                self.instructions.append(TACInstruction("IF_FALSE", rval, false_lbl))
                self.instructions.append(TACInstruction("ASSIGN", TACConst("legit", True), None, res))
                self.instructions.append(TACInstruction("GOTO", end_lbl))
                self.instructions.append(TACInstruction("LABEL", false_lbl))
                self.instructions.append(TACInstruction("ASSIGN", TACConst("legit", False), None, res))
                self.instructions.append(TACInstruction("LABEL", end_lbl))
                return res

            if expr.op == "OR":
                res = self.new_temp()
                true_lbl = self.new_label("L_or_true_")
                end_lbl = self.new_label("L_or_end_")
                lval = self._gen_expr(expr.left)
                self.instructions.append(TACInstruction("IF_TRUE", lval, true_lbl))
                rval = self._gen_expr(expr.right)
                self.instructions.append(TACInstruction("IF_TRUE", rval, true_lbl))
                self.instructions.append(TACInstruction("ASSIGN", TACConst("legit", False), None, res))
                self.instructions.append(TACInstruction("GOTO", end_lbl))
                self.instructions.append(TACInstruction("LABEL", true_lbl))
                self.instructions.append(TACInstruction("ASSIGN", TACConst("legit", True), None, res))
                self.instructions.append(TACInstruction("LABEL", end_lbl))
                return res

            lval = self._gen_expr(expr.left)
            rval = self._gen_expr(expr.right)
            t = self.new_temp()
            self.instructions.append(TACInstruction(expr.op, lval, rval, t))
            return t

        if isinstance(expr, CallExpr):
            arg_vals = [self._gen_expr(a) for a in expr.args]
            for v in arg_vals:
                self.instructions.append(TACInstruction("PARAM", v))
            res = None if expr.inferred_type == "ricin" else self.new_temp()
            self.instructions.append(TACInstruction("CALL", expr.resolved_callee, len(arg_vals), res))
            return res

        return None


def format_tac(instrs: list[TACInstruction]) -> str:
    lines = []
    for idx, ins in enumerate(instrs):
        prefix = "" if ins.op in ("FUNC_BEGIN", "FUNC_END", "LABEL") else "  "
        lines.append(f"{idx:03d}: {prefix}{ins.format()}")
    return "\n".join(lines)
