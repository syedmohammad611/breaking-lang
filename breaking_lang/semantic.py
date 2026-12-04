"""Phase 4: Syntax-Directed Translation (SDT), Scoped Symbol Table, Type Checking, Overloading & DAG."""

from dataclasses import dataclass, field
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


NUMERIC_TYPES = {"crystal", "purity"}
SCALAR_TYPES = {"crystal", "purity", "flask", "formula", "legit"}


@dataclass
class SemanticErrorDiagnostic:
    line: int
    column: int
    message: str


@dataclass
class Symbol:
    name: str
    sym_type: str
    kind: str  # "var", "array", "param", "func"
    scope_depth: int
    line: int
    array_size: Optional[int] = None
    param_types: tuple[str, ...] = ()
    mangled_name: str = ""


class SymbolTable:
    """Lexical-scope symbol table stack supporting inner-block shadowing."""

    def __init__(self) -> None:
        self.scopes: list[dict[str, Symbol]] = [{}]
        self.all_symbols: list[Symbol] = []

    @property
    def depth(self) -> int:
        return len(self.scopes) - 1

    def enter_scope(self) -> None:
        self.scopes.append({})

    def exit_scope(self) -> None:
        if len(self.scopes) > 1:
            self.scopes.pop()

    def declare(self, sym: Symbol) -> bool:
        current = self.scopes[-1]
        if sym.name in current:
            return False
        current[sym.name] = sym
        self.all_symbols.append(sym)
        return True

    def lookup(self, name: str) -> Optional[Symbol]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None


@dataclass
class DAGNode:
    """Node in an expression Directed Acyclic Graph (DAG)."""

    node_id: int
    op: str
    label: str
    children: list[int] = field(default_factory=list)


def build_ast_dag(stmts: list[Statement]) -> list[DAGNode]:
    """
    Construct a basic-block DAG from straight-line assignments/expressions in an AST
    to demonstrate Phase 4 DAG representation alongside ASTs.
    """
    nodes: list[DAGNode] = []
    expr_map: dict[tuple[Any, ...], int] = {}
    var_node: dict[str, int] = {}

    def get_expr_node(expr: Expr) -> int:
        if isinstance(expr, Literal):
            key = ("LIT", expr.lit_type, expr.value)
            if key not in expr_map:
                nid = len(nodes)
                nodes.append(DAGNode(nid, "LIT", repr(expr.value)))
                expr_map[key] = nid
            return expr_map[key]
        if isinstance(expr, LValue) and expr.index is None:
            if expr.name in var_node:
                return var_node[expr.name]
            nid = len(nodes)
            nodes.append(DAGNode(nid, "VAR", expr.name))
            var_node[expr.name] = nid
            return nid
        if isinstance(expr, UnaryExpr):
            c = get_expr_node(expr.operand)
            key = ("UNARY", expr.op, c)
            if key not in expr_map:
                nid = len(nodes)
                nodes.append(DAGNode(nid, expr.op, expr.op, [c]))
                expr_map[key] = nid
            return expr_map[key]
        if isinstance(expr, BinaryExpr):
            l = get_expr_node(expr.left)
            r = get_expr_node(expr.right)
            key = ("BIN", expr.op, l, r)
            if key not in expr_map:
                nid = len(nodes)
                nodes.append(DAGNode(nid, expr.op, expr.op, [l, r]))
                expr_map[key] = nid
            return expr_map[key]
        if isinstance(expr, CastExpr):
            c = get_expr_node(expr.operand)
            key = ("CAST", expr.target_type, c)
            if key not in expr_map:
                nid = len(nodes)
                nodes.append(DAGNode(nid, "I2F", f"to_{expr.target_type}", [c]))
                expr_map[key] = nid
            return expr_map[key]
        nid = len(nodes)
        nodes.append(DAGNode(nid, expr.__class__.__name__, expr.__class__.__name__))
        return nid

    for s in stmts:
        if isinstance(s, VarDecl) and s.init is not None:
            nid = get_expr_node(s.init)
            var_node[s.name] = nid
        elif isinstance(s, AssignStmt) and s.target.index is None:
            nid = get_expr_node(s.value)
            var_node[s.target.name] = nid
    return nodes


class SemanticAnalyzer:
    """
    Implements Phase 4 SDT & Semantic Analysis:
    - Pass 1: Collect function signatures (supporting overloading by parameter tuple).
    - Pass 2: L-attributed top-down context (scope, expected return, loop/switch depth)
              and S-attributed bottom-up expression type synthesis + widening.
    """

    def __init__(self) -> None:
        self.symtab = SymbolTable()
        self.functions: dict[tuple[str, tuple[str, ...]], FunctionDecl] = {}
        self.functions_by_name: dict[str, list[FunctionDecl]] = {}
        self.errors: list[SemanticErrorDiagnostic] = []
        self.current_return_type: str = "ricin"
        self.loop_depth: int = 0
        self.switch_depth: int = 0
        self.sdt_trace: list[str] = []

    def _error(self, line: int, col: int, msg: str) -> None:
        self.errors.append(SemanticErrorDiagnostic(line, col, msg))

    def analyze(self, program: Program) -> None:
        # Pass 1: Register all function signatures (supports overloading)
        for fn in program.functions:
            ptypes = tuple(p.param_type for p in fn.params)
            sig = (fn.name, ptypes)
            if sig in self.functions:
                self._error(fn.line, fn.column, f"Duplicate function overload '{fn.name}({', '.join(ptypes)})'")
                continue
            mangled = f"{fn.name}__{'_'.join(ptypes) if ptypes else 'void'}"
            fn.mangled_name = mangled
            self.functions[sig] = fn
            self.functions_by_name.setdefault(fn.name, []).append(fn)
            self.symtab.all_symbols.append(
                Symbol(
                    name=fn.name,
                    sym_type=fn.return_type,
                    kind="func",
                    scope_depth=0,
                    line=fn.line,
                    param_types=ptypes,
                    mangled_name=mangled,
                )
            )

        # Pass 2: Analyze function bodies & main block
        for fn in program.functions:
            self._analyze_function(fn)

        self.current_return_type = "ricin"
        self._analyze_block(program.main_block, create_scope=True)

    def _analyze_function(self, fn: FunctionDecl) -> None:
        self.symtab.enter_scope()
        self.current_return_type = fn.return_type
        for p in fn.params:
            ok = self.symtab.declare(
                Symbol(p.name, p.param_type, "param", self.symtab.depth, p.line)
            )
            if not ok:
                self._error(p.line, p.column, f"Duplicate parameter '{p.name}' in function '{fn.name}'")
        self._analyze_block(fn.body, create_scope=False)
        if fn.return_type != "ricin" and not self._block_always_returns(fn.body):
            self._error(
                fn.line,
                fn.column,
                f"Non-ricin function '{fn.name}' must return '{fn.return_type}' on all control paths",
            )
        self.symtab.exit_scope()

    def _block_always_returns(self, block: Block) -> bool:
        for stmt in block.statements:
            if isinstance(stmt, ReturnStmt):
                return True
            if isinstance(stmt, IfStmt) and stmt.else_branch is not None:
                then_ret = self._block_always_returns(stmt.then_block)
                else_ret = (
                    self._block_always_returns(stmt.else_branch)
                    if isinstance(stmt.else_branch, Block)
                    else self._stmt_always_returns(stmt.else_branch)
                )
                if then_ret and else_ret:
                    return True
        return False

    def _stmt_always_returns(self, stmt: Statement) -> bool:
        if isinstance(stmt, ReturnStmt):
            return True
        if isinstance(stmt, IfStmt) and stmt.else_branch is not None:
            then_ret = self._block_always_returns(stmt.then_block)
            else_ret = (
                self._block_always_returns(stmt.else_branch)
                if isinstance(stmt.else_branch, Block)
                else self._stmt_always_returns(stmt.else_branch)
            )
            return then_ret and else_ret
        return False

    def _analyze_block(self, block: Block, create_scope: bool = True) -> None:
        if create_scope:
            self.symtab.enter_scope()
        for stmt in block.statements:
            self._analyze_stmt(stmt)
        if create_scope:
            self.symtab.exit_scope()

    def _analyze_stmt(self, stmt: Statement) -> None:
        if isinstance(stmt, VarDecl):
            self._analyze_vardecl(stmt)
        elif isinstance(stmt, AssignStmt):
            self._analyze_assign(stmt)
        elif isinstance(stmt, ExprStmt):
            self._analyze_expr(stmt.expr)
        elif isinstance(stmt, IfStmt):
            cond_t = self._analyze_expr(stmt.condition)
            if cond_t and cond_t != "legit":
                self._error(stmt.condition.line, stmt.condition.column, f"Condition must be 'legit', got '{cond_t}'")
            self._analyze_block(stmt.then_block, create_scope=True)
            if isinstance(stmt.else_branch, Block):
                self._analyze_block(stmt.else_branch, create_scope=True)
            elif isinstance(stmt.else_branch, IfStmt):
                self._analyze_stmt(stmt.else_branch)
        elif isinstance(stmt, ForStmt):
            self.symtab.enter_scope()
            if isinstance(stmt.init, VarDecl):
                self._analyze_vardecl(stmt.init)
            elif isinstance(stmt.init, AssignStmt):
                self._analyze_assign(stmt.init)
            cond_t = self._analyze_expr(stmt.condition)
            if cond_t and cond_t != "legit":
                self._error(stmt.condition.line, stmt.condition.column, f"For-loop condition must be 'legit', got '{cond_t}'")
            self._analyze_assign(stmt.update)
            self.loop_depth += 1
            self._analyze_block(stmt.body, create_scope=False)
            self.loop_depth -= 1
            self.symtab.exit_scope()
        elif isinstance(stmt, WhileStmt):
            cond_t = self._analyze_expr(stmt.condition)
            if cond_t and cond_t != "legit":
                self._error(stmt.condition.line, stmt.condition.column, f"While condition must be 'legit', got '{cond_t}'")
            self.loop_depth += 1
            self._analyze_block(stmt.body, create_scope=True)
            self.loop_depth -= 1
        elif isinstance(stmt, DoWhileStmt):
            self.loop_depth += 1
            self._analyze_block(stmt.body, create_scope=True)
            self.loop_depth -= 1
            cond_t = self._analyze_expr(stmt.condition)
            if cond_t and cond_t != "legit":
                self._error(stmt.condition.line, stmt.condition.column, f"Do-while condition must be 'legit', got '{cond_t}'")
        elif isinstance(stmt, SwitchStmt):
            sel_t = self._analyze_expr(stmt.selector)
            if sel_t and sel_t not in ("crystal", "flask"):
                self._error(stmt.selector.line, stmt.selector.column, f"Switch selector must be 'crystal' or 'flask', got '{sel_t}'")
            seen_cases: set[Any] = set()
            self.switch_depth += 1
            for case in stmt.cases:
                if sel_t and case.const_type != sel_t:
                    self._error(case.line, case.column, f"Case label type '{case.const_type}' does not match switch '{sel_t}'")
                if case.value in seen_cases:
                    self._error(case.line, case.column, f"Duplicate batch case value {case.value!r}")
                seen_cases.add(case.value)
                self.symtab.enter_scope()
                for s in case.statements:
                    self._analyze_stmt(s)
                self.symtab.exit_scope()
            if stmt.default_statements is not None:
                self.symtab.enter_scope()
                for s in stmt.default_statements:
                    self._analyze_stmt(s)
                self.symtab.exit_scope()
            self.switch_depth -= 1
        elif isinstance(stmt, ReturnStmt):
            if self.current_return_type == "ricin":
                if stmt.value is not None:
                    self._error(stmt.line, stmt.column, "Cannot return a value from 'ricin' function")
            else:
                if stmt.value is None:
                    self._error(stmt.line, stmt.column, f"Expected return value of type '{self.current_return_type}'")
                else:
                    val_t = self._analyze_expr(stmt.value)
                    if val_t:
                        widen = self._check_assignable(self.current_return_type, val_t, stmt.line, stmt.column, "return")
                        if widen:
                            stmt.value = self._wrap_cast(stmt.value, self.current_return_type)
        elif isinstance(stmt, InputStmt):
            t = self._analyze_lvalue(stmt.target, allow_array_name=False)
            if t and t not in SCALAR_TYPES:
                self._error(stmt.line, stmt.column, f"Cannot interrogate into '{t}'")
        elif isinstance(stmt, OutputStmt):
            self._analyze_expr(stmt.expr)
        elif isinstance(stmt, BreakStmt):
            if self.loop_depth == 0 and self.switch_depth == 0:
                self._error(stmt.line, stmt.column, "'bail' used outside loop or cartel")
        elif isinstance(stmt, ContinueStmt):
            if self.loop_depth == 0:
                self._error(stmt.line, stmt.column, "'nextCook' used outside loop")

    def _analyze_vardecl(self, decl: VarDecl) -> None:
        is_arr = decl.array_size is not None
        if is_arr and decl.array_size <= 0:
            self._error(decl.line, decl.column, f"Array '{decl.name}' size must be > 0")

        sym = Symbol(
            name=decl.name,
            sym_type=decl.var_type,
            kind="array" if is_arr else "var",
            scope_depth=self.symtab.depth,
            line=decl.line,
            array_size=decl.array_size,
        )
        # L-attributed SDT: inherited type from <data_type> bound to declarator
        self.sdt_trace.append(
            f"L-SDT (L{decl.line}): decl '{decl.name}' inherits type '{decl.var_type}' at scope {self.symtab.depth}"
        )
        if not self.symtab.declare(sym):
            self._error(decl.line, decl.column, f"Redeclaration of '{decl.name}' in same scope")

        if decl.init is not None:
            rhs_t = self._analyze_expr(decl.init)
            if rhs_t:
                widen = self._check_assignable(decl.var_type, rhs_t, decl.line, decl.column, "initialization")
                if widen:
                    decl.init = self._wrap_cast(decl.init, decl.var_type)

        if decl.array_init is not None:
            if decl.array_size is not None and len(decl.array_init) != decl.array_size:
                self._error(
                    decl.line,
                    decl.column,
                    f"Array '{decl.name}' expects {decl.array_size} initializers, got {len(decl.array_init)}",
                )
            for idx, item in enumerate(decl.array_init):
                it = self._analyze_expr(item)
                if it:
                    widen = self._check_assignable(decl.var_type, it, item.line, item.column, "array element init")
                    if widen:
                        decl.array_init[idx] = self._wrap_cast(item, decl.var_type)

    def _analyze_assign(self, stmt: AssignStmt) -> None:
        lhs_t = self._analyze_lvalue(stmt.target, allow_array_name=False)
        rhs_t = self._analyze_expr(stmt.value)
        if lhs_t and rhs_t:
            widen = self._check_assignable(lhs_t, rhs_t, stmt.line, stmt.column, "assignment")
            if widen:
                stmt.value = self._wrap_cast(stmt.value, lhs_t)

    def _analyze_lvalue(self, lv: LValue, allow_array_name: bool) -> Optional[str]:
        sym = self.symtab.lookup(lv.name)
        if sym is None:
            self._error(lv.line, lv.column, f"Undeclared identifier '{lv.name}'")
            return None
        if sym.kind == "array":
            if lv.index is None:
                if not allow_array_name:
                    self._error(lv.line, lv.column, f"Array '{lv.name}' cannot be used without an index")
                return None
            idx_t = self._analyze_expr(lv.index)
            if idx_t and idx_t != "crystal":
                self._error(lv.index.line, lv.index.column, f"Array index must be 'crystal', got '{idx_t}'")
            lv.inferred_type = sym.sym_type
            return sym.sym_type
        if lv.index is not None:
            self._error(lv.line, lv.column, f"Scalar variable '{lv.name}' cannot be indexed")
            return None
        lv.inferred_type = sym.sym_type
        return sym.sym_type

    def _check_assignable(self, target_t: str, source_t: str, line: int, col: int, ctx: str) -> bool:
        """Return True if implicit widening (crystal -> purity) is needed."""
        if target_t == source_t:
            return False
        if target_t == "purity" and source_t == "crystal":
            return True
        self._error(line, col, f"Type mismatch in {ctx}: cannot convert '{source_t}' to '{target_t}'")
        return False

    def _wrap_cast(self, expr: Expr, target_t: str) -> CastExpr:
        cast = CastExpr(expr.line, expr.column, target_t, expr)
        cast.inferred_type = target_t
        return cast

    def _analyze_expr(self, expr: Expr) -> Optional[str]:
        if isinstance(expr, Literal):
            expr.inferred_type = expr.lit_type
            return expr.lit_type

        if isinstance(expr, LValue):
            return self._analyze_lvalue(expr, allow_array_name=False)

        if isinstance(expr, CastExpr):
            self._analyze_expr(expr.operand)
            expr.inferred_type = expr.target_type
            return expr.target_type

        if isinstance(expr, UnaryExpr):
            op_t = self._analyze_expr(expr.operand)
            if op_t is None:
                return None
            if expr.op == "NOT":
                if op_t != "legit":
                    self._error(expr.line, expr.column, f"'NOT' expects 'legit', got '{op_t}'")
                    return None
                expr.inferred_type = "legit"
                return "legit"
            if expr.op == "-":
                if op_t not in NUMERIC_TYPES:
                    self._error(expr.line, expr.column, f"Unary '-' expects numeric type, got '{op_t}'")
                    return None
                expr.inferred_type = op_t
                return op_t

        if isinstance(expr, BinaryExpr):
            lt = self._analyze_expr(expr.left)
            rt = self._analyze_expr(expr.right)
            if lt is None or rt is None:
                return None

            if expr.op in ("AND", "OR"):
                if lt != "legit" or rt != "legit":
                    self._error(expr.line, expr.column, f"'{expr.op}' requires 'legit' operands, got '{lt}' and '{rt}'")
                    return None
                expr.inferred_type = "legit"
                return "legit"

            if expr.op in ("==", "!="):
                if lt == rt and lt in SCALAR_TYPES:
                    expr.inferred_type = "legit"
                    return "legit"
                if lt in NUMERIC_TYPES and rt in NUMERIC_TYPES:
                    if lt == "crystal":
                        expr.left = self._wrap_cast(expr.left, "purity")
                    else:
                        expr.right = self._wrap_cast(expr.right, "purity")
                    expr.inferred_type = "legit"
                    return "legit"
                self._error(expr.line, expr.column, f"Cannot compare '{lt}' and '{rt}' with '{expr.op}'")
                return None

            if expr.op in (">", "<", ">=", "<="):
                if lt in NUMERIC_TYPES and rt in NUMERIC_TYPES:
                    if lt != rt:
                        if lt == "crystal":
                            expr.left = self._wrap_cast(expr.left, "purity")
                        else:
                            expr.right = self._wrap_cast(expr.right, "purity")
                    expr.inferred_type = "legit"
                    return "legit"
                if lt == "flask" and rt == "flask":
                    expr.inferred_type = "legit"
                    return "legit"
                self._error(expr.line, expr.column, f"Relational '{expr.op}' incompatible with '{lt}' and '{rt}'")
                return None

            if expr.op == "%":
                if lt != "crystal" or rt != "crystal":
                    self._error(expr.line, expr.column, f"Modulo '%' requires 'crystal' operands, got '{lt}' and '{rt}'")
                    return None
                expr.inferred_type = "crystal"
                return "crystal"

            if expr.op == "+" and lt == "formula" and rt == "formula":
                # Polymorphic '+' for formula string concatenation
                expr.inferred_type = "formula"
                return "formula"

            if expr.op in ("+", "-", "*", "/"):
                if lt in NUMERIC_TYPES and rt in NUMERIC_TYPES:
                    res_t = "purity" if ("purity" in (lt, rt)) else "crystal"
                    if lt != res_t:
                        expr.left = self._wrap_cast(expr.left, res_t)
                    if rt != res_t:
                        expr.right = self._wrap_cast(expr.right, res_t)
                    expr.inferred_type = res_t
                    # S-attributed SDT: synthesize result type from children
                    self.sdt_trace.append(
                        f"S-SDT (L{expr.line}): '{expr.op}'({lt}, {rt}) => synthesized '{res_t}'"
                    )
                    return res_t
                self._error(expr.line, expr.column, f"Operator '{expr.op}' incompatible with '{lt}' and '{rt}'")
                return None

        if isinstance(expr, CallExpr):
            arg_types = [self._analyze_expr(a) for a in expr.args]
            if any(t is None for t in arg_types):
                return None
            candidates = self.functions_by_name.get(expr.name, [])
            if not candidates:
                self._error(expr.line, expr.column, f"Undeclared function '{expr.name}'")
                return None

            # Exact overload match first
            exact = [fn for fn in candidates if tuple(p.param_type for p in fn.params) == tuple(arg_types)]
            if exact:
                chosen = exact[0]
                expr.resolved_callee = chosen.mangled_name
                expr.inferred_type = chosen.return_type
                return chosen.return_type

            # Widening overload match (crystal -> purity)
            widen_matches = []
            for fn in candidates:
                if len(fn.params) != len(arg_types):
                    continue
                ok = True
                for p, at in zip(fn.params, arg_types):
                    if p.param_type == at:
                        continue
                    if p.param_type == "purity" and at == "crystal":
                        continue
                    ok = False
                    break
                if ok:
                    widen_matches.append(fn)

            if len(widen_matches) == 1:
                chosen = widen_matches[0]
                for i, (p, at) in enumerate(zip(chosen.params, arg_types)):
                    if p.param_type == "purity" and at == "crystal":
                        expr.args[i] = self._wrap_cast(expr.args[i], "purity")
                expr.resolved_callee = chosen.mangled_name
                expr.inferred_type = chosen.return_type
                return chosen.return_type

            if len(widen_matches) > 1:
                self._error(expr.line, expr.column, f"Ambiguous overloaded call to '{expr.name}'")
                return None

            self._error(
                expr.line,
                expr.column,
                f"No matching overload for '{expr.name}({', '.join(arg_types)})'",
            )
            return None

        return None
