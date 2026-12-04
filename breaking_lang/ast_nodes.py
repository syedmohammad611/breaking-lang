"""Abstract Syntax Tree (AST) node definitions for BreakingLang."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ASTNode:
    line: int
    column: int


@dataclass
class Program(ASTNode):
    functions: list["FunctionDecl"]
    main_block: "Block"


@dataclass
class Parameter(ASTNode):
    param_type: str
    name: str


@dataclass
class FunctionDecl(ASTNode):
    return_type: str
    name: str
    params: list[Parameter]
    body: "Block"
    mangled_name: str = ""


@dataclass
class Block(ASTNode):
    statements: list["Statement"]


class Statement(ASTNode):
    pass


@dataclass
class VarDecl(Statement):
    var_type: str
    name: str
    init: Optional["Expr"] = None
    array_size: Optional[int] = None
    array_init: Optional[list["Expr"]] = None


@dataclass
class AssignStmt(Statement):
    target: "LValue"
    value: "Expr"


@dataclass
class ExprStmt(Statement):
    expr: "Expr"


@dataclass
class IfStmt(Statement):
    condition: "Expr"
    then_block: Block
    else_branch: Optional[ASTNode] = None  # Block or nested IfStmt


@dataclass
class ForStmt(Statement):
    init: ASTNode  # VarDecl or AssignStmt
    condition: "Expr"
    update: AssignStmt
    body: Block


@dataclass
class WhileStmt(Statement):
    condition: "Expr"
    body: Block


@dataclass
class DoWhileStmt(Statement):
    body: Block
    condition: "Expr"


@dataclass
class SwitchCase(ASTNode):
    value: Any
    const_type: str
    statements: list[Statement]


@dataclass
class SwitchStmt(Statement):
    selector: "Expr"
    cases: list[SwitchCase]
    default_statements: Optional[list[Statement]] = None


@dataclass
class ReturnStmt(Statement):
    value: Optional["Expr"] = None


@dataclass
class InputStmt(Statement):
    target: "LValue"


@dataclass
class OutputStmt(Statement):
    expr: "Expr"


@dataclass
class BreakStmt(Statement):
    pass


@dataclass
class ContinueStmt(Statement):
    pass


@dataclass
class Expr(ASTNode):
    inferred_type: Optional[str] = field(default=None, init=False, repr=False)


@dataclass
class Literal(Expr):
    lit_type: str
    value: Any


@dataclass
class LValue(Expr):
    name: str
    index: Optional[Expr] = None


@dataclass
class CallExpr(Expr):
    name: str
    args: list[Expr]
    resolved_callee: str = field(default="", init=False, repr=False)


@dataclass
class UnaryExpr(Expr):
    op: str
    operand: Expr


@dataclass
class BinaryExpr(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class CastExpr(Expr):
    """Explicit/implicit widening conversion inserted during semantic SDT."""
    target_type: str
    operand: Expr


def format_ast(node: Any, indent: int = 0) -> str:
    """Pretty-print an AST tree for inspection and viva demonstration."""
    pad = "  " * indent
    if isinstance(node, list):
        return "\n".join(format_ast(item, indent) for item in node)
    if not isinstance(node, ASTNode):
        return f"{pad}{node!r}"
    cls_name = node.__class__.__name__
    extra = f" : {node.inferred_type}" if isinstance(node, Expr) and node.inferred_type else ""
    lines = [f"{pad}{cls_name} (L{node.line}){extra}"]
    for k, v in node.__dict__.items():
        if k in ("line", "column", "inferred_type") or v is None:
            continue
        if isinstance(v, list):
            if not v:
                continue
            lines.append(f"{pad}  {k}:")
            for item in v:
                lines.append(format_ast(item, indent + 2))
        elif isinstance(v, ASTNode):
            lines.append(f"{pad}  {k}:")
            lines.append(format_ast(v, indent + 2))
        else:
            lines.append(f"{pad}  {k}={v!r}")
    return "\n".join(lines)
