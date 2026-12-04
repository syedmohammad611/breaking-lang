"""Phase 7: Target Code Generation (8-Register RISC ISA, Liveness Register Allocator, DAG & Cost Model)."""

from dataclasses import dataclass, field
from typing import Any, Optional
from .tac import TACConst, TACInstruction


INSTRUCTION_COST: dict[str, int] = {
    "MOV": 1,
    "ADD": 1,
    "SUB": 1,
    "MUL": 1,
    "DIV": 1,
    "MOD": 1,
    "NEG": 1,
    "NOT": 1,
    "I2F": 1,
    "CMP_GT": 1,
    "CMP_LT": 1,
    "CMP_GE": 1,
    "CMP_LE": 1,
    "CMP_EQ": 1,
    "CMP_NE": 1,
    "JMP": 1,
    "JZ": 1,
    "JNZ": 1,
    "ARG": 1,
    "RET": 1,
    "ALLOC": 1,
    "HALT": 1,
    "LOAD": 2,
    "STORE": 2,
    "LDIDX": 2,
    "STIDX": 2,
    "READ": 2,
    "READ_IDX": 2,
    "PRINT": 2,
    "CALL": 3,
}

TAC_TO_ALU = {
    "+": "ADD",
    "-": "SUB",
    "*": "MUL",
    "/": "DIV",
    "%": "MOD",
    ">": "CMP_GT",
    "<": "CMP_LT",
    ">=": "CMP_GE",
    "<=": "CMP_LE",
    "==": "CMP_EQ",
    "!=": "CMP_NE",
}


@dataclass
class TargetInstruction:
    op: str
    args: tuple[Any, ...] = ()

    @property
    def cost(self) -> int:
        return INSTRUCTION_COST.get(self.op, 0)

    def format(self) -> str:
        if self.op == "FUNC":
            name, params = self.args
            return f"FUNC {name}({', '.join(params)}):"
        if self.op == "ENDFUNC":
            return f"ENDFUNC {self.args[0]}"
        if self.op == "LABEL":
            return f"{self.args[0]}:"
        if self.op == "HALT":
            return "HALT"
        formatted_args = []
        for a in self.args:
            if isinstance(a, TACConst):
                formatted_args.append(str(a))
            elif a is None:
                formatted_args.append("NONE")
            else:
                formatted_args.append(str(a))
        return f"  {self.op} {', '.join(formatted_args)}"


@dataclass
class CodegenResult:
    instructions: list[TargetInstruction]
    register_map: dict[str, str]
    total_cost: int
    cost_breakdown: dict[str, int] = field(default_factory=dict)


class RegisterAllocator:
    """
    Linear/next-use register allocator over R0–R5 (R6–R7 reserved as scratch).
    Allocates registers to TAC temporaries and spills to frame memory when full.
    """

    POOL = ("R0", "R1", "R2", "R3", "R4", "R5")

    def __init__(self, func_instrs: list[TACInstruction]) -> None:
        self.last_use: dict[str, int] = {}
        for idx, ins in enumerate(func_instrs):
            for op in (ins.arg1, ins.arg2):
                if isinstance(op, str) and op.startswith("t") and op[1:].isdigit():
                    self.last_use[op] = idx
            if ins.op == "STORE_IDX" and isinstance(ins.arg2, str) and ins.arg2.startswith("t"):
                self.last_use[ins.arg2] = idx
        self.temp_to_loc: dict[str, str] = {}
        self.reg_owner: dict[str, Optional[str]] = {r: None for r in self.POOL}
        self.history: dict[str, str] = {}

    def allocate_dest(self, temp: str, idx: int, emit_fn) -> str:
        # Free any registers whose temps are dead before idx
        for r, owner in list(self.reg_owner.items()):
            if owner is not None and self.last_use.get(owner, -1) < idx:
                self.reg_owner[r] = None

        if temp in self.temp_to_loc and self.temp_to_loc[temp].startswith("R"):
            return self.temp_to_loc[temp]

        for r in self.POOL:
            if self.reg_owner[r] is None:
                self.reg_owner[r] = temp
                self.temp_to_loc[temp] = r
                self.history[temp] = r
                return r

        # Spill the register whose owner has the farthest next use
        victim_reg = max(
            self.POOL,
            key=lambda r: self.last_use.get(self.reg_owner[r] or "", 10**9),
        )
        victim_temp = self.reg_owner[victim_reg]
        if victim_temp:
            spill_slot = f"__spill_{victim_temp}"
            emit_fn(TargetInstruction("STORE", (spill_slot, victim_reg)))
            self.temp_to_loc[victim_temp] = spill_slot
            self.history[victim_temp] = f"{victim_reg} -> {spill_slot}"

        self.reg_owner[victim_reg] = temp
        self.temp_to_loc[temp] = victim_reg
        self.history[temp] = victim_reg
        return victim_reg

    def load_temp(self, temp: str, scratch: str, emit_fn) -> str:
        loc = self.temp_to_loc.get(temp)
        if loc and loc.startswith("R"):
            return loc
        if loc:
            emit_fn(TargetInstruction("LOAD", (scratch, loc)))
            return scratch
        emit_fn(TargetInstruction("LOAD", (scratch, temp)))
        return scratch


class CodeGenerator:
    """Translates optimized TAC into 8-register target instructions with cost tracking."""

    def generate(self, tac_instrs: list[TACInstruction]) -> CodegenResult:
        out: list[TargetInstruction] = []
        reg_summary: dict[str, str] = {}

        # Split by function
        funcs: list[list[TACInstruction]] = []
        cur: list[TACInstruction] = []
        for ins in tac_instrs:
            cur.append(ins)
            if ins.op == "FUNC_END":
                funcs.append(cur)
                cur = []
        if cur:
            funcs.append(cur)

        for fn in funcs:
            fn_out, fn_regs = self._gen_function(fn)
            out.extend(fn_out)
            fname = fn[0].arg1 if fn and fn[0].op == "FUNC_BEGIN" else "main"
            for t, r in fn_regs.items():
                reg_summary[f"{fname}.{t}"] = r

        out.append(TargetInstruction("HALT", ()))

        total_cost = sum(ins.cost for ins in out)
        breakdown = {"ALU/Control": 0, "Memory/IO": 0, "Calls": 0}
        for ins in out:
            c = ins.cost
            if c == 0:
                continue
            if ins.op == "CALL":
                breakdown["Calls"] += c
            elif ins.op in ("LOAD", "STORE", "LDIDX", "STIDX", "READ", "READ_IDX", "PRINT"):
                breakdown["Memory/IO"] += c
            else:
                breakdown["ALU/Control"] += c

        return CodegenResult(
            instructions=out,
            register_map=reg_summary,
            total_cost=total_cost,
            cost_breakdown=breakdown,
        )

    def _is_temp(self, operand: Any) -> bool:
        return isinstance(operand, str) and operand.startswith("t") and operand[1:].isdigit()

    def _gen_function(self, fn: list[TACInstruction]) -> tuple[list[TargetInstruction], dict[str, str]]:
        out: list[TargetInstruction] = []
        alloc = RegisterAllocator(fn)
        var_types: dict[str, str] = {}

        def emit(ins: TargetInstruction) -> None:
            out.append(ins)

        def materialize(operand: Any, scratch: str) -> str:
            if isinstance(operand, TACConst):
                emit(TargetInstruction("MOV", (scratch, operand)))
                return scratch
            if self._is_temp(operand):
                return alloc.load_temp(operand, scratch, emit)
            emit(TargetInstruction("LOAD", (scratch, str(operand))))
            return scratch

        def store_result(dest: str, reg: str) -> None:
            if self._is_temp(dest):
                dreg = alloc.allocate_dest(dest, idx, emit)
                if dreg != reg:
                    emit(TargetInstruction("MOV", (dreg, reg)))
            else:
                emit(TargetInstruction("STORE", (dest, reg)))

        for idx, ins in enumerate(fn):
            op = ins.op
            if op == "FUNC_BEGIN":
                emit(TargetInstruction("FUNC", (ins.arg1, tuple(ins.arg2 or ()))))
            elif op == "FUNC_END":
                emit(TargetInstruction("ENDFUNC", (ins.arg1,)))
            elif op == "LABEL":
                emit(TargetInstruction("LABEL", (ins.arg1,)))
            elif op == "DECL":
                var_types[ins.result] = ins.arg1
            elif op == "ALLOC_ARR":
                var_types[ins.result] = ins.arg2
                emit(TargetInstruction("ALLOC", (ins.result, ins.arg1)))
            elif op == "ASSIGN":
                if self._is_temp(ins.result):
                    dreg = alloc.allocate_dest(ins.result, idx, emit)
                    if isinstance(ins.arg1, TACConst):
                        emit(TargetInstruction("MOV", (dreg, ins.arg1)))
                    elif self._is_temp(ins.arg1):
                        sreg = alloc.load_temp(ins.arg1, "R6", emit)
                        if sreg != dreg:
                            emit(TargetInstruction("MOV", (dreg, sreg)))
                    else:
                        emit(TargetInstruction("LOAD", (dreg, ins.arg1)))
                else:
                    sreg = materialize(ins.arg1, "R6")
                    emit(TargetInstruction("STORE", (ins.result, sreg)))

            elif op in TAC_TO_ALU:
                target_op = TAC_TO_ALU[op]
                r1 = materialize(ins.arg1, "R6")
                r2 = materialize(ins.arg2, "R7")
                if self._is_temp(ins.result):
                    dreg = alloc.allocate_dest(ins.result, idx, emit)
                    emit(TargetInstruction(target_op, (dreg, r1, r2)))
                else:
                    emit(TargetInstruction(target_op, ("R6", r1, r2)))
                    emit(TargetInstruction("STORE", (ins.result, "R6")))

            elif op in ("NEG", "NOT", "I2F"):
                r1 = materialize(ins.arg1, "R6")
                if self._is_temp(ins.result):
                    dreg = alloc.allocate_dest(ins.result, idx, emit)
                    emit(TargetInstruction(op, (dreg, r1)))
                else:
                    emit(TargetInstruction(op, ("R6", r1)))
                    emit(TargetInstruction("STORE", (ins.result, "R6")))

            elif op == "LOAD_IDX":
                r_idx = materialize(ins.arg2, "R7")
                if self._is_temp(ins.result):
                    dreg = alloc.allocate_dest(ins.result, idx, emit)
                    emit(TargetInstruction("LDIDX", (dreg, ins.arg1, r_idx)))
                else:
                    emit(TargetInstruction("LDIDX", ("R6", ins.arg1, r_idx)))
                    emit(TargetInstruction("STORE", (ins.result, "R6")))

            elif op == "STORE_IDX":
                r_idx = materialize(ins.arg1, "R6")
                r_val = materialize(ins.arg2, "R7")
                emit(TargetInstruction("STIDX", (ins.result, r_idx, r_val)))

            elif op == "GOTO":
                emit(TargetInstruction("JMP", (ins.arg1,)))

            elif op == "IF_FALSE":
                r1 = materialize(ins.arg1, "R6")
                emit(TargetInstruction("JZ", (r1, ins.arg2)))

            elif op == "IF_TRUE":
                r1 = materialize(ins.arg1, "R6")
                emit(TargetInstruction("JNZ", (r1, ins.arg2)))

            elif op == "PARAM":
                r1 = materialize(ins.arg1, "R6")
                emit(TargetInstruction("ARG", (r1,)))

            elif op == "CALL":
                dreg = alloc.allocate_dest(ins.result, idx, emit) if ins.result else None
                emit(TargetInstruction("CALL", (ins.arg1, ins.arg2, dreg)))

            elif op == "RET":
                if ins.arg1 is not None:
                    r1 = materialize(ins.arg1, "R6")
                    emit(TargetInstruction("RET", (r1,)))
                else:
                    emit(TargetInstruction("RET", (None,)))

            elif op == "READ":
                vtype = var_types.get(ins.arg1, "formula")
                emit(TargetInstruction("READ", (ins.arg1, vtype)))

            elif op == "READ_IDX":
                vtype = var_types.get(ins.arg1, "formula")
                r_idx = materialize(ins.arg2, "R7")
                emit(TargetInstruction("READ_IDX", (ins.arg1, r_idx, vtype)))

            elif op == "PRINT":
                r1 = materialize(ins.arg1, "R6")
                emit(TargetInstruction("PRINT", (r1,)))

        return out, alloc.history


def format_assembly(result: CodegenResult) -> str:
    lines = []
    for ins in result.instructions:
        lines.append(ins.format())
    lines.append("")
    lines.append("; --- Register Allocation Map ---")
    for k, v in result.register_map.items():
        lines.append(f";   {k} -> {v}")
    lines.append(f"; --- Static Instruction Cost: {result.total_cost} units {result.cost_breakdown} ---")
    return "\n".join(lines)
