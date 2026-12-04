"""Phase 7: Simulated 8-Register Virtual Machine with Runtime Safety Checks."""

from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from .codegen import TargetInstruction
from .tac import TACConst


class VMRuntimeError(Exception):
    """Raised when a checked runtime trap occurs (div-by-zero, bounds, uninitialized)."""


_UNINIT = object()


@dataclass
class Frame:
    func_name: str
    slots: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, list[Any]] = field(default_factory=dict)
    regs: dict[str, Any] = field(default_factory=lambda: {f"R{i}": None for i in range(8)})
    return_pc: int = -1
    return_dest: Optional[str] = None


class VirtualMachine:
    """Executes BreakingLang 8-register target instructions."""

    def __init__(
        self,
        instructions: list[TargetInstruction],
        stdin_lines: Optional[list[str]] = None,
        output_cb: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.instructions = instructions
        self.stdin = list(stdin_lines or [])
        self.stdin_idx = 0
        self.outputs: list[str] = []
        self.output_cb = output_cb

        self.func_entry: dict[str, tuple[int, tuple[str, ...]]] = {}
        self.labels: dict[tuple[str, str], int] = {}
        self._index_program()

    def _index_program(self) -> None:
        cur_func = ""
        for idx, ins in enumerate(self.instructions):
            if ins.op == "FUNC":
                cur_func = ins.args[0]
                self.func_entry[cur_func] = (idx + 1, ins.args[1])
            elif ins.op == "LABEL":
                self.labels[(cur_func, ins.args[0])] = idx

    def _read_input(self, vtype: str) -> Any:
        if self.stdin_idx < len(self.stdin):
            raw = self.stdin[self.stdin_idx]
            self.stdin_idx += 1
        else:
            raw = input()
        raw_s = raw.strip()
        try:
            if vtype == "crystal":
                return int(raw_s)
            if vtype == "purity":
                return float(raw_s)
            if vtype == "legit":
                if raw_s in ("pure", "true", "1"):
                    return True
                if raw_s in ("bunk", "false", "0"):
                    return False
                raise ValueError(raw_s)
            if vtype == "flask":
                if len(raw_s) != 1:
                    raise ValueError(raw_s)
                return raw_s
            return raw.rstrip("\r\n")
        except ValueError as exc:
            raise VMRuntimeError(f"Invalid input '{raw_s}' for type '{vtype}'") from exc

    def _format_output(self, val: Any) -> str:
        if isinstance(val, bool):
            return "pure" if val else "bunk"
        return str(val)

    def run(self, max_steps: int = 200_000) -> list[str]:
        if "heisenberg" not in self.func_entry:
            raise VMRuntimeError("Missing 'heisenberg' entry point")

        entry_pc, _ = self.func_entry["heisenberg"]
        frames: list[Frame] = [Frame("heisenberg")]
        arg_stack: list[Any] = []
        pc = entry_pc
        steps = 0

        while 0 <= pc < len(self.instructions):
            steps += 1
            if steps > max_steps:
                raise VMRuntimeError("Execution step limit exceeded (infinite loop guard)")

            ins = self.instructions[pc]
            op = ins.op
            frame = frames[-1]

            if op == "HALT" or op == "ENDFUNC":
                if len(frames) == 1:
                    break
                # Implicit void return on reaching ENDFUNC
                caller_ret_pc = frame.return_pc
                frames.pop()
                pc = caller_ret_pc
                continue

            if op == "LABEL":
                pc += 1
                continue

            if op == "MOV":
                dst, src = ins.args
                if isinstance(src, TACConst):
                    frame.regs[dst] = src.value
                else:
                    frame.regs[dst] = frame.regs[src]
                pc += 1

            elif op == "LOAD":
                dst, slot = ins.args
                if slot not in frame.slots or frame.slots[slot] is _UNINIT:
                    raise VMRuntimeError(f"Read of uninitialized variable '{slot}'")
                frame.regs[dst] = frame.slots[slot]
                pc += 1

            elif op == "STORE":
                slot, src = ins.args
                frame.slots[slot] = frame.regs[src]
                pc += 1

            elif op == "ALLOC":
                slot, size = ins.args
                frame.arrays[slot] = [_UNINIT] * int(size)
                pc += 1

            elif op == "LDIDX":
                dst, slot, r_idx = ins.args
                idx = frame.regs[r_idx]
                arr = frame.arrays.get(slot)
                if arr is None or not isinstance(idx, int) or idx < 0 or idx >= len(arr):
                    raise VMRuntimeError(f"Array index out of bounds: {slot}[{idx}]")
                if arr[idx] is _UNINIT:
                    raise VMRuntimeError(f"Read of uninitialized array element {slot}[{idx}]")
                frame.regs[dst] = arr[idx]
                pc += 1

            elif op == "STIDX":
                slot, r_idx, r_val = ins.args
                idx = frame.regs[r_idx]
                arr = frame.arrays.get(slot)
                if arr is None or not isinstance(idx, int) or idx < 0 or idx >= len(arr):
                    raise VMRuntimeError(f"Array index out of bounds: {slot}[{idx}]")
                arr[idx] = frame.regs[r_val]
                pc += 1

            elif op in ("ADD", "SUB", "MUL", "DIV", "MOD", "CMP_GT", "CMP_LT", "CMP_GE", "CMP_LE", "CMP_EQ", "CMP_NE"):
                dst, ra, rb = ins.args
                a, b = frame.regs[ra], frame.regs[rb]
                if op == "ADD":
                    frame.regs[dst] = a + b
                elif op == "SUB":
                    frame.regs[dst] = a - b
                elif op == "MUL":
                    frame.regs[dst] = a * b
                elif op == "DIV":
                    if b == 0:
                        raise VMRuntimeError("Division by zero")
                    if isinstance(a, int) and isinstance(b, int):
                        frame.regs[dst] = int(a / b)
                    else:
                        frame.regs[dst] = a / b
                elif op == "MOD":
                    if b == 0:
                        raise VMRuntimeError("Modulo by zero")
                    frame.regs[dst] = a % b
                elif op == "CMP_GT":
                    frame.regs[dst] = a > b
                elif op == "CMP_LT":
                    frame.regs[dst] = a < b
                elif op == "CMP_GE":
                    frame.regs[dst] = a >= b
                elif op == "CMP_LE":
                    frame.regs[dst] = a <= b
                elif op == "CMP_EQ":
                    frame.regs[dst] = a == b
                elif op == "CMP_NE":
                    frame.regs[dst] = a != b
                pc += 1

            elif op == "NEG":
                dst, rs = ins.args
                frame.regs[dst] = -frame.regs[rs]
                pc += 1

            elif op == "NOT":
                dst, rs = ins.args
                frame.regs[dst] = not frame.regs[rs]
                pc += 1

            elif op == "I2F":
                dst, rs = ins.args
                frame.regs[dst] = float(frame.regs[rs])
                pc += 1

            elif op == "JMP":
                lbl = ins.args[0]
                pc = self.labels[(frame.func_name, lbl)]

            elif op == "JZ":
                rs, lbl = ins.args
                if not frame.regs[rs]:
                    pc = self.labels[(frame.func_name, lbl)]
                else:
                    pc += 1

            elif op == "JNZ":
                rs, lbl = ins.args
                if frame.regs[rs]:
                    pc = self.labels[(frame.func_name, lbl)]
                else:
                    pc += 1

            elif op == "ARG":
                arg_stack.append(frame.regs[ins.args[0]])
                pc += 1

            elif op == "CALL":
                callee, nargs, ret_dest = ins.args
                entry, param_names = self.func_entry[callee]
                passed = arg_stack[-nargs:] if nargs > 0 else []
                if nargs > 0:
                    del arg_stack[-nargs:]
                callee_frame = Frame(callee, return_pc=pc + 1, return_dest=ret_dest)
                for pname, pval in zip(param_names, passed):
                    callee_frame.slots[pname] = pval
                frames.append(callee_frame)
                pc = entry

            elif op == "RET":
                ret_reg = ins.args[0]
                ret_val = frame.regs[ret_reg] if ret_reg is not None else None
                ret_pc = frame.return_pc
                ret_dest = frame.return_dest
                frames.pop()
                if not frames:
                    break
                if ret_dest is not None:
                    frames[-1].regs[ret_dest] = ret_val
                pc = ret_pc

            elif op == "READ":
                slot, vtype = ins.args
                frame.slots[slot] = self._read_input(vtype)
                pc += 1

            elif op == "READ_IDX":
                slot, r_idx, vtype = ins.args
                idx = frame.regs[r_idx]
                arr = frame.arrays.get(slot)
                if arr is None or not isinstance(idx, int) or idx < 0 or idx >= len(arr):
                    raise VMRuntimeError(f"Array index out of bounds: {slot}[{idx}]")
                arr[idx] = self._read_input(vtype)
                pc += 1

            elif op == "PRINT":
                text = self._format_output(frame.regs[ins.args[0]])
                self.outputs.append(text)
                if self.output_cb:
                    self.output_cb(text)
                pc += 1

            else:
                pc += 1

        return self.outputs
