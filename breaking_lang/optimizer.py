"""Phase 6: Code Optimization (Basic Blocks, CFG, DAG/CSE, Folding, Propagation, DCE, LICM, Peephole)."""

from dataclasses import dataclass, field
from typing import Any
from .tac import TACConst, TACInstruction


PURE_BINARY_OPS = {"+", "-", "*", "/", "%", ">", "<", ">=", "<=", "==", "!="}
PURE_UNARY_OPS = {"NEG", "NOT", "I2F"}
BRANCH_OPS = {"GOTO", "IF_FALSE", "IF_TRUE", "RET"}


@dataclass
class BasicBlock:
    block_id: str
    instructions: list[TACInstruction] = field(default_factory=list)
    successors: list[str] = field(default_factory=list)
    predecessors: list[str] = field(default_factory=list)


@dataclass
class OptimizationReport:
    original_count: int
    optimized_count: int
    basic_block_count: int
    cfg_edges: list[tuple[str, str]]
    pass_notes: list[str]


def _split_functions(instrs: list[TACInstruction]) -> list[list[TACInstruction]]:
    funcs: list[list[TACInstruction]] = []
    cur: list[TACInstruction] = []
    for ins in instrs:
        cur.append(ins)
        if ins.op == "FUNC_END":
            funcs.append(cur)
            cur = []
    if cur:
        funcs.append(cur)
    return funcs


def build_basic_blocks_and_cfg(func_instrs: list[TACInstruction]) -> tuple[list[BasicBlock], list[tuple[str, str]]]:
    """Identify leaders, build BasicBlocks, and connect CFG edges."""
    if not func_instrs:
        return [], []
    body = func_instrs[1:-1] if func_instrs[0].op == "FUNC_BEGIN" and func_instrs[-1].op == "FUNC_END" else func_instrs
    if not body:
        return [], []

    leaders: set[int] = {0}
    for i, ins in enumerate(body):
        if ins.op == "LABEL":
            leaders.add(i)
        if ins.op in BRANCH_OPS and i + 1 < len(body):
            leaders.add(i + 1)

    sorted_leaders = sorted(leaders)
    blocks: list[BasicBlock] = []
    label_to_block: dict[str, str] = {}

    for b_idx, start in enumerate(sorted_leaders):
        end = sorted_leaders[b_idx + 1] if b_idx + 1 < len(sorted_leaders) else len(body)
        bid = f"B{b_idx}"
        blk_instrs = [TACInstruction(x.op, x.arg1, x.arg2, x.result) for x in body[start:end]]
        if blk_instrs and blk_instrs[0].op == "LABEL":
            label_to_block[blk_instrs[0].arg1] = bid
        blocks.append(BasicBlock(bid, blk_instrs))

    block_map = {b.block_id: b for b in blocks}
    edges: list[tuple[str, str]] = []

    def add_edge(u: str, v: str) -> None:
        if v not in block_map[u].successors:
            block_map[u].successors.append(v)
            block_map[v].predecessors.append(u)
            edges.append((u, v))

    for i, blk in enumerate(blocks):
        if not blk.instructions:
            if i + 1 < len(blocks):
                add_edge(blk.block_id, blocks[i + 1].block_id)
            continue
        last = blk.instructions[-1]
        if last.op == "GOTO":
            tgt = label_to_block.get(last.arg1)
            if tgt:
                add_edge(blk.block_id, tgt)
        elif last.op in ("IF_FALSE", "IF_TRUE"):
            tgt = label_to_block.get(last.arg2)
            if tgt:
                add_edge(blk.block_id, tgt)
            if i + 1 < len(blocks):
                add_edge(blk.block_id, blocks[i + 1].block_id)
        elif last.op == "RET":
            pass
        else:
            if i + 1 < len(blocks):
                add_edge(blk.block_id, blocks[i + 1].block_id)

    return blocks, edges


def _eval_binary_const(op: str, a: TACConst, b: TACConst) -> TACConst | None:
    try:
        if op in ("/", "%") and b.value == 0:
            return None  # Preserve division-by-zero runtime trap
        if op == "+":
            val = a.value + b.value
            rt = "formula" if a.lit_type == "formula" else ("purity" if "purity" in (a.lit_type, b.lit_type) else "crystal")
            return TACConst(rt, val)
        if op == "-":
            rt = "purity" if "purity" in (a.lit_type, b.lit_type) else "crystal"
            return TACConst(rt, a.value - b.value)
        if op == "*":
            rt = "purity" if "purity" in (a.lit_type, b.lit_type) else "crystal"
            return TACConst(rt, a.value * b.value)
        if op == "/":
            if a.lit_type == "crystal" and b.lit_type == "crystal":
                # Integer truncation towards zero
                return TACConst("crystal", int(a.value / b.value))
            return TACConst("purity", a.value / b.value)
        if op == "%":
            return TACConst("crystal", a.value % b.value)
        if op == ">":
            return TACConst("legit", a.value > b.value)
        if op == "<":
            return TACConst("legit", a.value < b.value)
        if op == ">=":
            return TACConst("legit", a.value >= b.value)
        if op == "<=":
            return TACConst("legit", a.value <= b.value)
        if op == "==":
            return TACConst("legit", a.value == b.value)
        if op == "!=":
            return TACConst("legit", a.value != b.value)
    except Exception:
        return None
    return None


def _eval_unary_const(op: str, a: TACConst) -> TACConst | None:
    if op == "NEG":
        return TACConst(a.lit_type, -a.value)
    if op == "NOT":
        return TACConst("legit", not a.value)
    if op == "I2F":
        return TACConst("purity", float(a.value))
    return None


def _used_vars(ins: TACInstruction) -> set[str]:
    used: set[str] = set()
    for operand in (ins.arg1, ins.arg2):
        if isinstance(operand, str) and ins.op not in ("LABEL", "GOTO", "FUNC_BEGIN", "FUNC_END", "CALL", "DECL", "ALLOC_ARR"):
            used.add(operand)
    if ins.op in ("IF_FALSE", "IF_TRUE") and isinstance(ins.arg1, str):
        used.add(ins.arg1)
    if ins.op == "STORE_IDX":
        if isinstance(ins.arg1, str):
            used.add(ins.arg1)
        if isinstance(ins.arg2, str):
            used.add(ins.arg2)
        if isinstance(ins.result, str):
            used.add(ins.result)
    if ins.op == "READ_IDX" and isinstance(ins.arg2, str):
        used.add(ins.arg2)
    return used


def _defined_var(ins: TACInstruction) -> str | None:
    if ins.op in ("ASSIGN", "NEG", "NOT", "I2F", "LOAD_IDX") or ins.op in PURE_BINARY_OPS:
        return ins.result
    if ins.op == "CALL" and ins.result:
        return ins.result
    if ins.op == "READ" and isinstance(ins.arg1, str):
        return ins.arg1
    return None


def _replace_uses(ins: TACInstruction, mapping: dict[str, Any]) -> bool:
    changed = False
    if ins.op in ("ASSIGN", "NEG", "NOT", "I2F", "LOAD_IDX", "PARAM", "PRINT", "RET") or ins.op in PURE_BINARY_OPS:
        if isinstance(ins.arg1, str) and ins.arg1 in mapping:
            ins.arg1 = mapping[ins.arg1]
            changed = True
        if isinstance(ins.arg2, str) and ins.arg2 in mapping:
            ins.arg2 = mapping[ins.arg2]
            changed = True
    elif ins.op in ("IF_FALSE", "IF_TRUE"):
        if isinstance(ins.arg1, str) and ins.arg1 in mapping:
            ins.arg1 = mapping[ins.arg1]
            changed = True
    elif ins.op in ("STORE_IDX", "READ_IDX"):
        if isinstance(ins.arg1, str) and ins.arg1 in mapping and ins.op == "STORE_IDX":
            ins.arg1 = mapping[ins.arg1]
            changed = True
        if isinstance(ins.arg2, str) and ins.arg2 in mapping:
            ins.arg2 = mapping[ins.arg2]
            changed = True
    return changed


class Optimizer:
    """Applies local, loop, global, and machine-dependent peephole optimizations on TAC."""

    def optimize(self, instrs: list[TACInstruction]) -> tuple[list[TACInstruction], OptimizationReport]:
        funcs = _split_functions(instrs)
        optimized_all: list[TACInstruction] = []
        total_blocks = 0
        all_edges: list[tuple[str, str]] = []
        notes: list[str] = []

        for fn in funcs:
            opt_fn, fn_blocks, fn_edges, fn_notes = self._optimize_function(fn)
            optimized_all.extend(opt_fn)
            total_blocks += fn_blocks
            fname = fn[0].arg1 if fn and fn[0].op == "FUNC_BEGIN" else "main"
            all_edges.extend((f"{fname}:{u}", f"{fname}:{v}") for u, v in fn_edges)
            notes.extend(fn_notes)

        report = OptimizationReport(
            original_count=len(instrs),
            optimized_count=len(optimized_all),
            basic_block_count=total_blocks,
            cfg_edges=all_edges,
            pass_notes=notes,
        )
        return optimized_all, report

    def _optimize_function(self, func_instrs: list[TACInstruction]) -> tuple[list[TACInstruction], int, list[tuple[str, str]], list[str]]:
        if len(func_instrs) <= 2:
            return func_instrs, 0, [], []

        header = func_instrs[0]
        footer = func_instrs[-1]
        blocks, edges = build_basic_blocks_and_cfg(func_instrs)
        notes: list[str] = []
        fname = header.arg1

        # Iterative local + global optimization passes
        for _ in range(3):
            # 1. Local: Constant Folding, Constant/Copy Propagation, DAG CSE, Peephole
            for blk in blocks:
                if self._local_optimize_block(blk):
                    notes.append(f"[{fname}:{blk.block_id}] Local folding/propagation/CSE/peephole applied")

            # 2. Global Constant Propagation across CFG (when all predecessors agree)
            if self._global_const_prop(blocks):
                notes.append(f"[{fname}] Global constant propagation across CFG blocks")

            # 3. Loop-Invariant Code Motion (hoist pure invariants out of natural while/for loops)
            if self._loop_invariant_hoist(blocks):
                notes.append(f"[{fname}] Loop-invariant code motion hoisted pure expression")

            # 4. Global Liveness-driven Dead-Code Elimination
            if self._global_dce(blocks):
                notes.append(f"[{fname}] Global dead-code elimination removed unused instructions")

        # Remove unreachable blocks (DFS from B0)
        reachable = self._reachable_blocks(blocks)
        if len(reachable) < len(blocks):
            blocks = [b for b in blocks if b.block_id in reachable]
            notes.append(f"[{fname}] Unreachable basic blocks pruned")

        # Reassemble function TAC
        out = [header]
        for b in blocks:
            out.extend(b.instructions)
        out.append(footer)

        # Rebuild final CFG stats
        final_blocks, final_edges = build_basic_blocks_and_cfg(out)
        # Deduplicate notes while preserving order
        seen = set()
        uniq_notes = []
        for n in notes:
            if n not in seen:
                seen.add(n)
                uniq_notes.append(n)
        return out, len(final_blocks), final_edges, uniq_notes

    def _local_optimize_block(self, blk: BasicBlock) -> bool:
        changed = False
        const_env: dict[str, TACConst] = {}
        copy_env: dict[str, str] = {}
        # DAG expression table: (op, arg1_key, arg2_key) -> result temp/var
        dag_exprs: dict[tuple[Any, ...], str] = {}

        def invalidate_var(v: str) -> None:
            const_env.pop(v, None)
            copy_env.pop(v, None)
            for k in [k for k, rhs in copy_env.items() if rhs == v]:
                copy_env.pop(k, None)
            for key in [k for k, res in dag_exprs.items() if res == v or v in k]:
                dag_exprs.pop(key, None)

        new_instrs: list[TACInstruction] = []
        for ins in blk.instructions:
            # Propagate known constants and copies into uses
            prop_map: dict[str, Any] = {}
            prop_map.update(copy_env)
            prop_map.update(const_env)
            if _replace_uses(ins, prop_map):
                changed = True

            # Constant folding + Machine-dependent peephole algebraic identities
            if ins.op in PURE_BINARY_OPS:
                if isinstance(ins.arg1, TACConst) and isinstance(ins.arg2, TACConst):
                    folded = _eval_binary_const(ins.op, ins.arg1, ins.arg2)
                    if folded is not None:
                        ins = TACInstruction("ASSIGN", folded, None, ins.result)
                        changed = True
                elif ins.op == "+" and isinstance(ins.arg2, TACConst) and ins.arg2.value == 0:
                    ins = TACInstruction("ASSIGN", ins.arg1, None, ins.result)
                    changed = True
                elif ins.op == "+" and isinstance(ins.arg1, TACConst) and ins.arg1.value == 0:
                    ins = TACInstruction("ASSIGN", ins.arg2, None, ins.result)
                    changed = True
                elif ins.op == "*" and isinstance(ins.arg2, TACConst) and ins.arg2.value == 1:
                    ins = TACInstruction("ASSIGN", ins.arg1, None, ins.result)
                    changed = True
                elif ins.op == "*" and isinstance(ins.arg2, TACConst) and ins.arg2.value == 2 and isinstance(ins.arg1, str):
                    # Strength reduction: x * 2 -> x + x
                    ins = TACInstruction("+", ins.arg1, ins.arg1, ins.result)
                    changed = True

            elif ins.op in PURE_UNARY_OPS and isinstance(ins.arg1, TACConst):
                folded = _eval_unary_const(ins.op, ins.arg1)
                if folded is not None:
                    ins = TACInstruction("ASSIGN", folded, None, ins.result)
                    changed = True

            # Constant branch folding (e.g. IF_FALSE pure GOTO L -> removed)
            if ins.op == "IF_FALSE" and isinstance(ins.arg1, TACConst):
                changed = True
                if ins.arg1.value is False:
                    ins = TACInstruction("GOTO", ins.arg2)
                else:
                    continue
            elif ins.op == "IF_TRUE" and isinstance(ins.arg1, TACConst):
                changed = True
                if ins.arg1.value is True:
                    ins = TACInstruction("GOTO", ins.arg2)
                else:
                    continue

            # DAG-based Common Subexpression Elimination (CSE)
            if ins.op in PURE_BINARY_OPS:
                k1 = ("C", ins.arg1.lit_type, ins.arg1.value) if isinstance(ins.arg1, TACConst) else ins.arg1
                k2 = ("C", ins.arg2.lit_type, ins.arg2.value) if isinstance(ins.arg2, TACConst) else ins.arg2
                if ins.op in ("+", "*", "==", "!="):
                    key = (ins.op, tuple(sorted([str(k1), str(k2)])))
                else:
                    key = (ins.op, k1, k2)
                if key in dag_exprs and dag_exprs[key] != ins.result:
                    ins = TACInstruction("ASSIGN", dag_exprs[key], None, ins.result)
                    changed = True
                else:
                    dag_exprs[key] = ins.result

            # Update environments for defined variable
            dvar = _defined_var(ins)
            if dvar:
                invalidate_var(dvar)
                if ins.op == "ASSIGN":
                    if isinstance(ins.arg1, TACConst):
                        const_env[dvar] = ins.arg1
                    elif isinstance(ins.arg1, str) and ins.arg1 != dvar:
                        copy_env[dvar] = ins.arg1
            if ins.op == "CALL":
                # Calls invalidate array/shared state conservatively
                dag_exprs.clear()

            # Drop redundant self-assignment x = x
            if ins.op == "ASSIGN" and ins.arg1 == ins.result:
                changed = True
                continue

            new_instrs.append(ins)

        blk.instructions = new_instrs
        return changed

    def _global_const_prop(self, blocks: list[BasicBlock]) -> bool:
        """Forward reaching-constant dataflow analysis across CFG blocks."""
        out_consts: dict[str, dict[str, TACConst]] = {b.block_id: {} for b in blocks}
        in_consts: dict[str, dict[str, TACConst]] = {b.block_id: {} for b in blocks}

        for _ in range(len(blocks) + 2):
            changed_df = False
            for b in blocks:
                if not b.predecessors:
                    new_in: dict[str, TACConst] = {}
                else:
                    # Intersection of predecessor OUT sets where values agree
                    pred_maps = [out_consts[p] for p in b.predecessors]
                    common_keys = set(pred_maps[0].keys())
                    for pm in pred_maps[1:]:
                        common_keys &= set(pm.keys())
                    new_in = {}
                    for k in common_keys:
                        vals = { (pm[k].lit_type, pm[k].value) for pm in pred_maps }
                        if len(vals) == 1:
                            new_in[k] = pred_maps[0][k]
                in_consts[b.block_id] = new_in

                cur = dict(new_in)
                for ins in b.instructions:
                    d = _defined_var(ins)
                    if d:
                        cur.pop(d, None)
                        if ins.op == "ASSIGN" and isinstance(ins.arg1, TACConst):
                            cur[d] = ins.arg1
                if cur != out_consts[b.block_id]:
                    out_consts[b.block_id] = cur
                    changed_df = True
            if not changed_df:
                break

        changed = False
        for b in blocks:
            env = dict(in_consts[b.block_id])
            for ins in b.instructions:
                if env and _replace_uses(ins, env):
                    changed = True
                d = _defined_var(ins)
                if d:
                    env.pop(d, None)
                    if ins.op == "ASSIGN" and isinstance(ins.arg1, TACConst):
                        env[d] = ins.arg1
        return changed

    def _loop_invariant_hoist(self, blocks: list[BasicBlock]) -> bool:
        """
        Detect back-edges (u -> h where h precedes u) with a single preheader block
        and hoist pure loop-invariant binary/unary computations defined once in the loop.
        """
        idx_of = {b.block_id: i for i, b in enumerate(blocks)}
        changed = False
        for u in blocks:
            for h_id in u.successors:
                if h_id not in idx_of or idx_of[h_id] > idx_of[u.block_id]:
                    continue
                h_idx = idx_of[h_id]
                u_idx = idx_of[u.block_id]
                pre_preds = [p for p in blocks[h_idx].predecessors if idx_of[p] < h_idx]
                if len(pre_preds) != 1:
                    continue
                pre = blocks[idx_of[pre_preds[0]]]
                loop_blocks = blocks[h_idx : u_idx + 1]

                # Variables defined inside the loop
                loop_defs: dict[str, int] = {}
                for lb in loop_blocks:
                    for ins in lb.instructions:
                        d = _defined_var(ins)
                        if d:
                            loop_defs[d] = loop_defs.get(d, 0) + 1

                # Only hoist pure non-trapping ops from blocks that always execute (header)
                # whose operands are constants or defined outside the loop
                for lb in [blocks[h_idx]]:
                    new_lb = []
                    for ins in lb.instructions:
                        if (
                            ins.op in (PURE_BINARY_OPS - {"/", "%"})
                            and ins.result
                            and loop_defs.get(ins.result, 0) == 1
                            and all(
                                isinstance(op, TACConst) or (isinstance(op, str) and op not in loop_defs)
                                for op in (ins.arg1, ins.arg2)
                            )
                        ):
                            # Insert before trailing jump in preheader
                            insert_at = len(pre.instructions)
                            if pre.instructions and pre.instructions[-1].op in BRANCH_OPS:
                                insert_at -= 1
                            pre.instructions.insert(insert_at, ins)
                            changed = True
                        else:
                            new_lb.append(ins)
                    lb.instructions = new_lb
        return changed

    def _global_dce(self, blocks: list[BasicBlock]) -> bool:
        """Backward liveness analysis over CFG to eliminate dead pure assignments."""
        block_map = {b.block_id: b for b in blocks}
        live_in: dict[str, set[str]] = {b.block_id: set() for b in blocks}
        live_out: dict[str, set[str]] = {b.block_id: set() for b in blocks}

        for _ in range(len(blocks) + 2):
            changed_df = False
            for b in reversed(blocks):
                new_out: set[str] = set()
                for s in b.successors:
                    new_out |= live_in[s]
                live_out[b.block_id] = new_out

                live = set(new_out)
                for ins in reversed(b.instructions):
                    d = _defined_var(ins)
                    if d and d in live:
                        live.discard(d)
                    live |= _used_vars(ins)
                if live != live_in[b.block_id]:
                    live_in[b.block_id] = live
                    changed_df = True
            if not changed_df:
                break

        changed = False
        for b in blocks:
            live = set(live_out[b.block_id])
            kept: list[TACInstruction] = []
            for ins in reversed(b.instructions):
                d = _defined_var(ins)
                is_pure_def = ins.op in ("ASSIGN", "NEG", "NOT", "I2F") or (
                    ins.op in PURE_BINARY_OPS - {"/", "%"}
                )
                if is_pure_def and d and d not in live:
                    changed = True
                    continue
                if d:
                    live.discard(d)
                live |= _used_vars(ins)
                kept.append(ins)
            b.instructions = list(reversed(kept))
        return changed

    def _reachable_blocks(self, blocks: list[BasicBlock]) -> set[str]:
        if not blocks:
            return set()
        bmap = {b.block_id: b for b in blocks}
        visited = set()
        stack = [blocks[0].block_id]
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in bmap:
                continue
            visited.add(cur)
            stack.extend(bmap[cur].successors)
        return visited
