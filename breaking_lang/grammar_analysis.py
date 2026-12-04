"""Phase 1 & 3 Theory Analysis: FIRST/FOLLOW, LL(1), Operator Precedence, Shift-Reduce, LR(0)/SLR(1)/CLR(1)/LALR(1)."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re


EPS = "ε"
END = "$"


@dataclass
class LL1Result:
    nonterminals: int
    alternatives: int
    first: dict[str, set[str]]
    follow: dict[str, set[str]]
    table: dict[tuple[str, str], list[str]]
    conflicts: list[tuple[str, str, list[str], list[str]]]


def load_bnf(bnf_path: Path) -> dict[str, list[list[str]]]:
    prods: dict[str, list[list[str]]] = defaultdict(list)
    for line in bnf_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        lhs, rhs = line.split(" ::= ", 1)
        for alt in rhs.split(" | "):
            syms = re.findall(r'"[^"\n]*"|<[^>\n]+>|[A-Z_]+|ε', alt)
            prods[lhs].append(syms)
    return dict(prods)


def analyze_ll1(bnf_path: Path) -> LL1Result:
    prods = load_bnf(bnf_path)
    first: dict[str, set[str]] = {nt: set() for nt in prods}

    def seq_first(seq: list[str]) -> set[str]:
        out: set[str] = set()
        for sym in seq:
            f = first[sym] if sym in prods else {sym}
            out |= f - {EPS}
            if EPS not in f:
                return out
        return out | {EPS}

    while True:
        changed = False
        for nt, rules in prods.items():
            before = len(first[nt])
            for r in rules:
                first[nt] |= seq_first(r)
            if len(first[nt]) != before:
                changed = True
        if not changed:
            break

    follow: dict[str, set[str]] = {nt: set() for nt in prods}
    follow["<program>"].add(END)
    while True:
        changed = False
        for nt, rules in prods.items():
            for r in rules:
                for i, sym in enumerate(r):
                    if sym in prods:
                        before = len(follow[sym])
                        rest_first = seq_first(r[i + 1 :])
                        follow[sym] |= rest_first - {EPS}
                        if EPS in rest_first:
                            follow[sym] |= follow[nt]
                        if len(follow[sym]) != before:
                            changed = True
        if not changed:
            break

    table: dict[tuple[str, str], list[str]] = {}
    conflicts: list[tuple[str, str, list[str], list[str]]] = []
    for nt, rules in prods.items():
        for r in rules:
            f = seq_first(r)
            lookahead = (f - {EPS}) | (follow[nt] if EPS in f else set())
            for term in sorted(lookahead):
                if (nt, term) in table:
                    conflicts.append((nt, term, table[(nt, term)], r))
                table[(nt, term)] = r

    return LL1Result(
        nonterminals=len(prods),
        alternatives=sum(len(v) for v in prods.values()),
        first=first,
        follow=follow,
        table=table,
        conflicts=conflicts,
    )


def shift_reduce_operator_precedence_demo(tokens: list[str] | None = None) -> list[dict[str, str]]:
    """
    Demonstrate bottom-up operator-precedence / shift-reduce parsing on a
    BreakingLang expression (default: id + id * id).
    """
    inp = list(tokens or ["id", "+", "id", "*", "id"]) + ["$"]
    prec = {"+": 1, "-": 1, "*": 2, "/": 2, "id": 3}
    stack: list[str] = ["$"]
    trace: list[dict[str, str]] = []
    idx = 0

    def top_term() -> str:
        for s in reversed(stack):
            if s != "E":
                return s
        return "$"

    while True:
        look = inp[idx]
        t = top_term()
        stack_str = " ".join(stack)
        inp_str = " ".join(inp[idx:])

        if t == "$" and look == "$":
            if stack == ["$", "E"]:
                trace.append({"stack": stack_str, "input": inp_str, "action": "ACCEPT"})
                break
            raise ValueError("Invalid expression in shift-reduce trace")

        # Decide shift vs reduce
        if stack[-1] == "id":
            trace.append({"stack": stack_str, "input": inp_str, "action": "REDUCE E -> id"})
            stack.pop()
            stack.append("E")
            continue

        if len(stack) >= 4 and stack[-3:] == ["E", "*", "E"] and (look == "$" or prec.get(look, 0) <= prec["*"]):
            trace.append({"stack": stack_str, "input": inp_str, "action": "REDUCE E -> E * E"})
            stack[-3:] = ["E"]
            continue

        if len(stack) >= 4 and stack[-3:] == ["E", "/", "E"] and (look == "$" or prec.get(look, 0) <= prec["/"]):
            trace.append({"stack": stack_str, "input": inp_str, "action": "REDUCE E -> E / E"})
            stack[-3:] = ["E"]
            continue

        if len(stack) >= 4 and stack[-3:] == ["E", "+", "E"] and (look == "$" or prec.get(look, 0) <= prec["+"]):
            trace.append({"stack": stack_str, "input": inp_str, "action": "REDUCE E -> E + E"})
            stack[-3:] = ["E"]
            continue

        if len(stack) >= 4 and stack[-3:] == ["E", "-", "E"] and (look == "$" or prec.get(look, 0) <= prec["-"]):
            trace.append({"stack": stack_str, "input": inp_str, "action": "REDUCE E -> E - E"})
            stack[-3:] = ["E"]
            continue

        trace.append({"stack": stack_str, "input": inp_str, "action": f"SHIFT '{look}'"})
        stack.append(look)
        idx += 1

    return trace


# Representative BreakingLang declaration/expression subset for LR(0), SLR(1), CLR(1), LALR(1)
LR_SUBSET_PRODS: list[tuple[str, tuple[str, ...]]] = [
    ("S'", ("S",)),
    ("S", ("crystal", "id", "=", "E", ";")),
    ("E", ("E", "+", "T")),
    ("E", ("T",)),
    ("T", ("T", "*", "F")),
    ("T", ("F",)),
    ("F", ("INT",)),
    ("F", ("id",)),
]


def build_lr_analyses() -> dict[str, object]:
    """
    Construct LR(0), SLR(1), CLR(1), and LALR(1) automata and parsing tables
    for the representative BreakingLang subset `crystal id = E ;`.
    """
    prods = LR_SUBSET_PRODS
    nts = {lhs for lhs, _ in prods}
    terms = sorted({sym for _, rhs in prods for sym in rhs if sym not in nts} | {"$"})

    # FIRST for LR(1) lookahead closure
    first: dict[str, set[str]] = {nt: set() for nt in nts}
    for t in terms:
        first[t] = {t}
    while True:
        changed = False
        for lhs, rhs in prods:
            before = len(first[lhs])
            if rhs:
                first[lhs] |= first[rhs[0]]
            if len(first[lhs]) != before:
                changed = True
        if not changed:
            break

    # FOLLOW for SLR(1)
    follow: dict[str, set[str]] = {nt: set() for nt in nts}
    follow["S'"].add("$")
    while True:
        changed = False
        for lhs, rhs in prods:
            for i, sym in enumerate(rhs):
                if sym in nts:
                    before = len(follow[sym])
                    if i + 1 < len(rhs):
                        follow[sym] |= first[rhs[i + 1]]
                    else:
                        follow[sym] |= follow[lhs]
                    if len(follow[sym]) != before:
                        changed = True
        if not changed:
            break

    # --- LR(0) / SLR(1) ---
    def closure0(items: frozenset[tuple[int, int]]) -> frozenset[tuple[int, int]]:
        cur = set(items)
        while True:
            added = set()
            for pidx, dot in cur:
                _, rhs = prods[pidx]
                if dot < len(rhs) and rhs[dot] in nts:
                    target = rhs[dot]
                    for j, (lhs, _) in enumerate(prods):
                        if lhs == target and (j, 0) not in cur:
                            added.add((j, 0))
            if not added:
                break
            cur |= added
        return frozenset(cur)

    def goto0(items: frozenset[tuple[int, int]], sym: str) -> frozenset[tuple[int, int]]:
        moved = {(pidx, dot + 1) for pidx, dot in items if dot < len(prods[pidx][1]) and prods[pidx][1][dot] == sym}
        return closure0(frozenset(moved)) if moved else frozenset()

    c0_states: list[frozenset[tuple[int, int]]] = [closure0(frozenset({(0, 0)}))]
    c0_trans: dict[tuple[int, str], int] = {}
    all_syms = sorted(nts - {"S'"}) + [t for t in terms if t != "$"]
    i = 0
    while i < len(c0_states):
        st = c0_states[i]
        for sym in all_syms:
            nxt = goto0(st, sym)
            if nxt:
                if nxt not in c0_states:
                    c0_states.append(nxt)
                c0_trans[(i, sym)] = c0_states.index(nxt)
        i += 1

    lr0_conflicts = []
    lr0_actions: dict[tuple[int, str], list[str]] = defaultdict(list)
    slr_conflicts = []
    slr_actions: dict[tuple[int, str], list[str]] = defaultdict(list)

    for sid, st in enumerate(c0_states):
        for pidx, dot in sorted(st):
            lhs, rhs = prods[pidx]
            if dot < len(rhs):
                sym = rhs[dot]
                if sym not in nts and (sid, sym) in c0_trans:
                    act = f"s{c0_trans[(sid, sym)]}"
                    if act not in lr0_actions[(sid, sym)]:
                        lr0_actions[(sid, sym)].append(act)
                    if act not in slr_actions[(sid, sym)]:
                        slr_actions[(sid, sym)].append(act)
            else:
                if pidx == 0:
                    lr0_actions[(sid, "$")].append("acc")
                    slr_actions[(sid, "$")].append("acc")
                else:
                    red = f"r{pidx}"
                    for t in terms:
                        lr0_actions[(sid, t)].append(red)
                    for t in follow[lhs]:
                        slr_actions[(sid, t)].append(red)

    for key, acts in lr0_actions.items():
        if len(acts) > 1:
            lr0_conflicts.append((key, acts))
    for key, acts in slr_actions.items():
        if len(acts) > 1:
            slr_conflicts.append((key, acts))

    # --- CLR(1) ---
    def closure1(items: frozenset[tuple[int, int, str]]) -> frozenset[tuple[int, int, str]]:
        cur = set(items)
        while True:
            added = set()
            for pidx, dot, la in cur:
                _, rhs = prods[pidx]
                if dot < len(rhs) and rhs[dot] in nts:
                    target = rhs[dot]
                    lookaheads = first[rhs[dot + 1]] if dot + 1 < len(rhs) else {la}
                    for j, (lhs, _) in enumerate(prods):
                        if lhs == target:
                            for b in lookaheads:
                                if (j, 0, b) not in cur:
                                    added.add((j, 0, b))
            if not added:
                break
            cur |= added
        return frozenset(cur)

    def goto1(items: frozenset[tuple[int, int, str]], sym: str) -> frozenset[tuple[int, int, str]]:
        moved = {
            (pidx, dot + 1, la)
            for pidx, dot, la in items
            if dot < len(prods[pidx][1]) and prods[pidx][1][dot] == sym
        }
        return closure1(frozenset(moved)) if moved else frozenset()

    c1_states: list[frozenset[tuple[int, int, str]]] = [closure1(frozenset({(0, 0, "$")}))]
    c1_trans: dict[tuple[int, str], int] = {}
    i = 0
    while i < len(c1_states):
        st = c1_states[i]
        for sym in all_syms:
            nxt = goto1(st, sym)
            if nxt:
                if nxt not in c1_states:
                    c1_states.append(nxt)
                c1_trans[(i, sym)] = c1_states.index(nxt)
        i += 1

    clr_actions: dict[tuple[int, str], list[str]] = defaultdict(list)
    clr_conflicts = []
    for sid, st in enumerate(c1_states):
        for pidx, dot, la in sorted(st):
            lhs, rhs = prods[pidx]
            if dot < len(rhs):
                sym = rhs[dot]
                if sym not in nts and (sid, sym) in c1_trans:
                    act = f"s{c1_trans[(sid, sym)]}"
                    if act not in clr_actions[(sid, sym)]:
                        clr_actions[(sid, sym)].append(act)
            else:
                act = "acc" if pidx == 0 else f"r{pidx}"
                if act not in clr_actions[(sid, la)]:
                    clr_actions[(sid, la)].append(act)
    for key, acts in clr_actions.items():
        if len(acts) > 1:
            clr_conflicts.append((key, acts))

    # --- LALR(1): merge CLR(1) states sharing LR(0) core ---
    core_groups: dict[frozenset[tuple[int, int]], list[int]] = defaultdict(list)
    for sid, st in enumerate(c1_states):
        core = frozenset((pidx, dot) for pidx, dot, _ in st)
        core_groups[core].append(sid)

    lalr_cores = list(core_groups.keys())
    core_to_lalr_id = {c: idx for idx, c in enumerate(lalr_cores)}
    clr_to_lalr = {
        sid: core_to_lalr_id[frozenset((pidx, dot) for pidx, dot, _ in st)]
        for sid, st in enumerate(c1_states)
    }
    lalr_states: list[frozenset[tuple[int, int, str]]] = []
    for core in lalr_cores:
        merged = set()
        for sid in core_groups[core]:
            merged |= c1_states[sid]
        lalr_states.append(frozenset(merged))

    lalr_trans: dict[tuple[int, str], int] = {}
    for (sid, sym), tgt in c1_trans.items():
        lalr_trans[(clr_to_lalr[sid], sym)] = clr_to_lalr[tgt]

    lalr_actions: dict[tuple[int, str], list[str]] = defaultdict(list)
    lalr_conflicts = []
    for sid, st in enumerate(lalr_states):
        for pidx, dot, la in sorted(st):
            lhs, rhs = prods[pidx]
            if dot < len(rhs):
                sym = rhs[dot]
                if sym not in nts and (sid, sym) in lalr_trans:
                    act = f"s{lalr_trans[(sid, sym)]}"
                    if act not in lalr_actions[(sid, sym)]:
                        lalr_actions[(sid, sym)].append(act)
            else:
                act = "acc" if pidx == 0 else f"r{pidx}"
                if act not in lalr_actions[(sid, la)]:
                    lalr_actions[(sid, la)].append(act)
    for key, acts in lalr_actions.items():
        if len(acts) > 1:
            lalr_conflicts.append((key, acts))

    return {
        "productions": prods,
        "lr0_state_count": len(c0_states),
        "lr0_conflicts": lr0_conflicts,
        "slr_state_count": len(c0_states),
        "slr_conflicts": slr_conflicts,
        "slr_actions": dict(slr_actions),
        "slr_trans": c0_trans,
        "clr_state_count": len(c1_states),
        "clr_conflicts": clr_conflicts,
        "lalr_state_count": len(lalr_states),
        "lalr_conflicts": lalr_conflicts,
        "lalr_actions": dict(lalr_actions),
        "lalr_trans": lalr_trans,
    }


def format_grammar_report(bnf_path: Path) -> str:
    res = analyze_ll1(bnf_path)
    lr = build_lr_analyses()
    trace = shift_reduce_operator_precedence_demo()
    lines = [
        "=== LL(1) Grammar Analysis (docs/grammar.bnf) ===",
        f"Nonterminals: {res.nonterminals}, Alternatives: {res.alternatives}, LL(1) Conflicts: {len(res.conflicts)}",
        "",
        "Sample FIRST sets:",
    ]
    for nt in ["<program>", "<statement>", "<if_statement>", "<switch_statement>", "<expression>"]:
        lines.append(f"  FIRST({nt}) = {sorted(res.first[nt])}")
    lines.append("\nSample FOLLOW sets:")
    for nt in ["<statement_list>", "<else_part>", "<case_list_tail>", "<add_tail>"]:
        lines.append(f"  FOLLOW({nt}) = {sorted(res.follow[nt])}")

    lines.append("\n=== Bottom-Up Shift-Reduce / Operator-Precedence Trace (id + id * id) ===")
    for step in trace:
        lines.append(f"  Stack: {step['stack']:<18} Input: {step['input']:<18} Action: {step['action']}")

    lines.append("\n=== LR(0) / SLR(1) / CLR(1) / LALR(1) Comparison (BreakingLang Subset) ===")
    lines.append(f"  LR(0)  states: {lr['lr0_state_count']:<3} conflicts: {len(lr['lr0_conflicts'])} (shift-reduce on FOLLOW when reducing)")
    lines.append(f"  SLR(1) states: {lr['slr_state_count']:<3} conflicts: {len(lr['slr_conflicts'])}")
    lines.append(f"  CLR(1) states: {lr['clr_state_count']:<3} conflicts: {len(lr['clr_conflicts'])}")
    lines.append(f"  LALR(1)states: {lr['lalr_state_count']:<3} conflicts: {len(lr['lalr_conflicts'])}")
    return "\n".join(lines)
