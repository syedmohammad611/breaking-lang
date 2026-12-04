# BreakingLang (`breakingc`)

A custom Breaking Bad-themed programming language and full 7-phase compiler written in pure Python (zero external dependencies).

## Overview

**BreakingLang** (`.bb`) is a statically typed, imperative programming language with C-like block structure and Breaking Bad-inspired keywords (`heisenberg`, `cook`, `crystal`, `purity`, `suspect`, `alibi`, `cartel`, `distribute`, `cooking`, `broadcast`, `interrogate`).

The compiler implements every stage from source text to simulated 8-register target assembly and VM execution:

1. **Specification & Grammar** — LL(1) BNF grammar, Chomsky hierarchy classification, FIRST/FOLLOW, predictive table, and LR(0)/SLR(1)/CLR(1)/LALR(1) grammar analysis tools.
2. **Lexical Analysis** — Buffered scanner (`InputBuffer`) with explicit DFA-style token recognition, line/column tracking, and lexical error reporting.
3. **Syntax Analysis** — Recursive descent LL(1) parser with AST construction and panic-mode error recovery.
4. **SDT & Semantic Analysis** — S-attributed & L-attributed evaluation, scoped symbol table, type checking & implicit widening (`crystal` -> `purity`), function overloading, and basic-block DAG construction.
5. **Intermediate Code Generation** — Structured Three-Address Code (TAC) quadruples for all control-flow, array, and function constructs.
6. **Code Optimization** — Basic blocks, CFG, constant folding/propagation, copy propagation, DAG/CSE, dead-code elimination, loop-invariant code motion, global dataflow optimization, and peephole strength reduction.
7. **Target Code Generation & VM** — Custom 8-register (`R0`–`R7`) RISC-like ISA, liveness-based register allocation with spilling, instruction cost calculation, and a register VM with runtime safety checks.

## Quick Start

```bash
python breakingc.py examples/heisenberg_lab.bb --run
```

Inspect individual compiler stages:

```bash
python breakingc.py examples/heisenberg_lab.bb --tokens
python breakingc.py examples/heisenberg_lab.bb --ast
python breakingc.py examples/heisenberg_lab.bb --symbols
python breakingc.py examples/heisenberg_lab.bb --tac
python breakingc.py examples/heisenberg_lab.bb --opt
python breakingc.py examples/heisenberg_lab.bb --asm
python breakingc.py examples/heisenberg_lab.bb --all
```

Run the test suite and grammar analysis:

```bash
python -m unittest discover -s tests -v
python breakingc.py --grammar-report
```
