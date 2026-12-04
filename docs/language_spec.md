# BreakingLang Language Specification (v1.0)

## 1. Overview & Architecture

BreakingLang (`.bb`) is a statically typed imperative language compiled through a classic 7-phase pipeline:

```
Source (.bb)
  └─> [1. Lexer (InputBuffer + DFA)] ─────────> Token Stream
  └─> [2. LL(1) Recursive-Descent Parser] ────> Abstract Syntax Tree (AST)
  └─> [3. SDT & Semantic Analyzer] ───────────> Typed AST + Symbol Table + Block DAG
  └─> [4. TAC Generator] ─────────────────────> Three-Address Code (Quadruples)
  └─> [5. Optimizer] ─────────────────────────> CFG + Optimized TAC
  └─> [6. Target Code Generator] ─────────────> R0–R7 Assembly + Cost Report
  └─> [7. Register Virtual Machine] ──────────> Program Execution & Output
```

## 2. Lexical Specification

### 2.1 Keywords
| Keyword | Meaning | Keyword | Meaning |
|---|---|---|---|
| `heisenberg` | Program entry (`main`) | `suspect` | `if` |
| `cook` | Function definition | `alibi` | `else` |
| `deliver` | `return` | `cartel` | `switch` |
| `crystal` | `int` (64-bit signed) | `batch` | `case` |
| `purity` | `float` (IEEE 754 double) | `backup` | `default` |
| `flask` | `char` (single character) | `distribute` | `for` |
| `formula` | `string` | `cooking` | `while` |
| `legit` | `bool` | `testBatch` | `do` |
| `ricin` | `void` (return type) | `bail` | `break` |
| `pure` | `true` | `nextCook` | `continue` |
| `bunk` | `false` | `interrogate` | Input (`read`) |
| `AND` | Logical AND | `broadcast` | Output (`print`) |
| `OR` | Logical OR | `NOT` | Logical NOT |

### 2.2 Identifiers, Literals, Operators & Comments
- **Identifiers**: `[a-zA-Z_][a-zA-Z0-9_]*` (case-sensitive; reserved keywords excluded).
- **Integer Literals**: `[0-9]+`
- **Float Literals**: `[0-9]+\.[0-9]+`
- **Character Literals**: `'([^'\\\n]|\\[nrt\\'"])'`
- **String Literals**: `"([^"\\\n]|\\[nrt\\'"])*"`
- **Arithmetic**: `+`, `-`, `*`, `/`, `%`, unary `-`
- **Relational**: `>`, `<`, `>=`, `<=`, `==`, `!=`
- **Logical**: `AND`, `OR`, `NOT` (short-circuit `AND` / `OR`)
- **Assignment**: `=`
- **Delimiters**: `{ } ( ) [ ] ; , :`
- **Comments**: `// single-line` and `/* multi-line */`

## 3. Operator Precedence & Associativity (Lowest to Highest)

| Precedence | Operators | Associativity |
|---|---|---|
| 1 (lowest) | `OR` | Left-to-right |
| 2 | `AND` | Left-to-right |
| 3 | `==`, `!=` | Non-associative |
| 4 | `>`, `<`, `>=`, `<=` | Non-associative |
| 5 | `+`, `-` | Left-to-right |
| 6 | `*`, `/`, `%` | Left-to-right |
| 7 (highest) | Unary `NOT`, Unary `-` | Right-to-left |

## 4. Grammar Properties & Chomsky Classification

- **Lexical Grammar**: **Type-3 (Regular Grammar)** — every token class (`IDENTIFIER`, `INT_LIT`, `FLOAT_LIT`, operators, literals) is defined by regular expressions and recognized by a deterministic finite automaton (DFA) without stack memory.
- **Syntax Grammar**: **Type-2 (Context-Free Grammar)** — constructs such as nested `{ ... }` blocks, matched `(...)` / `[...]`, and recursive `<expression>` nesting cannot be recognized by finite automata (Pumping Lemma for regular languages fails on arbitrary nesting depth), so a pushdown automaton / CFG is required.
- **Ambiguity Resolution**:
  - *Dangling Else*: Resolved structurally by requiring `{ ... }` blocks on both `suspect` and `alibi` branches.
  - *Expression Ambiguity*: Resolved via stratified nonterminals (`or_expr` -> `and_expr` -> `equality_expr` -> `rel_expr` -> `add_expr` -> `mul_expr` -> `unary_expr` -> `primary`), with left recursion eliminated and tails left-factored so the entire grammar is **LL(1)**.

## 5. Semantic Rules

- **Static Typing & Widening**: `crystal` implicitly widens to `purity` (`I2F`) in assignments, binary arithmetic/comparisons, and overloaded/matching function parameters.
- **Operator Polymorphism**: `+` supports numeric addition (`crystal`, `purity`) and string concatenation (`formula + formula`). `broadcast(...)` accepts any scalar type.
- **Function Overloading**: Multiple `cook` functions may share a name provided their parameter type tuples differ.
- **Scoping**: Block-level lexical scoping with inner-block shadowing. Undeclared uses and same-scope redeclarations are rejected.
- **Control Flow**: `bail` is valid only inside loops or `cartel`; `nextCook` is valid only inside loops; non-`ricin` functions must return on all control paths.
