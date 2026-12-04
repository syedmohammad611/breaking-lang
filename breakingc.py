"""BreakingLang Compiler CLI (`breakingc.py`)."""

import argparse
from pathlib import Path
import sys

from breaking_lang.ast_nodes import format_ast
from breaking_lang.codegen import CodeGenerator, format_assembly
from breaking_lang.grammar_analysis import format_grammar_report
from breaking_lang.lexer import Lexer
from breaking_lang.optimizer import Optimizer, build_basic_blocks_and_cfg
from breaking_lang.parser import Parser
from breaking_lang.semantic import SemanticAnalyzer, build_ast_dag
from breaking_lang.tac import TACGenerator, format_tac
from breaking_lang.vm import VMRuntimeError, VirtualMachine


ROOT = Path(__file__).resolve().parent


def compile_and_run(
    source_path: Path | None,
    *,
    show_tokens: bool = False,
    show_ast: bool = False,
    show_symbols: bool = False,
    show_tac: bool = False,
    show_opt: bool = False,
    show_asm: bool = False,
    run_vm: bool = False,
    grammar_report: bool = False,
    input_file: Path | None = None,
) -> int:
    if grammar_report:
        print(format_grammar_report(ROOT / "docs" / "grammar.bnf"))
        if source_path is None:
            return 0

    if source_path is None:
        print("Error: provide a .bb source file or --grammar-report", file=sys.stderr)
        return 2

    source = source_path.read_text(encoding="utf-8")

    # Phase 2: Lexical Analysis
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    if show_tokens:
        print("=== PHASE 2: TOKENS ===")
        for t in tokens:
            print(f"L{t.line}:{t.column:<3} {t.kind:<16} {t.lexeme}")
    if lexer.errors:
        for err in lexer.errors:
            print(f"[Lexical Error] L{err.line}:{err.column}: {err.message}", file=sys.stderr)
        return 1

    # Phase 3: Syntax Analysis
    parser = Parser(tokens)
    ast = parser.parse_program()
    if parser.errors:
        for err in parser.errors:
            print(f"[Syntax Error] L{err.line}:{err.column}: {err.message}", file=sys.stderr)
        return 1

    # Phase 4: SDT & Semantic Analysis
    sema = SemanticAnalyzer()
    sema.analyze(ast)
    if show_ast:
        print("=== PHASE 3/4: ANNOTATED AST ===")
        print(format_ast(ast))
    if show_symbols:
        print("=== PHASE 4: SYMBOL TABLE & SDT / DAG ===")
        for sym in sema.symtab.all_symbols:
            extra = f" size={sym.array_size}" if sym.array_size is not None else ""
            if sym.kind == "func":
                extra = f" params={sym.param_types} mangled={sym.mangled_name}"
            print(f"  [{sym.kind:<5}] {sym.name:<15} type={sym.sym_type:<8} scope={sym.scope_depth} line={sym.line}{extra}")
        print("SDT Trace (sample):")
        for line in sema.sdt_trace[:10]:
            print(f"  {line}")
        dag_nodes = build_ast_dag(ast.main_block.statements)
        print(f"Main Block Expression DAG ({len(dag_nodes)} nodes):")
        for dn in dag_nodes[:12]:
            print(f"  #{dn.node_id}: {dn.op} ({dn.label}) children={dn.children}")
    if sema.errors:
        for err in sema.errors:
            print(f"[Semantic Error] L{err.line}:{err.column}: {err.message}", file=sys.stderr)
        return 1

    # Phase 5: Intermediate Code Generation (TAC)
    tac_gen = TACGenerator()
    tac = tac_gen.generate(ast)
    if show_tac:
        print("=== PHASE 5: THREE-ADDRESS CODE (ORIGINAL) ===")
        print(format_tac(tac))

    # Phase 6: Code Optimization
    opt = Optimizer()
    opt_tac, opt_report = opt.optimize(tac)
    cg = CodeGenerator()
    if show_opt:
        unopt_asm = cg.generate(tac)
        opt_asm_preview = cg.generate(opt_tac)
        print("=== PHASE 6: OPTIMIZED TAC & CFG REPORT ===")
        print(format_tac(opt_tac))
        print(
            f"\nStats: original={opt_report.original_count} TAC instrs (target cost {unopt_asm.total_cost}), "
            f"optimized={opt_report.optimized_count} TAC instrs (target cost {opt_asm_preview.total_cost}), "
            f"basic_blocks={opt_report.basic_block_count}"
        )
        print(f"CFG Edges: {opt_report.cfg_edges}")
        for note in opt_report.pass_notes:
            print(f"  * {note}")

    # Phase 7: Target Code Generation
    asm_result = cg.generate(opt_tac)
    if show_asm:
        print("=== PHASE 7: TARGET ASSEMBLY (R0-R7) ===")
        print(format_assembly(asm_result))

    # Phase 7: Execution on Simulated Register VM
    if run_vm:
        stdin_lines = (
            input_file.read_text(encoding="utf-8").splitlines()
            if input_file is not None
            else None
        )
        vm = VirtualMachine(asm_result.instructions, stdin_lines=stdin_lines)
        try:
            outputs = vm.run()
        except VMRuntimeError as exc:
            print(f"[Runtime Error] {exc}", file=sys.stderr)
            return 1
        print("=== PROGRAM OUTPUT ===")
        for line in outputs:
            print(line)

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="BreakingLang 7-Phase Compiler CLI")
    ap.add_argument("source", nargs="?", type=Path, help="Path to .bb source file")
    ap.add_argument("--tokens", action="store_true", help="Print lexical tokens")
    ap.add_argument("--ast", action="store_true", help="Print annotated AST")
    ap.add_argument("--symbols", action="store_true", help="Print symbol table, SDT, and DAG")
    ap.add_argument("--tac", action="store_true", help="Print original Three-Address Code")
    ap.add_argument("--opt", action="store_true", help="Print optimized TAC and CFG report")
    ap.add_argument("--asm", action="store_true", help="Print 8-register target assembly and cost")
    ap.add_argument("--run", action="store_true", help="Execute compiled target code on VM")
    ap.add_argument("--all", action="store_true", help="Show all compiler phases and run")
    ap.add_argument("--grammar-report", action="store_true", help="Print LL(1), Shift-Reduce & LR tables report")
    ap.add_argument("--input", type=Path, default=None, help="Optional stdin file for VM execution")
    args = ap.parse_args()

    show_all = args.all
    return compile_and_run(
        args.source,
        show_tokens=args.tokens or show_all,
        show_ast=args.ast or show_all,
        show_symbols=args.symbols or show_all,
        show_tac=args.tac or show_all,
        show_opt=args.opt or show_all,
        show_asm=args.asm or show_all,
        run_vm=args.run or show_all or (not any([args.tokens, args.ast, args.symbols, args.tac, args.opt, args.asm, args.grammar_report])),
        grammar_report=args.grammar_report,
        input_file=args.input,
    )


if __name__ == "__main__":
    raise SystemExit(main())
