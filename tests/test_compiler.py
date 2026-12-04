"""Comprehensive unit and end-to-end test suite for BreakingLang compiler."""

from pathlib import Path
import unittest

from breaking_lang.codegen import CodeGenerator
from breaking_lang.grammar_analysis import analyze_ll1, build_lr_analyses, shift_reduce_operator_precedence_demo
from breaking_lang.lexer import Lexer
from breaking_lang.optimizer import Optimizer
from breaking_lang.parser import Parser
from breaking_lang.semantic import SemanticAnalyzer, build_ast_dag
from breaking_lang.tac import TACGenerator
from breaking_lang.vm import VMRuntimeError, VirtualMachine


ROOT = Path(__file__).resolve().parents[1]


def run_source(source: str, stdin_lines: list[str] | None = None, optimize: bool = True) -> list[str]:
    lexer = Lexer(source)
    tokens = lexer.tokenize()
    assert not lexer.errors, lexer.errors

    parser = Parser(tokens)
    ast = parser.parse_program()
    assert not parser.errors, parser.errors

    sema = SemanticAnalyzer()
    sema.analyze(ast)
    assert not sema.errors, sema.errors

    tac = TACGenerator().generate(ast)
    if optimize:
        tac, _ = Optimizer().optimize(tac)
    asm = CodeGenerator().generate(tac)
    vm = VirtualMachine(asm.instructions, stdin_lines=stdin_lines)
    return vm.run()


class GrammarTests(unittest.TestCase):
    def test_ll1_zero_conflicts(self) -> None:
        res = analyze_ll1(ROOT / "docs" / "grammar.bnf")
        self.assertEqual(res.conflicts, [])
        self.assertGreater(res.nonterminals, 50)

    def test_lr_and_shift_reduce(self) -> None:
        lr = build_lr_analyses()
        self.assertGreater(len(lr["lr0_conflicts"]), 0)
        self.assertEqual(len(lr["slr_conflicts"]), 0)
        self.assertEqual(len(lr["clr_conflicts"]), 0)
        self.assertEqual(len(lr["lalr_conflicts"]), 0)
        trace = shift_reduce_operator_precedence_demo()
        self.assertEqual(trace[-1]["action"], "ACCEPT")


class LexerTests(unittest.TestCase):
    def test_large_buffered_input(self) -> None:
        body = "\n".join("broadcast(42);" for _ in range(500))
        src = f"heisenberg {{\n{body}\n}}"
        lex = Lexer(src, buffer_size=128)
        tokens = lex.tokenize()
        self.assertEqual(lex.errors, [])
        self.assertEqual(tokens[-1].kind, "EOF")
        self.assertGreater(len(tokens), 2500)

    def test_lexical_errors(self) -> None:
        bad = 'heisenberg { crystal x = 12abc; formula s = "unterminated\n crystal y = @; /* open'
        lex = Lexer(bad)
        lex.tokenize()
        self.assertGreaterEqual(len(lex.errors), 4)


class ParserTests(unittest.TestCase):
    def test_precedence_and_associativity(self) -> None:
        src = """
        heisenberg {
            crystal a = 20 - 5 - 3;
            crystal b = 10 + 5 * 2;
            broadcast(a);
            broadcast(b);
        }
        """
        self.assertEqual(run_source(src), ["12", "20"])

    def test_syntax_errors_detected(self) -> None:
        bad = "heisenberg { crystal x = 5 broadcast(x); }"
        lex = Lexer(bad)
        tokens = lex.tokenize()
        parser = Parser(tokens)
        parser.parse_program()
        self.assertTrue(len(parser.errors) > 0)


class SemanticTests(unittest.TestCase):
    def test_undeclared_and_redeclared(self) -> None:
        src = "heisenberg { crystal x = 1; crystal x = 2; y = 3; }"
        tokens = Lexer(src).tokenize()
        ast = Parser(tokens).parse_program()
        sema = SemanticAnalyzer()
        sema.analyze(ast)
        msgs = [e.message for e in sema.errors]
        self.assertTrue(any("Redeclaration" in m for m in msgs))
        self.assertTrue(any("Undeclared" in m for m in msgs))

    def test_shadowing_and_widening_and_dag(self) -> None:
        src = """
        heisenberg {
            crystal x = 5;
            purity y = x + 2.5;
            crystal z = (x + 1) + (x + 1);
            suspect (pure) {
                crystal x = 99;
                broadcast(x);
            }
            broadcast(x);
            broadcast(y);
            broadcast(z);
        }
        """
        tokens = Lexer(src).tokenize()
        ast = Parser(tokens).parse_program()
        sema = SemanticAnalyzer()
        sema.analyze(ast)
        self.assertEqual(sema.errors, [])
        dag = build_ast_dag(ast.main_block.statements)
        self.assertTrue(len(dag) > 0)
        self.assertEqual(run_source(src), ["99", "5", "7.5", "12"])

    def test_return_path_and_loop_checks(self) -> None:
        src = """
        cook crystal f(crystal a) {
            suspect (a > 0) { deliver a; }
        }
        heisenberg {
            bail;
        }
        """
        tokens = Lexer(src).tokenize()
        ast = Parser(tokens).parse_program()
        sema = SemanticAnalyzer()
        sema.analyze(ast)
        self.assertEqual(len(sema.errors), 2)


class EndToEndAndOptimizerTests(unittest.TestCase):
    def test_sample_heisenberg_lab_equivalence(self) -> None:
        src = (ROOT / "examples" / "heisenberg_lab.bb").read_text(encoding="utf-8")
        inp = (ROOT / "examples" / "heisenberg_lab.input.txt").read_text(encoding="utf-8").splitlines()
        out_unopt = run_source(src, stdin_lines=inp, optimize=False)
        out_opt = run_source(src, stdin_lines=inp, optimize=True)
        self.assertEqual(out_unopt, out_opt)
        self.assertEqual(
            out_opt,
            [
                "Lab active for: Walter",
                "99.1% Blue Sky!",
                "Grade A product",
                "1000",
                "2",
                "99.1",
                "pure",
                "pure",
                "7",
                "24",
            ],
        )

    def test_optimizer_reduces_instructions_and_hoists_invariant(self) -> None:
        src = """
        heisenberg {
            crystal a = 5 * 2;
            crystal b = a + 10;
            crystal dead = 123 + 456;
            crystal x = 3;
            crystal y = 4;
            crystal i = 0;
            cooking (i < 3) {
                crystal inv = x + y;
                b = b + inv;
                i = i + 1;
            }
            broadcast(b);
        }
        """
        tokens = Lexer(src).tokenize()
        ast = Parser(tokens).parse_program()
        sema = SemanticAnalyzer()
        sema.analyze(ast)
        tac = TACGenerator().generate(ast)
        opt_tac, rep = Optimizer().optimize(tac)
        self.assertLess(rep.optimized_count, rep.original_count)
        self.assertEqual(run_source(src, optimize=False), run_source(src, optimize=True))
        self.assertEqual(run_source(src, optimize=True), ["41"])

    def test_runtime_safety_checks(self) -> None:
        with self.assertRaises(VMRuntimeError):
            run_source("heisenberg { crystal x = 10 / 0; broadcast(x); }")
        with self.assertRaises(VMRuntimeError):
            run_source("heisenberg { crystal a[2] = {1, 2}; broadcast(a[5]); }")
        with self.assertRaises(VMRuntimeError):
            run_source("heisenberg { crystal u; broadcast(u); }")

    def test_short_circuit_and(self) -> None:
        src = """
        heisenberg {
            crystal d = 0;
            suspect (d != 0 AND (10 / d) > 1) {
                broadcast("unreachable");
            } alibi {
                broadcast("short-circuit ok");
            }
        }
        """
        self.assertEqual(run_source(src), ["short-circuit ok"])

    def test_register_spilling_and_deep_expression(self) -> None:
        src = """
        heisenberg {
            crystal x = 1;
            crystal res = (x + 1) + ((x + 2) + ((x + 3) + ((x + 4) + ((x + 5) + ((x + 6) + ((x + 7) + (x + 8)))))));
            broadcast(res);
        }
        """
        self.assertEqual(run_source(src, optimize=False), ["44"])
        self.assertEqual(run_source(src, optimize=True), ["44"])

    def test_calculator_example(self) -> None:
        src = (ROOT / "examples" / "calculator.bb").read_text(encoding="utf-8")
        inp = (ROOT / "examples" / "calculator.input.txt").read_text(encoding="utf-8").splitlines()
        out = run_source(src, stdin_lines=inp, optimize=True)
        self.assertEqual(out, run_source(src, stdin_lines=inp, optimize=False))
        results = [line for line in out if not line.startswith("Enter ")]
        self.assertEqual(results, ["20", "42", "Error: division by zero", "0", "2", "Calculator closed."])


if __name__ == "__main__":
    unittest.main()
