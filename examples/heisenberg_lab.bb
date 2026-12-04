/* BreakingLang v1.0 - Full Demonstration of All Mandatory Constructs */

// Function overloading: crystal vs purity
cook crystal calcYield(crystal batches, crystal bonus) {
    deliver batches + bonus;
}

cook purity calcYield(purity base, purity boost) {
    deliver base + boost;
}

// Recursive function
cook crystal factorial(crystal n) {
    suspect (n <= 1) {
        deliver 1;
    }
    deliver n * factorial(n - 1);
}

// Void (ricin) function
cook ricin announce(formula cookName) {
    broadcast("Lab active for: " + cookName);
    deliver;
}

heisenberg {
    formula cookName;
    interrogate(cookName);
    announce(cookName);

    crystal totalYield = 0;
    purity batchPurity = 95.5;
    flask grade = 'A';
    legit isPure = bunk;

    crystal trays[3] = {100, 200, 300};
    crystal reserve[2];
    reserve[0] = 7;
    trays[1] = calcYield(trays[1], 50);

    // For loop (distribute)
    distribute (crystal i = 0; i < 3; i = i + 1) {
        totalYield = totalYield + trays[i];
    }

    // While loop (cooking) with nextCook & bail
    crystal step = 0;
    cooking (step < 4) {
        step = step + 1;
        suspect (step == 2) {
            nextCook;
        }
        totalYield = totalYield + 100;
        suspect (step == 3) {
            bail;
        }
    }

    // Do-while loop (testBatch ... cooking)
    testBatch {
        totalYield = totalYield + 150;
    } cooking (totalYield < 1000);

    // Nested if-else with logical AND / OR / NOT and relational ops
    suspect (totalYield >= 1000 AND NOT isPure) {
        suspect (grade == 'A' OR batchPurity > 99.0) {
            isPure = pure;
            broadcast("99.1% Blue Sky!");
        } alibi {
            broadcast("Acceptable batch.");
        }
    } alibi {
        broadcast("Batch ruined!");
    }

    // Switch-case (cartel / batch / backup)
    cartel (grade) {
        batch 'A':
            broadcast("Grade A product");
            bail;
        batch 'B':
            broadcast("Grade B product");
            bail;
        backup:
            broadcast("Discard batch");
    }

    // Arithmetic precedence, CSE & constant folding demo + overloaded float call
    crystal exprVal = (20 - 5) * 2 / 3 % 4;
    purity boosted = calcYield(batchPurity, 3.6);
    legit ok = exprVal != 0 AND boosted <= 100.0;
    crystal fact4 = factorial(4);

    broadcast(totalYield);
    broadcast(exprVal);
    broadcast(boosted);
    broadcast(ok);
    broadcast(isPure);
    broadcast(reserve[0]);
    broadcast(fact4);
}
