// BreakingLang Simple Calculator Example

cook crystal applyOp(crystal a, crystal b, flask op) {
    crystal result = 0;
    cartel (op) {
        batch '+':
            result = a + b;
            bail;
        batch '-':
            result = a - b;
            bail;
        batch '*':
            result = a * b;
            bail;
        batch '/':
            suspect (b == 0) {
                broadcast("Error: division by zero");
                deliver 0;
            }
            result = a / b;
            bail;
        batch '%':
            suspect (b == 0) {
                broadcast("Error: modulo by zero");
                deliver 0;
            }
            result = a % b;
            bail;
        backup:
            broadcast("Unknown operator");
    }
    deliver result;
}

heisenberg {
    legit running = pure;
    cooking (running) {
        flask op;
        broadcast("Enter operator (+, -, *, /, %, or q to quit):");
        interrogate(op);

        suspect (op == 'q') {
            running = bunk;
            bail;
        }

        crystal a;
        crystal b;
        broadcast("Enter first integer:");
        interrogate(a);
        broadcast("Enter second integer:");
        interrogate(b);

        crystal ans = applyOp(a, b, op);
        broadcast(ans);
    }
    broadcast("Calculator closed.");
}
