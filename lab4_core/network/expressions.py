"""Compile reference formulas into the decoder's ordered DAG."""

import ast

from lab4_core.network.graph import CONSTANTS, INPUTS, NODE_START, WEIGHT_START, Graph


OPERATIONS = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL", ast.Div: "DIV"}
FUNCTIONS = {"log": "LOG", "sin": "SIN"}


def reference_graph(inputs, parameters, formulas):
    indices = {name: INPUTS.index(name) for name in inputs}
    indices.update({name: WEIGHT_START + i for i, name in enumerate(parameters)})
    nodes = []

    def node(operation, first, second=-1):
        nodes.append((operation, first, second))
        return NODE_START + len(nodes) - 1

    def compile_node(expr):
        if isinstance(expr, ast.Name):
            return indices[expr.id]
        if isinstance(expr, ast.Constant) and str(expr.value) in CONSTANTS:
            return len(INPUTS) + CONSTANTS.index(str(expr.value))
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            return node("NEG", compile_node(expr.operand))
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
                and expr.func.id in FUNCTIONS and len(expr.args) == 1 and not expr.keywords):
            return node(FUNCTIONS[expr.func.id], compile_node(expr.args[0]))
        if isinstance(expr, ast.BinOp):
            first = compile_node(expr.left)
            if isinstance(expr.op, ast.Pow) and isinstance(expr.right, ast.Constant) and expr.right.value == 2:
                return node("SQUARE", first)
            second = compile_node(expr.right)
            operation = OPERATIONS[type(expr.op)]
            if operation == "MUL":
                if WEIGHT_START <= first < NODE_START:
                    return node("SCALE", second, first)
                if WEIGHT_START <= second < NODE_START:
                    return node("SCALE", first, second)
            return node(operation, first, second)
        raise ValueError(f"Unsupported reference expression {ast.dump(expr)}")

    roots = [compile_node(ast.parse(formula, mode="eval").body) for formula in formulas]
    # The decoder connects the final K expressions to the K outputs.
    end = NODE_START + len(nodes)
    if roots != list(range(end - len(roots), end)):
        roots = [node("ID", root) for root in roots]
    return Graph(tuple(nodes), tuple(roots))
