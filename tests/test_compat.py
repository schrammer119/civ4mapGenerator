import ast
import math
import os
import unittest


def parse_planetsim():
    source_path = os.path.join(os.path.dirname(__file__), "..", "PlanetSim.py")
    with open(source_path, "r") as source_file:
        return ast.parse(source_file.read(), filename=source_path)


class Python24SyntaxTests(unittest.TestCase):
    def test_planetsim_uses_true_division_like_the_python3_tests(self):
        future_names = [
            alias.name
            for node in parse_planetsim().body
            if isinstance(node, ast.ImportFrom) and node.module == "__future__"
            for alias in node.names
        ]
        self.assertIn("division", future_names)

    def test_planetsim_has_no_infinite_float_literals(self):
        # Python 2.4 on Windows writes inf to .pyc as 1.#INF, which reloads as 1.0.
        infinite_lines = [
            node.lineno
            for node in ast.walk(parse_planetsim())
            if isinstance(node, ast.Constant)
            and isinstance(node.value, float)
            and math.isinf(node.value)
        ]
        self.assertEqual([], infinite_lines)

    def test_planetsim_avoids_conditional_expressions(self):
        syntax_tree = parse_planetsim()

        conditional_lines = [
            node.lineno for node in ast.walk(syntax_tree) if isinstance(node, ast.IfExp)
        ]
        self.assertEqual(
            [],
            conditional_lines,
            "Python 2.4 cannot parse conditional expressions.",
        )


if __name__ == "__main__":
    unittest.main()
