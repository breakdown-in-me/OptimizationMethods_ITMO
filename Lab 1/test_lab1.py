import unittest
from MetOpt_lab1 import solve, InfeasibleProblem, UnboundedProblem


class TestSimplex(unittest.TestCase):
    def test_variant4_max(self):
        x, z = solve([3, 1, 4, 2],
                     [[2, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1]],
                     ["<=", "=", ">="], [8, 5, 4], "max")
        self.assertAlmostEqual(z, 22.5)
        self.assertAlmostEqual(sum(x[i] * v for i, v in enumerate([3, 1, 4, 2])), 22.5)

    def test_min(self):
        x, z = solve([3, 1, 4, 2],
                     [[2, 1, 1, 0], [1, 0, 1, 1], [0, 1, 0, 1]],
                     ["<=", "=", ">="], [8, 5, 4], "min")
        self.assertAlmostEqual(z, 10)

    def test_no_feasible_solution(self):
        with self.assertRaises(InfeasibleProblem):
            solve([1, 1], [[1, 1], [1, 1]], ["<=", ">="], [1, 3])

    def test_unbounded(self):
        with self.assertRaises(UnboundedProblem):
            solve([1], [[1]], [">="], [1], "max")

    def test_negative_rhs(self):
        x, z = solve([1], [[-1]], ["<="], [-2], "min")
        self.assertAlmostEqual(z, 2)

    def test_redundant_equality(self):
        x, z = solve([1], [[1], [2]], ["=", "="], [3, 6])
        self.assertAlmostEqual(z, 3)


if __name__ == "__main__":
    unittest.main()
