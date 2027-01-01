import os
import subprocess
import sys

import pytest

from miles.rollout.rm_hub.math_utils import (
    _normalize,
    extract_answer,
    grade_answer_mathd,
    grade_answer_sympy,
    grade_answer_verl,
    last_boxed_only_string,
    remove_boxed,
    should_allow_eval,
)


class TestLastBoxedOnlyString:
    @pytest.mark.parametrize(
        "input_str,expected",
        [
            (r"The answer is \boxed{42}", r"\boxed{42}"),
            (r"\boxed{x^2 + 1}", r"\boxed{x^2 + 1}"),
            (r"So \boxed{\frac{1}{2}}", r"\boxed{\frac{1}{2}}"),
            (r"No boxed here", None),
            (r"Multiple \boxed{1} and \boxed{2}", r"\boxed{2}"),
            (r"\boxed{nested {braces}}", r"\boxed{nested {braces}}"),
            (r"\fbox{fbox content}", r"\fbox{fbox content}"),
            ("", None),
        ],
    )
    def test_last_boxed_only_string(self, input_str, expected):
        assert last_boxed_only_string(input_str) == expected


class TestRemoveBoxed:
    @pytest.mark.parametrize(
        "input_str,expected",
        [
            (r"\boxed{42}", "42"),
            (r"\boxed{x^2 + 1}", "x^2 + 1"),
            (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
            (r"\fbox{7}", "7"),
            ("not boxed", None),
            (None, None),
        ],
    )
    def test_remove_boxed(self, input_str, expected):
        assert remove_boxed(input_str) == expected


class TestExtractAnswer:
    @pytest.mark.parametrize(
        "input_str,expected",
        [
            (r"The answer is \boxed{42}", "42"),
            (r"So \boxed{\frac{1}{2}}", r"\frac{1}{2}"),
            (r"Multiple \boxed{1} then \boxed{final}", "final"),
            (r"so the answer is $\fbox{7}$.", "7"),
            (r"\boxed{1} then \fbox{2}", "1"),
            (r"No boxed here", None),
            ("", None),
        ],
    )
    def test_extract_answer(self, input_str, expected):
        assert extract_answer(input_str) == expected


class TestNormalize:
    @pytest.mark.parametrize(
        "input_str,expected",
        [
            ("1,000", "1000"),
            (r"\text{hello}", "hello"),
            ("  42  ", "42"),
            (r"100%", "100"),
            (r"\$50", "50"),
            ("HELLO", "hello"),
            ("1,234,567", "1234567"),
            (None, None),
        ],
    )
    def test_normalize(self, input_str, expected):
        assert _normalize(input_str) == expected


class TestGradeAnswerMathd:
    @pytest.mark.parametrize(
        "given,ground_truth,expected",
        [
            ("42", "42", True),
            ("  42  ", "42", True),
            (r"\frac{1}{2}", r"\frac{1}{2}", True),
            ("wrong", "42", False),
            ("", "42", False),
        ],
    )
    def test_grade_answer_mathd(self, given, ground_truth, expected):
        assert grade_answer_mathd(given, ground_truth) == expected


class TestGradeAnswerSympy:
    @pytest.mark.parametrize(
        "given,ground_truth,expected",
        [
            ("42", "42", True),
            ("x^2", "x^2", True),
            ("1/2", "0.5", True),
            (r"\frac{1}{2}", "0.5", True),
            ("wrong", "42", False),
            ("", "42", False),
            ("(1,2)", "(1,2)", True),
            ("(1,2,3)", "(1,2)", False),
            ("42", None, False),
        ],
    )
    def test_grade_answer_sympy(self, given, ground_truth, expected):
        assert grade_answer_sympy(given, ground_truth) == expected

    @pytest.mark.parametrize(
        "expr", ["9^9^9", "9**9**9", "(1)-(99 ** 99 ** 99)", "9^+9^9", "9**-9**9", "9**(9**9)", "2**1000"]
    )
    def test_huge_powers_are_not_evaluated(self, expr):
        # Every spelling of a huge power must be refused; otherwise sympy evaluates it and stalls the reward worker.
        assert not should_allow_eval(expr)

    @pytest.mark.parametrize(
        "given,ground_truth",
        [("2**(-10)", r"\frac{1}{1024}"), ("x**(1/2)", r"\sqrt{x}"), ("2**10/3", r"\frac{1024}{3}")],
    )
    def test_small_star_star_powers_are_still_graded(self, given, ground_truth):
        assert grade_answer_sympy(given, ground_truth)

    @pytest.mark.parametrize("expr", ["(10^9)!", "(10**9)!", "(1/2)-((10^9)!)", "1000000!", "(99*99*99)!", "(10!)!"])
    def test_huge_factorials_are_not_evaluated(self, expr):
        # sympy evaluates n! for an integer n at once, so a huge one stalls the reward worker.
        assert not should_allow_eval(expr)

    @pytest.mark.parametrize(
        "given,ground_truth",
        [("(n+1)!", "(1+n)!"), ("100!", "100!"), ("(2^3)^x", "8^x"), ("2^-10", r"\frac{1}{1024}")],
    )
    def test_small_factorials_and_symbolic_power_towers_are_still_graded(self, given, ground_truth):
        assert grade_answer_sympy(given, ground_truth)

    def test_huge_factorial_answer_is_graded_quickly(self):
        # In a child process, so a regression fails here instead of hanging the test run.
        code = (
            "from miles.rollout.rm_hub.math_utils import grade_answer_verl\n"
            "print(grade_answer_verl(r'\\boxed{(10^9)!}', r'\\frac{1}{3}'))"
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
        try:
            result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, env=env)
        except subprocess.TimeoutExpired:
            pytest.fail("grading (10^9)! did not return within 30 s")
        assert result.stdout.split() == ["False"], result.stderr[-500:]

    def test_huge_power_answer_is_graded_quickly(self):
        assert grade_answer_verl(r"\boxed{9**9**9}", r"\frac{1}{3}") is False


class TestGradeAnswerVerl:
    @pytest.mark.parametrize(
        "solution,ground_truth,expected",
        [
            (r"\boxed{42}", "42", True),
            (r"The answer is \boxed{42}", "42", True),
            (r"\boxed{1/2}", r"\frac{1}{2}", True),
            (r"\boxed{wrong}", "42", False),
            (r"so the answer is $\fbox{42}$.", "42", True),
            ("no boxed", "42", False),
            (r"\boxed{42}", r"\boxed{42}", True),
            (r"\fbox{42}", r"Therefore, $\fbox{42}$.", True),
            ("", "42", False),
            (r"\boxed{42}", "", False),
            (r"\boxed{42}", None, False),
        ],
    )
    def test_grade_answer_verl(self, solution, ground_truth, expected):
        assert grade_answer_verl(solution, ground_truth) == expected
