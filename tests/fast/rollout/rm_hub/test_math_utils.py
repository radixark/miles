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
            ("9007199254740992", "9007199254740992"),
            ("9007199254740993", "9007199254740993"),
            ("-9007199254740993", "-9007199254740993"),
            ("+0009007199254740993", "9007199254740993"),
            ("- 9007199254740993", "-9007199254740993"),
            ("9007199254740993.0", "9007199254740993"),
            ("9007199254740,993", "9007199254740993"),
            ("9,007,199,254,740,993", "9,007,199,254,740,993"),
            ("-000", "0"),
            ("1.00000001", "1"),
            ("0.99999999", "1"),
            ("1" + "0" * 308, "1" + "0" * 308),
            ("1" + "0" * 307 + "1", "1" + "0" * 307 + "1"),
            ("1" + "0" * 4500, "1" + "0" * 4500),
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

    def test_huge_power_answer_is_graded_quickly(self):
        assert grade_answer_verl(r"\boxed{9**9**9}", r"\frac{1}{3}") is False

    @pytest.mark.parametrize(
        "given,ground_truth,expected",
        [
            (str(2**53 - 1), str(2**53), False),
            (str(2**53 + 1), str(2**53), False),
            (str(2**53 + 2), str(2**53 + 1), False),
            (str(2**53 + 1), str(2**53 + 1), True),
            (f"-{2**53 + 1}", f"-{2**53}", False),
            (f"-{2**53 + 1}", f"-{2**53 + 1}", True),
            (f"+00{2**53 + 1}", str(2**53 + 1), True),
            (f"{2**53 + 1}.0", str(2**53), False),
            (f"{2**53 + 1}.0", str(2**53 + 1), True),
            ("9007199254740,993", "9007199254740992", False),
            ("9007199254740,993", "9007199254740993", True),
            ("9,007,199,254,740,993", "9,007,199,254,740,992", False),
            ("1" + "0" * 307 + "1", "1" + "0" * 308, False),
            ("1" + "0" * 308, "1" + "0" * 308, True),
            ("1" + "0" * 309 + "+0", "1" + "0" * 309, True),
            ("2/4", "1/2", False),
            ("1.00000001", "1", True),
            ("1.5", "1", False),
        ],
    )
    def test_large_integers_keep_exact_precision(self, given, ground_truth, expected):
        assert grade_answer_sympy(given, ground_truth) is expected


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
            (r"\boxed{9007199254740993}", "9007199254740992", False),
            (r"\boxed{9007199254740993}", "9007199254740993", True),
            (r"\boxed{-9007199254740993}", "-9007199254740992", False),
        ],
    )
    def test_grade_answer_verl(self, solution, ground_truth, expected):
        assert grade_answer_verl(solution, ground_truth) == expected
