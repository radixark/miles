import pytest

from miles.rollout.rm_hub.latex_arithmetic import UnsupportedLatexError, parse_latex_arithmetic
from miles.rollout.rm_hub.math_utils import grade_answer_verl


@pytest.mark.parametrize(
    "latex,text,has_compound_fraction",
    [
        (r"\frac{1}{2}", "((1)/(2))", False),
        (r"\frac{\sqrt3}2", "((sqrt(3))/(2))", False),
        (r"\dfrac{x+1}{2}", "((x+1)/(2))", True),
        (r"\frac{1}{2n}", "((1)/(2*n))", True),
        (r"\left(\frac{x}{2}\right)^2", "(((x)/(2)))^2", False),
        (r"\frac12\frac13", "((1)/(2))*((1)/(3))", False),
        (r"2\sqrt{3}\,\pi - x^{-1}", "2*sqrt(3)*pi-x^-1", False),
        (r"Q\cdot(2x)", "q*(2*x)", False),
        (r"2(x+1)", "2*(x+1)", False),
        (r"n(n-1)", "n*(n-1)", False),
        (r"x\left(12+x\right)", "x*(12+x)", False),
    ],
)
def test_keeps_the_grouping(latex, text, has_compound_fraction):
    parsed = parse_latex_arithmetic(latex)
    assert (parsed.text, parsed.has_compound_fraction) == (text, has_compound_fraction)


@pytest.mark.parametrize(
    "latex",
    [
        "",
        r"\frac",
        r"\frac{1",
        r"\frac{}{2}",
        r"\sqrt[3]{x}",
        r"7\frac{3}{4}",
        "1/2x",
        "2 3",
        "f(x)",
        "x^2^3",
        "x!",
        "(1,2)",
        "x=1",
        "a_1",
        r"5\text{ cm}",
        r"a \pm b",
        "x+1.5",
        "1e-3",
        "1{23}",
        "2x{+3}",
        "((x+1)^2+1)^2",
        "P(x)",
        "P(2x)",
        "Q(2x)",
        r"R\left(2x\right)",
        r"v(x+1)^2",
        "u(x+1)",
        "a(b+1)",
        "f(2+g)",
        "F(F)",
        r"1\,000^2",
        "sqrt(3)",
        "2pi",
        "x cm",
        r"\left x",
    ],
)
def test_refuses_what_it_cannot_read_exactly(latex):
    with pytest.raises(UnsupportedLatexError):
        parse_latex_arithmetic(latex)


@pytest.mark.parametrize(
    "answer,label",
    [
        (r"\frac{1+\sqrt{5}}{2}", r"\frac{\sqrt{5}+1}{2}"),
        (r"\dfrac{2-\sqrt{2}}{2}", r"1-\frac{\sqrt{2}}{2}"),
        (r"\frac{1}{2\sqrt{2}}", r"\frac{\sqrt{2}}{4}"),
        (r"\frac{2p-1}{p}", r"2-\frac{1}{p}"),
        (r"\frac{1}{\frac{2}{x}}", r"\frac{x}{2}"),
        (r"1/\frac{1+1}{3}", "3/2"),
        (r"\frac{x}{2}^2", r"\frac{x^2}{2+2}"),
        (r"\frac{1+\frac12\frac13}{2}", "7/12"),
        (r"\frac{Q\cdot(2x)+Q\cdot(3x)}{2}", r"\frac{Q\cdot(5x)}{2}"),
        (r"\dfrac{a(a+1)}{(a-1)^2}", r"\frac{a^2+a}{(a-1)^2}"),
        (r"\frac{n^2-n}{2}", r"\frac{n(n-1)}{2}"),
        # read by the normalized comparison
        (r"x^{\frac{1}{2n}}", r"x^{\frac{1}{2\cdot n}}"),
        (r"(\frac{1}{2x},3)", r"(\frac{1}{2\cdot x},3)"),
        (r"\frac{1e-3}{2}", "0.0005"),
        (r"\frac{1}{2{3}}", "1/23"),
        (r"\frac{1}{2\pi}", r"\frac{1}{2pi}"),
        (r"\frac{x+1}{2} cm", r"\frac{x+1}{2}"),
    ],
)
def test_equal_fractions_are_accepted(answer, label):
    assert grade_answer_verl(rf"\boxed{{{answer}}}", label) is True


@pytest.mark.parametrize(
    "answer,label",
    [
        (r"1+\frac{\sqrt{5}}{2}", r"\frac{1+\sqrt{5}}{2}"),
        (r"\frac{2}{x}+1", r"\frac{2}{x+1}"),
        (r"\frac{1}{x}y", r"\frac{1}{xy}"),
        (r"\frac{\sqrt{3}}{2}", r"\frac{1}{2\sqrt{3}}"),
        # a fraction is one group next to division, powers, factorials and products
        (r"1/\frac{1+1}{3}", "1/6"),
        (r"\frac{2+1}{2}^2", "3/4"),
        (r"\frac{x}{2}^2", r"\frac{x}{2+2}"),
        (r"\frac{1+2}{3}!", "0.5"),
        (r"\frac{1+\frac12\frac13}{2}", "11/12"),
        # root indices and the braces of scripts are lost in the normalized text
        (r"\frac{1+\sqrt[3]{x}}{2}", r"\frac{\sqrt{x}+1}{2}"),
        (r"\left(\frac{1+2}{4}\right)^{1/2}", "3/8"),
        (r"\frac{5}{2^{n-1}}", "5/(2^n-1)"),
        (r"x^{\frac{1}{2n}}", "x/(2n)"),
        (r"(\sqrt2,x^{1/2})", r"(\sqrt2,x/2)"),
        # refused by the exact reader, so nothing new is accepted
        (r"\frac{1.0+10^{-20}}{2}", "1/2"),
        (r"3/4+(10^9*10^9+1.0-10^9*10^9)", r"\frac{1+2}{4}"),
        (r"\frac{1}{2{3}}", "1/6"),
        (r"\frac{1}{2{+3}}", "1/6"),
        (r"\frac{1e-3}{2}", "(e-3)/2"),
        (r"\frac{X+1}{2}", "(x+1)/2"),
        (r"\frac{1}{2x}+P(x)", "1/(2x)+p*x"),
        (r"\frac{1}{2}+\sqrt3", r"\frac{1}{2+\sqrt3}"),
        (r"\frac{Q(2x)+Q(3x)}{2}", r"\frac{Q(5x)}{2}"),
        (r"\frac{P(2x)+P(3x)}{2}", r"\frac{P(5x)}{2}"),
        (r"\frac{n(n-1)}{2}", r"\frac{n^2+n}{2}"),
        (r"\frac{a(b+1)}{2}", r"\frac{ab+a}{2}"),
        (r"\frac{1}{1\,000^2+2}", "1/2"),
        (r"\frac{1+1\,234^2}{2}", "54757/2"),
        # an integer label needs an integer answer
        (r"\frac{1+5}{2}", "3"),
    ],
)
def test_unequal_fractions_are_rejected(answer, label):
    assert grade_answer_verl(rf"\boxed{{{answer}}}", label) is False


def test_deep_nesting_falls_back_to_the_normalized_comparison():
    answer = "(" * 5000 + "x" + ")" * 5000
    assert grade_answer_verl(rf"\boxed{{{answer}}}", r"\frac{x+1}{2}") is False


def test_nested_powers_are_not_evaluated():
    base = "2"
    for _ in range(12):
        base = rf"(\frac{{{base}}}{{1+0}})^9"
    with pytest.raises(UnsupportedLatexError):
        parse_latex_arithmetic(base)
