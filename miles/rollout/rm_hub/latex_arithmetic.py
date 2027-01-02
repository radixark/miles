"""Convert the subset of LaTeX arithmetic whose grouping is unambiguous to text sympy can parse."""

import re
from dataclasses import dataclass

_SKIP_REGEX = re.compile(r"(?:\s|\\[,;:! ]|\\(?:left|right)(?=\s*[()]))+")
_INTEGER_REGEX = re.compile(r"[0-9]+")
_COMMAND_REGEX = re.compile(r"\\[A-Za-z]+")
_ATOM_REGEX = re.compile(r"[0-9]+|[a-z]")
# Text the normalized comparison reads as a number, a function, a unit or pi, not as a product of letters.
_WORD_REGEX = re.compile(r"[0-9][eE][+\-]?[0-9]|[A-Za-z]{3}|pi|ln|cm")
_FRACTIONS = {"\\frac", "\\dfrac", "\\tfrac"}
_PRODUCTS = {"*", "\\cdot", "\\times"}


class UnsupportedLatexError(ValueError):
    """The expression is outside the subset, or its grouping depends on convention."""


@dataclass(frozen=True)
class LatexArithmetic:
    text: str  # in lower case
    letters: frozenset[str]  # in the case of the input
    # Whether dropping the braces of a fraction, as in `a+b/c`, would change what it means.
    has_compound_fraction: bool


def parse_latex_arithmetic(latex: str) -> LatexArithmetic:
    """Parse sums, products, quotients, square roots and simple powers of integers, letters and pi.

    Raises:
        UnsupportedLatexError: for anything else, such as decimals, indexed roots, text, tuples,
            mixed numbers or nested powers.
    """
    without_commands = _COMMAND_REGEX.sub(" ", latex)
    if word := _WORD_REGEX.search(without_commands):
        raise UnsupportedLatexError(f"unsupported {word.group()!r}")
    parser = _Parser(latex)
    text = parser.parse_sum()
    if parser.peek():
        raise UnsupportedLatexError(f"unexpected {parser.peek()!r}")
    return LatexArithmetic(
        text=text,
        letters=frozenset(re.findall(r"[A-Za-z]", without_commands)),
        has_compound_fraction=parser.has_compound_fraction,
    )


@dataclass(frozen=True)
class _Factor:
    text: str
    kind: str  # "integer", "letter", "integer_fraction" or "group"


class _Parser:
    def __init__(self, latex: str) -> None:
        self._latex = latex
        self._pos = 0
        self.has_compound_fraction = False

    def peek(self) -> str:
        """The next token: an integer, a command or one character; empty at the end."""
        if skipped := _SKIP_REGEX.match(self._latex, self._pos):
            self._pos = skipped.end()
        for regex in (_INTEGER_REGEX, _COMMAND_REGEX):
            if match := regex.match(self._latex, self._pos):
                return match.group()
        return self._latex[self._pos : self._pos + 1]

    def _take(self) -> str:
        token = self.peek()
        self._pos += len(token)
        return token

    def _expect(self, token: str) -> None:
        if (taken := self._take()) != token:
            raise UnsupportedLatexError(f"expected {token!r}, got {taken!r}")

    def parse_sum(self) -> str:
        text = self._take() if self.peek() in ("+", "-") else ""
        text += self._parse_product()
        while self.peek() in ("+", "-"):
            text += self._take() + self._parse_product()
        return text

    def _parse_product(self) -> str:
        previous = self._parse_power()
        text = previous.text
        after_slash = False
        while (token := self.peek()) and token not in ("+", "-", ")", "}"):
            explicit = token in _PRODUCTS or token == "/"
            if explicit:
                self._take()
            factor = self._parse_power()
            if not explicit:
                # `1/2x`, `1\,000^2`, `7\frac{3}{4}`, `P(x)` and `f(x+1)` have no single reading.
                if (
                    after_slash
                    or token.isdigit()
                    or (previous.kind == "integer" and factor.kind == "integer_fraction")
                ):
                    raise UnsupportedLatexError("ambiguous juxtaposition")
                if previous.kind == "letter" and token == "(":
                    # In n(n-1) the same symbol is a scalar inside the parentheses.
                    # Keep f(x+1) and other possible function calls on the original grading path.
                    letter = previous.text
                    if not re.fullmatch(rf"\((?:{letter}[+-][0-9]+|[0-9]+[+-]{letter})\)", factor.text):
                        raise UnsupportedLatexError("possible function call")
            after_slash = token == "/"
            text += f"/{factor.text}" if after_slash else f"*{factor.text}"
            previous = factor
        return text

    def _parse_power(self) -> _Factor:
        base = self._parse_atom()
        if self.peek() != "^":
            return base
        self._take()
        exponent = self._parse_argument()
        if "^" in base.text or self.peek() == "^":
            raise UnsupportedLatexError("nested powers can be too large to evaluate")
        if not re.fullmatch(r"-?[0-9]+|[a-z]", exponent):
            exponent = f"({exponent})"
        return _Factor(f"{base.text}^{exponent}", "group")

    def _parse_atom(self) -> _Factor:
        token = self._take()
        if _INTEGER_REGEX.fullmatch(token):
            return _Factor(token, "integer")
        if re.fullmatch(r"[A-Za-z]", token):
            return _Factor(token.lower(), "letter")
        if token == "\\pi":
            return _Factor("pi", "letter")
        if token == "\\sqrt":
            return _Factor(f"sqrt({self._parse_argument()})", "group")
        if token in _FRACTIONS:
            return self._parse_fraction()
        if token == "(":
            text = self.parse_sum()
            self._expect(")")
            return _Factor(f"({text})", "group")
        raise UnsupportedLatexError(f"unsupported {token!r}")

    def _parse_fraction(self) -> _Factor:
        numerator = self._parse_argument()
        denominator = self._parse_argument()
        if re.search(r"(?<=.)[+\-]", numerator) or not _ATOM_REGEX.fullmatch(denominator):
            self.has_compound_fraction = True
        is_integer = numerator.isdigit() and denominator.isdigit()
        return _Factor(f"(({numerator})/({denominator}))", "integer_fraction" if is_integer else "group")

    def _parse_argument(self) -> str:
        """A braced sum, or the single digit or letter that LaTeX takes without braces."""
        token = self.peek()
        if token == "{":
            self._take()
            text = self.parse_sum()
            self._expect("}")
            return text
        if not re.match(r"[0-9A-Za-z]", token):
            raise UnsupportedLatexError(f"unsupported argument {token!r}")
        self._pos += 1
        return token[0].lower()
