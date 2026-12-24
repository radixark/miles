"""Write the prompt data of the local-sandbox coding example: small Python tasks with unit tests, no download.

Every function in SPECS gives two tasks: `fix` (the module ships with a one-line bug) and `implement` (the module
ships with a stub). A task is a project of two files, `<module>.py` and `test_<module>.py` (a few visible cases),
plus hidden tests (all cases) that only the grader sees. Expected values come from running the reference
implementation here, and every task is checked: the reference passes all hidden tests, and the shipped code fails
at least one visible and one hidden test.

    python make_tasks.py --out tasks.jsonl [--kinds fix,implement]

Each line is {"messages": [system, user], "metadata": {"coding_task": {...}}} for
`--prompt-data tasks.jsonl --input-key messages --metadata-key metadata`.
"""

import argparse
import json
import os

# (function name, what it should do, reference source, (reference text, its buggy replacement), argument tuples)
SPECS = [
    (
        "add_numbers",
        "Return the sum of the two numbers a and b.",
        "def add_numbers(a, b):\n    return a + b\n",
        ("a + b", "a - b"),
        [(1, 2), (0, 0), (-3, 3), (10, 5), (2.5, 0.5), (-4, -6), (100, 1), (7, 0)],
    ),
    (
        "is_even",
        "Return True if the integer n is even, else False.",
        "def is_even(n):\n    return n % 2 == 0\n",
        ("== 0", "== 1"),
        [(2,), (3,), (0,), (-4,), (-7,), (10,), (11,), (1,)],
    ),
    (
        "max_of_three",
        "Return the largest of the three numbers a, b and c.",
        "def max_of_three(a, b, c):\n    return max(a, b, c)\n",
        ("max(a, b, c)", "max(a, b)"),
        [(1, 2, 3), (3, 2, 1), (2, 3, 1), (5, 5, 9), (-1, -2, -3), (0, 0, 0), (4, 9, 9), (7, 1, 8)],
    ),
    (
        "reverse_string",
        "Return the string s reversed.",
        "def reverse_string(s):\n    return s[::-1]\n",
        ("s[::-1]", "s[1:]"),
        [("abc",), ("",), ("a",), ("hello",), ("ab",), ("racecar",), ("Python",), ("12 3",)],
    ),
    (
        "count_vowels",
        "Return how many vowels (a, e, i, o, u, upper or lower case) the string s contains.",
        'def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in "aeiou")\n',
        ('"aeiou"', '"aeio"'),
        [("hello",), ("sky",), ("AEIOU",), ("",), ("queue",), ("Umbrella",), ("rhythm",), ("audio",)],
    ),
    (
        "factorial",
        "Return n! for a non-negative integer n (0! is 1).",
        "def factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n",
        ("range(2, n + 1)", "range(2, n)"),
        [(0,), (1,), (2,), (3,), (5,), (6,), (10,), (4,)],
    ),
    (
        "fibonacci",
        "Return the n-th Fibonacci number, with fibonacci(0) == 0 and fibonacci(1) == 1.",
        "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
        ("return a", "return b"),
        [(0,), (1,), (2,), (3,), (5,), (8,), (10,), (15,)],
    ),
    (
        "is_palindrome",
        "Return True if the string s reads the same forwards and backwards.",
        "def is_palindrome(s):\n    return s == s[::-1]\n",
        ("s[::-1]", "s[::1]"),
        [("racecar",), ("ab",), ("",), ("a",), ("abba",), ("abca",), ("noon",), ("python",)],
    ),
    (
        "sum_list",
        "Return the sum of the numbers in the list xs (0 for an empty list).",
        "def sum_list(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total\n",
        ("total += x", "total = x"),
        [([1, 2, 3],), ([],), ([5],), ([-1, 1],), ([10, 20, 30, 40],), ([0, 0],), ([2, 2, 2],), ([7, -3, 4],)],
    ),
    (
        "clamp",
        "Return x limited to the range [low, high].",
        "def clamp(x, low, high):\n    return max(low, min(x, high))\n",
        ("min(x, high)", "max(x, high)"),
        [(5, 0, 10), (-5, 0, 10), (15, 0, 10), (0, 0, 10), (10, 0, 10), (3, 3, 3), (7, 8, 9), (2.5, 0, 1)],
    ),
    (
        "count_words",
        "Return the number of whitespace-separated words in the string s.",
        "def count_words(s):\n    return len(s.split())\n",
        ("s.split()", 's.split(" ")'),
        [("a b c",), ("",), ("hello",), ("  two  words ",), ("one\ttwo\nthree",), ("x  y",), (" ",), ("a b",)],
    ),
    (
        "first_index",
        "Return the index of the first occurrence of target in the list xs, or -1 if it is absent.",
        "def first_index(xs, target):\n    for i, x in enumerate(xs):\n        if x == target:\n            return i\n    return -1\n",
        ("return -1", "return 0"),
        [([1, 2, 3], 2), ([1, 2, 3], 4), ([], 1), ([5, 5], 5), ([7, 8, 9], 9), ([0], 0), ([3, 1, 3], 3), ([2, 4], 3)],
    ),
    (
        "average",
        "Return the arithmetic mean of the numbers in xs, or 0 for an empty list.",
        "def average(xs):\n    if not xs:\n        return 0\n    return sum(xs) / len(xs)\n",
        ("sum(xs) / len(xs)", "sum(xs) / (len(xs) + 1)"),
        [([1, 2, 3],), ([],), ([4],), ([2, 4],), ([0, 0, 0],), ([10, 20, 30, 40],), ([-2, 2],), ([1, 2],)],
    ),
    (
        "unique_sorted",
        "Return the distinct values of the list xs in ascending order.",
        "def unique_sorted(xs):\n    return sorted(set(xs))\n",
        ("sorted(set(xs))", "sorted(xs)"),
        [([3, 1, 2],), ([1, 1, 1],), ([],), ([2, 1, 2, 1],), ([5],), ([9, 8, 9, 7],), ([0, -1, 0],), ([4, 4, 3, 3],)],
    ),
    (
        "absolute_difference",
        "Return the absolute value of the difference between the numbers a and b.",
        "def absolute_difference(a, b):\n    return abs(a - b)\n",
        ("abs(a - b)", "a - b"),
        [(1, 5), (5, 1), (0, 0), (-3, 3), (10, 4), (4, 10), (-2, -7), (6, 6)],
    ),
    (
        "is_prime",
        "Return True if the integer n is a prime number.",
        "def is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n",
        ("if n < 2:", "if n < 1:"),
        [(1,), (2,), (3,), (4,), (17,), (18,), (0,), (25,), (29,), (-5,)],
    ),
    (
        "gcd",
        "Return the greatest common divisor of the non-negative integers a and b.",
        "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
        ("a % b", "a // b"),
        [(12, 8), (7, 3), (10, 0), (0, 5), (9, 9), (100, 75), (17, 34), (21, 14)],
    ),
    (
        "capitalize_words",
        "Return the string s with the first letter of every space-separated word in upper case.",
        'def capitalize_words(s):\n    return " ".join(w[:1].upper() + w[1:] for w in s.split(" "))\n',
        ("w[1:]", "w[2:]"),
        [("hello world",), ("",), ("a",), ("one two three",), ("already Done",), ("x y",), ("python",), ("ab cd",)],
    ),
    (
        "second_largest",
        "Return the second largest distinct value in the list xs, or None if there is none.",
        "def second_largest(xs):\n    values = sorted(set(xs))\n    if len(values) < 2:\n        return None\n    return values[-2]\n",
        ("values[-2]", "values[-1]"),
        [([1, 2, 3],), ([5, 5],), ([],), ([4, 1],), ([9, 9, 8],), ([3],), ([-1, -2, -3],), ([10, 20, 20, 5],)],
    ),
    (
        "count_char",
        "Return how many times the character ch occurs in the string s.",
        "def count_char(s, ch):\n    count = 0\n    for c in s:\n        if c == ch:\n            count += 1\n    return count\n",
        ("count += 1", "count = 1"),
        [
            ("banana", "a"),
            ("banana", "z"),
            ("", "a"),
            ("aaa", "a"),
            ("abcabc", "c"),
            ("x", "x"),
            ("hello", "l"),
            ("mississippi", "s"),
        ],
    ),
    (
        "flatten",
        "Return one list holding the items of every list in the list of lists xss, in order.",
        "def flatten(xss):\n    out = []\n    for xs in xss:\n        out.extend(xs)\n    return out\n",
        ("out.extend(xs)", "out.append(xs)"),
        [
            ([[1, 2], [3]],),
            ([],),
            ([[]],),
            ([[1], [2], [3]],),
            ([[5, 6, 7]],),
            ([[], [1]],),
            ([[0, 0], [0]],),
            ([["a"], ["b", "c"]],),
        ],
    ),
    (
        "running_total",
        "Return the list of cumulative sums of the list xs.",
        "def running_total(xs):\n    out, total = [], 0\n    for x in xs:\n        total += x\n        out.append(total)\n    return out\n",
        ("out.append(total)", "out.append(x)"),
        [([1, 2, 3],), ([],), ([5],), ([1, -1, 1],), ([0, 0],), ([10, 20],), ([2, 2, 2, 2],), ([-3, 3, 4],)],
    ),
    (
        "merge_dicts",
        "Return a new dict with the items of a and b; on a shared key the value from b wins.",
        "def merge_dicts(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n",
        ("out.update(b)", "out.update(a)"),
        [
            ({"x": 1}, {"y": 2}),
            ({}, {}),
            ({"x": 1}, {"x": 2}),
            ({"a": 1, "b": 2}, {"b": 3}),
            ({}, {"k": 0}),
            ({"k": 0}, {}),
            ({"a": 1}, {"a": 1}),
            ({"p": 5, "q": 6}, {"q": 7, "r": 8}),
        ],
    ),
    (
        "remove_duplicates",
        "Return the list xs without repeated values, keeping the first occurrence of each.",
        "def remove_duplicates(xs):\n    seen, out = set(), []\n    for x in xs:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n",
        ("if x not in seen:", "if x in seen:"),
        [
            ([1, 2, 1],),
            ([],),
            ([3, 3, 3],),
            ([1, 2, 3],),
            ([2, 1, 2, 1],),
            ([0],),
            (["a", "b", "a"],),
            ([5, 4, 5, 4, 3],),
        ],
    ),
    (
        "leap_year",
        "Return True if year is a leap year in the Gregorian calendar.",
        "def leap_year(year):\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)\n",
        ("year % 400 == 0", "year % 200 == 0"),
        [(2200,), (2000,), (2024,), (2023,), (2100,), (1600,), (1900,), (2004,)],
    ),
    (
        "truncate_text",
        "Return s unchanged if it has at most n characters, else its first n characters followed by '...'.",
        'def truncate_text(s, n):\n    if len(s) <= n:\n        return s\n    return s[:n] + "..."\n',
        ("len(s) <= n", "len(s) < n"),
        [("hello", 3), ("hello", 5), ("hello", 10), ("", 0), ("ab", 1), ("abc", 3), ("python", 2), ("x", 1)],
    ),
]

KINDS = ("fix", "implement")
VISIBLE_CASES = 3

SYSTEM_PROMPT = (
    "You are a software engineer working in a Linux shell inside a small Python project. "
    "Solve the task the user describes by calling tools. Work in small steps: look at the files, change the code, "
    "run the tests, and call submit when the tests pass. Use python3. Every reply must end with a tool call; a reply may hold several calls, which run in order. "
    "Keep the text before a call short: a reply cut at its length limit runs nothing. Put scratch files in $TMPDIR."
)


def _test_file(func: str, cases: list[tuple], expected: list, class_name: str) -> str:
    lines = ["import unittest", "", f"from {func} import {func}", "", "", f"class {class_name}(unittest.TestCase):"]
    for i, (args, want) in enumerate(zip(cases, expected, strict=True)):
        call = f"{func}({', '.join(repr(a) for a in args)})"
        lines += [f"    def test_case_{i}(self):", f"        self.assertEqual({call}, {want!r})", ""]
    lines += ["", 'if __name__ == "__main__":', "    unittest.main()", ""]
    return "\n".join(lines)


def _passes(source: str, func: str, cases: list[tuple], expected: list) -> int:
    """How many cases `source` gets right (generator-time check of trusted code)."""
    scope: dict = {}
    try:
        exec(source, scope)  # noqa: S102
    except Exception:
        return 0
    ok = 0
    for args, want in zip(cases, expected, strict=True):
        try:
            got = scope[func](*json.loads(json.dumps(args)))
            ok += got == want and type(got) is type(want)
        except Exception:
            pass
    return ok


def build_tasks(kinds: tuple[str, ...] = KINDS) -> list[dict]:
    """Every task of the given kinds, with its reference solution."""
    tasks = []
    for func, description, reference, (old, new), cases in SPECS:
        assert reference.count(old) == 1, f"{func}: bug anchor {old!r} must occur once"
        scope: dict = {}
        exec(reference, scope)  # noqa: S102
        expected = [scope[func](*json.loads(json.dumps(args))) for args in cases]
        assert _passes(reference, func, cases, expected) == len(cases), f"{func}: reference fails its own cases"
        shipped_and_statement = {
            "fix": (
                reference.replace(old, new),
                f"The function `{func}` in `{func}.py` has a bug. It should: {description}",
            ),
            "implement": (
                f"{reference.splitlines()[0]}\n    raise NotImplementedError\n",
                f"Implement the function `{func}` in `{func}.py`. It should: {description}",
            ),
        }
        visible = _test_file(func, cases[:VISIBLE_CASES], expected[:VISIBLE_CASES], "TestVisible")
        for kind in kinds:
            shipped, statement = shipped_and_statement[kind]
            baseline = _passes(shipped, func, cases, expected)
            assert baseline < len(cases), f"{func}/{kind}: shipped code passes every hidden test"
            assert (
                _passes(shipped, func, cases[:VISIBLE_CASES], expected[:VISIBLE_CASES]) < VISIBLE_CASES
            ), f"{func}/{kind}: shipped code passes every visible test"
            tasks.append(
                {
                    "id": f"{kind}-{func}",
                    "statement": (
                        f"{statement}\n\nThe project directory contains `{func}.py` and `test_{func}.py`. "
                        f"Edit `{func}.py` so that the tests pass, then call submit."
                    ),
                    "files": {f"{func}.py": shipped, f"test_{func}.py": visible},
                    "visible_tests": [f"test_{func}.py"],
                    "hidden_tests": {f"hidden_test_{func}.py": _test_file(func, cases, expected, "TestHidden")},
                    "hidden_total": len(cases),
                    "baseline_passed": baseline,
                    "solution": {f"{func}.py": reference},
                }
            )
    return tasks


def prompt_record(task: dict) -> dict:
    """The prompt-data record of a task; its reference solution stays out."""
    public = {key: value for key, value in task.items() if key not in ("solution", "statement")}
    return {
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task["statement"]}],
        "metadata": {"coding_task": public},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--kinds", default=",".join(KINDS), help="comma-separated subset of: " + ", ".join(KINDS))
    args = parser.parse_args()
    kinds = tuple(args.kinds.split(","))
    if unknown := set(kinds) - set(KINDS):
        parser.error(f"--kinds: unknown {sorted(unknown)}")
    tasks = build_tasks(kinds)
    # the hidden tests are for the agent's user only: an unprivileged sandbox uid must not be able to read them
    with open(os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        os.fchmod(f.fileno(), 0o600)
        for task in tasks:
            f.write(json.dumps(prompt_record(task)) + "\n")
    print(f"{len(tasks)} tasks ({', '.join(kinds)}) -> {args.out}")


if __name__ == "__main__":
    main()
