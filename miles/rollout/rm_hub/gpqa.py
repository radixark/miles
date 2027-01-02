import re
import string
from collections.abc import Iterable

from miles.utils.reasoning import extract_after_reasoning

DEFAULT_VALID_LETTERS = list(string.ascii_uppercase[:8])


def _strip_chain_of_thought(text: str) -> str:
    if not text:
        return ""

    answer = extract_after_reasoning(text)
    return text if answer is None else answer


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# Match keywords case-insensitively, but require a standalone capital for the choice.
_LETTER = r"\(?([A-Z])\)?(?![A-Za-z0-9])"
_FILLER = r"(?:(?!(?:not|never|no|neither)\b)[a-z]+\s+)?"
# "Answer A is wrong" mentions an option. "The answer is A" and "I choose A"
# commit to one, and either can correct the other later in the response.
_ANSWER_PREFIX = r"(?i:answer(?=\s+is\b|\s*[:\-]|[ \t]*\n)|my choice|correct option)\b\s*(?i:is\b)?\s*[:\-]?\s*"
_CHOICE_PREFIX = r"(?i:I\s+(?:would\s+)?(?:choose|pick|select)\s+(?:(?:option|choice)\s+)?)"
_LETTER_PATTERNS = [
    r"\b(?i:final\s*(?:answer|option|choice))\b\s*(?i:is)?\s*[:\-]?\s*" + _FILLER + _LETTER,
    rf"\b(?:{_ANSWER_PREFIX}{_FILLER}|{_CHOICE_PREFIX})" + _LETTER,
    r"\b([A-Z])\)?\s+(?i:is\s+(?:the\s+)?(?:correct|best|right)\b)",
    r"\b(?i:option|choice)\s*(?i:is\b|:)\s*" + _LETTER,
    r"\b(?i:matches|matching|corresponds to|is|only)\s+(?i:option|choice)\s+" + _LETTER,
    r"^(?i:option|choice|answer)\s+" + _LETTER + r"(?=[.!]\s|\s+(?i:because|since)\b)",
    r"(?:[,:]\s*|\b(?i:therefore|thus|so)\s+)(?i:option|choice|answer)\s+" + _LETTER + r"[.!]?$",
]
_CHOICE = r"(?:(?i:option|choice)\s+)?" + _LETTER
_STANDALONE_CHOICE = _CHOICE + r"[.!]?"
_ANSWER_HEADING = r"(?i:(?:the\s+)?(?:final\s+)?answer\b(?:\s+is\b)?)\s*[:\-]?\s*"
_ANSWER_LINE = _ANSWER_HEADING + _STANDALONE_CHOICE
# Require a complete list. In "Answer: A, A = 1, B = 2" the assignments explain a single choice.
_LIST_SEPARATOR = r"(?:\s*[,/]\s*(?:(?i:or|and)\s+)?|\s+(?i:or|and|nor)\s+)"
_CHOICE_LIST = rf"(?:{_ANSWER_HEADING})?{_CHOICE}(?:{_LIST_SEPARATOR}{_CHOICE})+[.!]?"
# Read the label before stripping markup. A value can itself contain nested
# LaTeX or assignments such as \boxed{\text{D: A = 1, B = 2}}.
_BOXED_LABEL = r"(?:\${1,2}|\\\[)?\s*\\boxed\{(?:\\text\{)?\(?([A-Z])\)?:\s+\S.*\}"
_ALTERNATIVE = re.compile(r"(?:\s+(?i:or|and|nor)\s+|\s*/\s*)" + _CHOICE)
# An option label at the start of the answer, e.g. "C. 42 eV" or "(C) 42 eV" inside a box.
# The text after it must not be another option label, so "(A) (B) (C) (D)" is not a commitment.
_LEADING_LABEL = r"\s*\(?([A-Z])(?:[.:]|\))\s+(?!\(?[A-Z](?:[.:)\s]|$))\S.*"
# A letter that ends the answer, e.g. "I pick B", "Therefore, B." or a bare "(B)".
_TRAILING_LETTER = r"(?:^|[^\w(])\(?([A-Z])\)?[.!]?\s*$"
# Exclude lists, negations and incidental option mentions from the trailing-letter fallback.
_NOT_COMMITTED_TAIL = (
    r"(?:\b[A-Z]\)?\s*(?:[,./;]|\b(?i:or|and|nor)\b)?"
    r"|(?i:\b(?:not|never|no|neither|nor|option|choice|answer|except"
    r"|rule[ds]?\s+out|reject(?:ed|s)?|eliminate[ds]?|exclude[ds]?|not\s+(?:choose|pick|select))))\s*\(?$"
)


def _unwrap_markup(text: str) -> str:
    """Drop markdown emphasis, code ticks, math delimiters and LaTeX wrappers such as `\boxed{C}` or `\text{C}`, keeping their contents."""
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\\(?:boxed|text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", text)
    return re.sub(r"\\[()\[\]]|[*_`$]", "", text)


def _extract_letter_from_response(response: str, valid_letters: Iterable[str]) -> str | None:
    """
    Extract the single option letter the model committed to, or None if it did not commit.
    """
    if not response:
        return None

    visible = _strip_chain_of_thought(response)
    text = _unwrap_markup(visible).strip()
    valid_letters = {letter.upper() for letter in valid_letters}
    # A final line such as "The answer is: D" settles earlier prose like "Final answer: A thorough check ...".
    last_line = text.rsplit("\n", 1)[-1].strip()
    match = re.fullmatch(_STANDALONE_CHOICE, last_line) or re.fullmatch(_ANSWER_LINE, last_line)
    if match and match.group(1) in valid_letters:
        return match.group(1)
    if re.fullmatch(_CHOICE_LIST, last_line):
        return None

    final_line = visible.rstrip(" \t\r\n$").rsplit("\n", 1)[-1].strip()
    match = re.fullmatch(_BOXED_LABEL, final_line)
    if match and match.group(1) in valid_letters:
        return match.group(1)

    for pattern in _LETTER_PATTERNS:
        # A later explicit correction can supersede an earlier answer.
        selected = None
        for match in re.finditer(pattern, text):
            if match.group(1) in valid_letters and not _ALTERNATIVE.match(text, match.end()):
                selected = match.group(1)
        if selected:
            return selected

    match = re.search(_TRAILING_LETTER, last_line)
    if match and match.group(1) in valid_letters and not re.search(_NOT_COMMITTED_TAIL, last_line[: match.start(1)]):
        return match.group(1)

    # A single displayed choice may precede an explanation. Never take an
    # inline comparison or a list of boxes as an answer.
    if visible.count(r"\boxed{") == 1:
        line = next(line for line in visible.splitlines() if r"\boxed{" in line)
        choice = _unwrap_markup(line).strip()
        match = re.fullmatch(_STANDALONE_CHOICE, choice) or re.fullmatch(_LEADING_LABEL, choice)
        if match and match.group(1) in valid_letters:
            return match.group(1)

    # Only a single-line answer may be read by its leading label; a multi-line walkthrough that
    # opens with "A. Incorrect because ..." has not chosen A.
    match = re.fullmatch(_LEADING_LABEL, text) if "\n" not in text else None
    if match and match.group(1) in valid_letters:
        return match.group(1)

    return None


def _unique_choice_letter(response: str, choices: list, valid_letters: list[str]) -> str | None:
    """Return the letter of the only choice whose text appears in the response, if exactly one does."""
    # Match longer choices first and blank them out, so a choice nested inside the named one
    # ("2-butanol" inside "(R)-2-butanol") is not counted as a second, hedged option.
    remaining = f" {_normalize_text(_strip_chain_of_thought(response))} "
    targets = [
        (f" {_normalize_text(str(choice))} ", letter) for letter, choice in zip(valid_letters, choices, strict=False)
    ]
    matched = []
    for target, letter in sorted(targets, key=lambda item: len(item[0]), reverse=True):
        if target.strip() and target in remaining:
            matched.append(letter)
            remaining = remaining.replace(target, " | ")
    return matched[0] if len(matched) == 1 else None


def compute_gpqa_reward(response: str, label, metadata: dict | None = None) -> float:
    """Rule-based scorer for GPQA-style multiple-choice evaluation."""
    if response is None:
        return 0.0

    metadata = metadata or {}

    choices = metadata.get("choices")
    if isinstance(choices, dict):
        choices = list(choices.values())
    elif choices is not None:
        choices = list(choices)

    valid_letters = metadata.get("valid_letters")
    if valid_letters:
        valid_letters = [str(letter).upper() for letter in valid_letters]
    elif choices:
        valid_letters = list(string.ascii_uppercase[: len(choices)])
    else:
        valid_letters = DEFAULT_VALID_LETTERS

    correct_letter = metadata.get("correct_letter")
    if isinstance(correct_letter, str):
        correct_letter = correct_letter.strip().upper()
    else:
        correct_letter = None

    label_text = None
    if isinstance(label, str):
        label_text = label.strip()
        if len(label_text) == 1 and label_text.upper() in valid_letters and not correct_letter:
            correct_letter = label_text.upper()
    elif isinstance(label, (int, float)):
        idx = int(label)
        if 0 <= idx < len(valid_letters):
            correct_letter = valid_letters[idx]

    if not correct_letter and choices and label_text:
        normalized_label = _normalize_text(label_text)
        for idx, choice in enumerate(choices):
            if _normalize_text(str(choice)) == normalized_label:
                correct_letter = valid_letters[idx]
                metadata.setdefault("correct_answer", choice)
                break

    extracted_letter = _extract_letter_from_response(response, valid_letters)
    if extracted_letter and correct_letter:
        return 1.0 if extracted_letter == correct_letter else 0.0

    # Without a committed letter, credit the answer text only when it names exactly one option.
    # A response that lists several options is a hedge and scores 0.
    if correct_letter and choices:
        return 1.0 if _unique_choice_letter(response, choices, valid_letters) == correct_letter else 0.0

    # Option letters are never answer text: a substring test on them would credit any response
    # containing that character.
    candidate_answers = [str(metadata[key]) for key in ("correct_answer", "answer_text") if metadata.get(key)]
    if label_text and not correct_letter:
        candidate_answers.append(label_text)

    normalized_targets = {
        _normalize_text(text) for text in candidate_answers if text.strip().upper() not in valid_letters
    }
    normalized_response = f" {_normalize_text(_strip_chain_of_thought(response))} "
    for target in normalized_targets:
        if target and f" {target} " in normalized_response:
            return 1.0

    if extracted_letter and not correct_letter and label_text:
        return 1.0 if extracted_letter == label_text.strip().upper() else 0.0

    return 0.0
