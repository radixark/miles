"""Wrap each AIME25 problem in the answer-format instruction of the DAPO-Math-17K prompts.

DAPO-Math-17K ships every problem inside the instruction; AIME25 ships bare problems, while the
grader requires \\boxed{}.

    python examples/beam/answer_format.py aime-2025.jsonl aime-2025-answer-format.jsonl
"""

import json
import os
import sys
from pathlib import Path

PREFIX = (
    "Solve the following math problem step by step. The last line of your response should be of the "
    "form Answer: \\boxed{$Answer} where $Answer is the answer to the problem.\n\n"
)
SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'


def wrap(row: dict) -> dict:
    *history, last = row["prompt"]
    return {**row, "prompt": [*history, {**last, "content": PREFIX + last["content"] + SUFFIX}]}


def main(source: Path, destination: Path) -> None:
    rows = [json.loads(line) for line in source.read_text().splitlines() if line]
    # every node reads the file from shared storage: never a partial one
    partial = destination.with_name(destination.name + ".partial")
    partial.write_text("".join(json.dumps(wrap(row)) + "\n" for row in rows))
    os.replace(partial, destination)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
