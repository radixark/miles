"""Turn a file of resolved questions into the prompt file the launcher trains on.

Each input line is a JSON object with ``id``, ``question``, ``resolution`` (how it resolves), ``as_of`` (the moment the
forecast is made, with a UTC offset) and ``outcome`` (1 for Yes, 0 for No).

Example:
    python examples/experimental/time_portal_forecasting/make_forecast_data.py \
        --questions examples/experimental/time_portal_forecasting/example_questions.jsonl \
        --out /root/datasets/forecasting/train.jsonl
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import typer

SYSTEM = (
    "You are a careful forecaster. It is now {now} (UTC). Your tools show the web as it is at this moment. Research "
    "the question, weigh the evidence and base rates, and give a calibrated probability. You may use betting or "
    "prediction-market odds as evidence, but they are not always accurate: do your own research, and move away from the "
    "odds when it gives you a reason to. You are scored with the Brier score, so a confident wrong answer costs the "
    "most. Use about 3 to 8 tool calls. Finish with a short justification and a last line of exactly this form: "
    '"Probability: N%", where N is the chance of Yes.'
)
USER = "Question: {question}\n\nHow it resolves: {resolution}\n\nWhat is the probability that this resolves Yes?"


def to_row(question: dict[str, Any]) -> dict[str, Any]:
    as_of = datetime.fromisoformat(question["as_of"])
    if as_of.tzinfo is None:
        raise ValueError(f"question {question['id']}: as_of {question['as_of']!r} has no UTC offset")
    if question["outcome"] not in (0, 1):
        raise ValueError(f"question {question['id']}: outcome must be 0 or 1, got {question['outcome']!r}")
    as_of = as_of.astimezone(timezone.utc)
    user = USER.format(question=question["question"], resolution=question["resolution"])
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM.format(now=as_of.strftime("%Y-%m-%d %H:%M"))},
            {"role": "user", "content": user},
        ],
        "label": str(int(question["outcome"])),
        # the agent function receives this metadata, so the outcome stays out of it
        "metadata": {"question_id": question["id"], "as_of": as_of.strftime("%Y-%m-%dT%H:%M:%SZ")},
    }


def main(
    questions: Annotated[Path, typer.Option(help="JSONL file of resolved questions")],
    out: Annotated[Path, typer.Option(help="prompt file to write")],
) -> None:
    rows = [to_row(json.loads(line)) for line in questions.read_text().split("\n") if line.strip()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"wrote {len(rows)} questions to {out}")


if __name__ == "__main__":
    typer.run(main)
