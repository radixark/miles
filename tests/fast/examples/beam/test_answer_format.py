"""AIME25 eval prompts must carry the instruction the DAPO-Math-17K training prompts carry."""

import json

from examples.beam import answer_format


def test_eval_prompts_carry_the_training_answer_format(tmp_path):
    source, destination = tmp_path / "aime-2025.jsonl", tmp_path / "aime-2025-answer-format.jsonl"
    problem = {"prompt": [{"role": "user", "content": "Find x."}], "label": "7"}
    source.write_text(json.dumps(problem) + "\n")
    answer_format.main(source, destination)
    (row,) = [json.loads(line) for line in destination.read_text().splitlines()]
    assert row["label"] == "7"
    assert row["prompt"][-1]["content"] == answer_format.PREFIX + "Find x." + answer_format.SUFFIX
    assert "\\boxed{$Answer}" in answer_format.PREFIX
    assert sorted(path.name for path in tmp_path.iterdir()) == [destination.name, source.name]
