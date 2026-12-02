import json

import pytest

from llmtrain.judge import aggregate, final_channel, judge_file, judge_rows, parse_verdict, question_of


def meta(id_, answer="是貝爾發明的。", group="A", qtype="fact", question="誰發明了電話？"):
    m = {"id": id_, "group": group, "doc_id": 1, "qtype": qtype, "answer": answer, "answer_short": "貝爾"}
    if question is not None:
        m["question"] = question
    return m


def test_question_comes_from_the_metadata_or_else_from_the_prompt():
    assert question_of(meta("t-0"), "") == "誰發明了電話？"
    prompt = "<bos><|turn>user\n標題：電話\n\n內文：\n…問題：…\n\n問題：誰發明了電話？<turn|>\n<|turn>model\n"
    assert question_of(meta("t-0", question=None), prompt) == "誰發明了電話？"
    assert question_of(meta("t-0", question=None), "user\n標題：電話\n\n問題：誰發明了電話？\nmodel\n") == "誰發明了電話？"
    with pytest.raises(ValueError):
        question_of(meta("t-0", question=None), "no question here")


@pytest.mark.parametrize("text, verdict", [
    ('{"verdict": "正確", "reason": "意思相同"}', "正確"),
    ('先想一下……\n{"verdict": "部分正確", "reason": "漏了年份"}', "部分正確"),
    ('{"verdict":"錯誤","reason":"年份不同"}', "錯誤"),
    ('{"verdict": "對", "reason": "x"}', "invalid"),
    ("沒有 JSON", "invalid"),
])
def test_parse_verdict(text, verdict):
    assert parse_verdict(text)["verdict"] == verdict


def test_final_channel_drops_the_reasoning():
    raw = "<|channel|>analysis<|message|>想一想<|end|><|start|>assistant<|channel|>final<|message|>{\"verdict\": \"正確\"}<|return|>"
    assert final_channel(raw) == '{"verdict": "正確"}'
    assert final_channel('{"verdict": "錯誤"}') == '{"verdict": "錯誤"}'


def test_judge_rows_sends_question_reference_and_answer_in_batches():
    seen = []

    def generate(chats):
        seen.append(chats)
        return ['{"verdict": "正確", "reason": "同"}'] * len(chats)

    samples = [{"prediction": f"答{i}", "prompt": "", "meta": meta(f"t-{i}")} for i in range(5)]
    rows = judge_rows(samples, generate, batch_size=2)

    assert [len(b) for b in seen] == [2, 2, 1]
    user = seen[0][0][1]["content"]
    assert "題目：誰發明了電話？" in user and "參考答案：是貝爾發明的。" in user and "待評回答：答0" in user
    assert [r["id"] for r in rows] == [f"t-{i}" for i in range(5)] and rows[0]["verdict"] == "正確"


def test_aggregate_scores_correct_one_partial_half_and_counts_unreadable_verdicts():
    rows = [
        {"group": "A", "qtype": "fact", "verdict": "正確"},
        {"group": "A", "qtype": "fact", "verdict": "部分正確"},
        {"group": "B", "qtype": "appearance", "verdict": "錯誤"},
        {"group": "B", "qtype": "appearance", "verdict": "invalid"},
    ]
    result = aggregate(rows)
    assert result["overall"]["judge_score"] == pytest.approx(1.5 / 3)  # invalid not averaged
    assert result["overall"]["correct_rate"] == pytest.approx(1 / 4) and result["overall"]["invalid"] == 1
    assert result["by_group"]["A"]["judge_score"] == pytest.approx(0.75)


def test_judge_file_writes_rows_and_metrics_next_to_the_predictions(tmp_path):
    run = tmp_path / "predict-x"
    run.mkdir()
    (run / "generated_predictions.jsonl").write_text(
        json.dumps({"id": "v-0", "prompt": "", "predict": "是貝爾。", "label": "…"}, ensure_ascii=False) + "\n", encoding="utf-8")
    meta_path = tmp_path / "mmqa_val.meta.jsonl"
    meta_path.write_text(json.dumps(meta("v-0"), ensure_ascii=False) + "\n", encoding="utf-8")

    result = judge_file(run / "generated_predictions.jsonl", meta_path, lambda chats: ['{"verdict": "正確", "reason": "同"}'])

    assert result["overall"]["judge_score"] == 1.0
    assert json.loads((run / "judge" / "judge_metrics.json").read_text(encoding="utf-8")) == result
    row = json.loads((run / "judge" / "judge_rows.jsonl").read_text(encoding="utf-8"))
    assert row["id"] == "v-0" and row["reason"] == "同"
