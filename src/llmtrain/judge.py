"""LLM judge, not wired in yet: does each answer mean the same as the reference answer?

The rubric (SYSTEM), the request (messages), the parsing of the verdict and the rates are here;
the model that answers is not. Training and sweep keep every generated_predictions.jsonl, and
judge_file(predictions, meta, generate) scores one of them once a judge API is chosen: `generate`
takes a batch of chat-message lists and returns the judge's text for each.

For every predictions file, judge_file writes judge/judge_rows.jsonl (each question's verdict and
reason) and judge/judge_metrics.json (rates overall, per group and per qtype) next to it.

The judge reads only text: the question, the reference answer and the model's answer. It sees no
images and no source document, so it checks agreement with the reference, not the truth.

A local judge (openai/gpt-oss-20b, ~42 GB of GPU memory) was dropped on 2026-12-09 as too costly.
"""

import json
import re
from pathlib import Path
from typing import Callable, Sequence

from llmtrain.scoring import _join_on_id, _read_jsonl

VERDICTS = {"正確": 1.0, "部分正確": 0.5, "錯誤": 0.0}

SYSTEM = """你是嚴格、公正的評分員。根據「題目」和「參考答案」，判斷「待評回答」是否答對。只比較意思，不管用詞、長短、語氣、格式或繁簡字。

判定標準：
- 正確：涵蓋參考答案的關鍵資訊，而且沒有和參考答案矛盾的內容。
- 部分正確：有一部分關鍵資訊正確，但漏掉重要資訊，或含有和參考答案矛盾的內容。
- 錯誤：關鍵資訊錯誤、和參考答案矛盾，或答非所問。

拒答的處理：
- 參考答案表示資料中沒有答案時，待評回答也表示無法回答才算正確；待評回答自行給出答案，算錯誤。
- 參考答案有答案，待評回答卻表示資料中沒有答案，算錯誤。

待評回答多出參考答案沒提到的細節，只要不和參考答案矛盾，就不扣分。

只輸出一行 JSON，不要輸出其他文字：{"verdict": "正確" 或 "部分正確" 或 "錯誤", "reason": "一句話的理由"}"""

# A batch of chat-message lists -> one generated text (the model's final answer) each.
Generator = Callable[[Sequence[list[dict]]], Sequence[str]]


def question_of(meta: dict, prompt: str) -> str:
    """The question text: from the metadata, or (data prepared before 2026-12-02) from the prompt,
    whose user turn ends with 「問題：<question>」."""
    if meta.get("question"):
        return meta["question"]
    if "問題：" not in prompt:
        raise ValueError(f"{meta.get('id')}: no question in the metadata or the prompt")
    tail = prompt.rsplit("問題：", 1)[1].split("<turn|>")[0]
    return re.sub(r"\s*model\s*$", "", tail).strip()  # without special tokens the model turn is bare "model"


def messages(question: str, reference: str, answer: str) -> list[dict]:
    user = f"題目：{question}\n\n參考答案：{reference}\n\n待評回答：{answer}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict:
    """{"verdict", "reason"} from the judge's output; verdict "invalid" if it cannot be read."""
    for candidate in reversed(re.findall(r"\{.*?\}", text, re.S)):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if obj.get("verdict") in VERDICTS:
            return {"verdict": obj["verdict"], "reason": str(obj.get("reason", ""))}
    return {"verdict": "invalid", "reason": ""}


def judge_rows(samples: list[dict], generate: Generator, batch_size: int = 16) -> list[dict]:
    """samples: [{"prediction", "prompt", "meta"}] -> one verdict row per sample, in order."""
    rows = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        chats = [messages(question_of(s["meta"], s.get("prompt", "")), s["meta"]["answer"], s["prediction"]) for s in batch]
        for s, raw in zip(batch, generate(chats)):
            meta = s["meta"]
            rows.append({"id": meta["id"], "group": meta["group"], "qtype": meta["qtype"],
                         **parse_verdict(raw), "raw": raw})
    return rows


def _rates(rows: list[dict]) -> dict:
    n = len(rows)
    counts = {v: sum(r["verdict"] == v for r in rows) for v in [*VERDICTS, "invalid"]}
    valid = n - counts["invalid"]
    return {
        "n": n,
        # 正確 1, 部分正確 0.5, 錯誤 0, averaged over the readable verdicts
        "judge_score": sum(VERDICTS[r["verdict"]] for r in rows if r["verdict"] in VERDICTS) / valid if valid else None,
        "correct_rate": counts["正確"] / n if n else None,
        "partial_rate": counts["部分正確"] / n if n else None,
        "wrong_rate": counts["錯誤"] / n if n else None,
        "invalid": counts["invalid"],
    }


def aggregate(rows: list[dict]) -> dict:
    by = lambda key: {v: _rates([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}  # noqa: E731
    return {"overall": _rates(rows), "by_group": by("group"), "by_qtype": by("qtype")}


def judge_file(predictions: Path, meta: Path, generate: Generator, batch_size: int = 16) -> dict:
    preds = _read_jsonl(predictions)
    metas = _read_jsonl(meta)
    if len(preds) < len(metas):  # a max_samples run predicted only the first rows
        metas = metas[:len(preds)]
    joined = _join_on_id(preds, metas)
    prompts = {p["id"]: p.get("prompt", "") for p in preds}
    samples = [{**s, "prompt": prompts[s["meta"]["id"]]} for s in joined]
    rows = judge_rows(samples, generate, batch_size)
    out_dir = Path(predictions).parent / "judge"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "judge_rows.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = aggregate(rows)
    (out_dir / "judge_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
