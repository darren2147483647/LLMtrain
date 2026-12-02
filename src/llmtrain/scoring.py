"""Score model answers against the QA references.

Each metric is reported on its own, never folded into a combined score, so a strength in one
cannot hide a weakness in another:

- char_f1: character overlap, order ignored; also penalises Simplified-Chinese answers.
- bleu_4, rouge_1 / rouge_2 / rouge_l: n-gram overlap, which rewards word order. BLEU on
  characters, as LLaMA-Factory computes it (on 0-1 instead of its 0-100, so it can be checked
  against predict_results.json). ROUGE on jieba words, segmented with jieba's dictionary for
  Traditional Chinese (dict.txt.big, downloaded once) instead of LLaMA-Factory's default one.
- semantic_similarity: cosine of sentence embeddings, the only metric that credits paraphrases.
  It barely notices a wrong number or a negation, so read it next to the others.
- tfidf_cosine: cosine of character TF-IDF vectors, for reference only. Its IDF comes from the
  training split's reference answers, so it is the same whichever split is scored. It discounts
  characters common in the answers, which in this data include 「有」「沒」 and the refusal
  phrase 「沒有提到」 (see WORKLOG 2026-12-02), so it under-weights exactly those mistakes.
- answer_short_recall, refusal_rate_unanswerable, false_refusal_rate_answerable.

The embedding model is passed in as `embed` (llmtrain.semantic loads the real one); without it
semantic_similarity is None and nothing here needs a GPU. Likewise `idf` (from idf_weights);
without it tfidf_cosine is None.

Usage:

    python -m llmtrain.scoring --predictions <run>/generated_predictions.jsonl
        --meta data/mmqa/mmqa_test.meta.jsonl --out <run>/metrics.json [--no-semantic]
"""

import argparse
import functools
import json
import logging
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

# Maps a batch of texts to one embedding vector each.
Embedder = Callable[[Sequence[str]], Sequence[Sequence[float]]]
# Maps a character to its IDF weight.
Idf = Callable[[str], float]

# The split whose reference answers define the IDF weights; prepare() writes it next to the others.
IDF_CORPUS_FILE = "mmqa_train.meta.jsonl"

NGRAM_METRICS = ("bleu_4", "rouge_1", "rouge_2", "rouge_l")

# A refusal opens by saying the material lacks the answer. Every unanswerable reference answer
# in the training data opens this way (「提供的資料沒有提到……」 for A / AB, 「提供的圖片沒有拍到……」
# for B), and no answerable one does; matching only the opening keeps answers that merely
# contain 「沒有」, or partial answers like 「資料沒有明確說明…，但…」, from counting. Common model
# paraphrases (「根據提供的資料，沒有提到…」, 「無法從圖片判斷…」, 「看不出…」) are accepted too.
_SOURCE = r"(資料|圖片|照片|影像|文件|內容)"
REFUSAL_OPENING = re.compile(
    # optional lead-in: 「提供的資料中」「根據提供的資料，」「從圖片來看，」…
    rf"^\s*((根據|依據|從)?(提供的)?{_SOURCE}(中|裡|上|來看)?[，,、]?\s*)?"
    # then the refusal itself: 「(並)沒有/未 提到…」, 「無法(從…)看出/判斷…」 or 「看不出」
    rf"((並)?(沒有|未)(提到|提及|拍到|顯示|記載|包含)"
    rf"|無法(從(提供的)?{_SOURCE}(中|裡|上)?)?(看出|判斷|得知|確定|確認|回答|辨識)"
    rf"|看不出)"
)


def _normalize(text: str) -> str:
    """Lower-case and drop whitespace and punctuation, so only content characters count."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).lower()
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def char_f1(prediction: str, reference: str) -> float:
    pred, ref = Counter(_normalize(prediction)), Counter(_normalize(reference))
    overlap = sum((pred & ref).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / sum(pred.values()), overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def answer_short_recall(prediction: str, answer_short: str) -> float:
    """Share of answer_short's characters that the prediction contains.

    answer_short is a key-point summary, often reworded (only ~47% of reference answers contain
    it verbatim), so substring matching would mark correct answers wrong. On the QA data the
    reference answers score ~0.98 and another question's answer ~0.2.
    """
    short, pred = Counter(_normalize(answer_short)), Counter(_normalize(prediction))
    return sum((short & pred).values()) / sum(short.values())


def is_refusal(prediction: str) -> bool:
    return bool(REFUSAL_OPENING.search(prediction))


# jieba's own dictionary for Traditional Chinese ("支持繁体分词更好的词典文件", its README); pip's jieba
# ships only the default, Simplified-based dict.txt. Pinned to a commit and checked by hash.
JIEBA_DICT_URL = "https://raw.githubusercontent.com/fxsjy/jieba/67fa2e36e72f69d9134b8a1037b83fbb070b9775/extra_dict/dict.txt.big"
JIEBA_DICT_SHA256 = "b16011275c42955ccd81fc1adecc93a59dbb7926af69d93fc95d4943d40f6aad"
JIEBA_DICT_PATH = Path.home() / ".cache" / "llmtrain" / "jieba-dict.txt.big"


def _fetch_jieba_dict(path: Path = JIEBA_DICT_PATH) -> Path:
    """The Traditional-Chinese jieba dictionary, downloaded once and verified by hash."""
    import hashlib
    import urllib.request

    if not path.is_file():
        data = urllib.request.urlopen(JIEBA_DICT_URL, timeout=120).read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != JIEBA_DICT_SHA256:
            raise RuntimeError(f"{JIEBA_DICT_URL} has sha256 {digest}, expected {JIEBA_DICT_SHA256}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


@functools.lru_cache(maxsize=1)
def _segmenter():
    """A jieba tokenizer on the Traditional-Chinese dictionary, separate from jieba's global one."""
    import jieba

    jieba.setLogLevel(logging.WARNING)
    return jieba.Tokenizer(dictionary=str(_fetch_jieba_dict()))


def ngram_scores(prediction: str, reference: str) -> dict:
    """BLEU-4 and ROUGE-1/2/L F on 0-1. BLEU is computed as LLaMA-Factory's ComputeSimilarity
    computes it; ROUGE segments with jieba's Traditional-Chinese dictionary (dict.txt.big),
    where LLaMA-Factory uses jieba's default one, so only BLEU still matches its numbers."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    from rouge_chinese import Rouge

    segment = _segmenter().cut
    hypothesis, ref_words = list(segment(prediction)), list(segment(reference))
    if not " ".join(hypothesis).split() or not " ".join(ref_words).split():
        rouge = {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    else:
        try:
            scores = Rouge().get_scores(" ".join(hypothesis), " ".join(ref_words))[0]
            rouge = {k: v["f"] for k, v in scores.items()}
        except ValueError:  # rouge-chinese rejects text that is only punctuation
            rouge = {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    bleu = sentence_bleu([list(reference)], list(prediction), smoothing_function=SmoothingFunction().method3) if prediction else 0.0
    return {"bleu_4": bleu, "rouge_1": rouge["rouge-1"], "rouge_2": rouge["rouge-2"], "rouge_l": rouge["rouge-l"]}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def idf_weights(documents: Sequence[str]) -> Idf:
    """Smoothed character IDF over the documents, as scikit-learn's default computes it:
    ln((1 + N) / (1 + df)) + 1, where df counts the documents containing the character. A
    character no document contains gets the highest weight, ln(1 + N) + 1."""
    df = Counter(ch for doc in documents for ch in set(_normalize(doc)))
    n = len(documents)
    return lambda ch: math.log((1 + n) / (1 + df[ch])) + 1


def tfidf_cosine(prediction: str, reference: str, idf: Idf) -> float:
    pred, ref = Counter(_normalize(prediction)), Counter(_normalize(reference))
    chars = sorted(set(pred) | set(ref))
    return _cosine([pred[c] * idf(c) for c in chars], [ref[c] * idf(c) for c in chars])


def _mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def row_scores(samples: list[dict], embed: Embedder | None = None, idf: Idf | None = None) -> list[dict]:
    """Every metric for every sample; None where a metric does not apply to that row."""
    rows = []
    for s in samples:
        prediction, meta = s["prediction"], s["meta"]
        rows.append({
            "char_f1": char_f1(prediction, meta["answer"]),
            **ngram_scores(prediction, meta["answer"]),
            "tfidf_cosine": tfidf_cosine(prediction, meta["answer"], idf) if idf is not None else None,
            "semantic_similarity": None,
            "answer_short_recall": (
                answer_short_recall(prediction, meta["answer_short"]) if _normalize(meta["answer_short"]) else None
            ),
            "refusal": is_refusal(prediction),
            "prediction_chars": len(_normalize(prediction)),
        })
    if embed is not None and samples:
        vectors = embed([s["prediction"] for s in samples] + [s["meta"]["answer"] for s in samples])
        for i, row in enumerate(rows):
            row["semantic_similarity"] = _cosine(vectors[i], vectors[len(samples) + i])
    return rows


def score(samples: list[dict], embed: Embedder | None = None, idf: Idf | None = None) -> dict:
    """samples: [{"prediction": str, "meta": <line of a .meta.jsonl file>}]

    Returns metrics overall, per group (A / B / AB) and per qtype.
    """
    return _aggregate(samples, row_scores(samples, embed, idf))


def _aggregate(samples: list[dict], rows: list[dict]) -> dict:
    pairs = list(zip(samples, rows))
    return {
        "overall": _metrics(pairs),
        "by_group": _metrics_by(pairs, "group"),
        "by_qtype": _metrics_by(pairs, "qtype"),
    }


def _metrics_by(pairs: list[tuple], key: str) -> dict:
    buckets = {}
    for sample, row in pairs:
        buckets.setdefault(sample["meta"][key], []).append((sample, row))
    return {value: _metrics(bucket) for value, bucket in sorted(buckets.items())}


def _metrics(pairs: list[tuple]) -> dict:
    rows = [row for _, row in pairs]
    unanswerable = [row for sample, row in pairs if sample["meta"]["qtype"] == "unanswerable"]
    answerable = [row for sample, row in pairs if sample["meta"]["qtype"] != "unanswerable"]
    present = lambda name: [r[name] for r in rows if r[name] is not None]  # noqa: E731
    return {
        "n": len(rows),
        "char_f1": _mean(present("char_f1")),
        **{name: _mean(present(name)) for name in NGRAM_METRICS},
        "tfidf_cosine": _mean(present("tfidf_cosine")),
        "semantic_similarity": _mean(present("semantic_similarity")),
        "answer_short_recall": _mean(present("answer_short_recall")),
        "refusal_rate_unanswerable": _mean([r["refusal"] for r in unanswerable]),
        "false_refusal_rate_answerable": _mean([r["refusal"] for r in answerable]),
        "mean_prediction_chars": _mean(present("prediction_chars")),
    }


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


ROW_SCORES_FILE = "row_scores.jsonl"


def _join_on_id(predictions: list[dict], metas: list[dict]) -> list[dict]:
    """Pair each prediction with the metadata row of the same id, in metadata order.

    Raises unless the predictions cover exactly the given metadata rows, each once: a missing
    id means LLaMA-Factory dropped an example, and a prediction without an id comes from a
    dataset prepared before ids existed (re-run llmtrain.prepare)."""
    by_id = {}
    for p in predictions:
        if p.get("id") is None:
            raise ValueError("a prediction has no id; re-run llmtrain.prepare and predict again")
        if p["id"] in by_id:
            raise ValueError(f"id {p['id']} is predicted twice")
        by_id[p["id"]] = p
    expected = [m["id"] for m in metas]
    missing = [i for i in expected if i not in by_id]
    unknown = sorted(set(by_id) - set(expected))
    if missing or unknown:
        raise ValueError(
            f"predictions and metadata differ: {len(missing)} ids not predicted (first: {missing[:5]}), "
            f"{len(unknown)} predicted ids not in the metadata (first: {unknown[:5]})"
        )
    return [{"prediction": by_id[m["id"]]["predict"], "meta": m} for m in metas]


def evaluate_files(
    predictions_path: Path, meta_path: Path, out_path: Path, *, embed: Embedder | None = None, limit: int | None = None
) -> dict:
    """Score LLaMA-Factory's generated_predictions.jsonl against a .meta.jsonl and write the
    metrics as JSON, plus every row's scores to row_scores.jsonl next to it (for finding, say,
    answers with high semantic similarity but low char_f1). Predictions and metadata are
    joined on "id". limit: the run's max_samples, if any — LLaMA-Factory then predicted only
    the first `limit` rows, so only those metadata rows are expected. tfidf_cosine takes its
    IDF from the training split's answers (IDF_CORPUS_FILE next to meta_path) and is None if
    that file is missing."""
    metas = _read_jsonl(meta_path)
    if limit is not None:
        metas = metas[:limit]
    samples = _join_on_id(_read_jsonl(predictions_path), metas)
    corpus = Path(meta_path).with_name(IDF_CORPUS_FILE)
    idf = idf_weights([m["answer"] for m in _read_jsonl(corpus)]) if corpus.is_file() else None
    if idf is None:
        print(f"warning: tfidf_cosine skipped, {corpus} not found", flush=True)
    rows = row_scores(samples, embed, idf)
    result = _aggregate(samples, rows)
    out_path = Path(out_path)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(out_path.with_name(ROW_SCORES_FILE), "w", encoding="utf-8") as f:
        for sample, row in zip(samples, rows):
            meta = sample["meta"]
            line = {"id": meta["id"], "group": meta["group"], "qtype": meta["qtype"], **row,
                    "prediction": sample["prediction"], "answer": meta["answer"]}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score generated_predictions.jsonl against .meta.jsonl")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-semantic", action="store_true",
                        help="skip semantic_similarity (it loads an embedding model, best on a GPU node)")
    parser.add_argument("--limit", type=int, help="the prediction run's max_samples, if it set one")
    args = parser.parse_args(argv)
    embed = None
    if not args.no_semantic:
        from llmtrain.semantic import load_embedder
        embed = load_embedder()
    result = evaluate_files(args.predictions, args.meta, args.out, embed=embed, limit=args.limit)
    for name, metrics in [("overall", result["overall"]), *result["by_group"].items()]:
        print(f"{name}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
    print(f"see {args.out} for per-qtype metrics")


if __name__ == "__main__":
    main()
