import json

import pytest

from llmtrain.scoring import evaluate_files, idf_weights, is_refusal, score, tfidf_cosine


def sample(prediction, answer="是貝爾發明的。", answer_short="貝爾", qtype="fact", group="A"):
    """One prediction paired with the metadata line prepare() writes for it."""
    return {
        "prediction": prediction,
        "meta": {"group": group, "doc_id": 1, "qtype": qtype, "answer": answer, "answer_short": answer_short},
    }


def test_char_f1_compares_characters_ignoring_punctuation_and_spaces():
    # 是貝爾 vs 是貝爾發明的: precision 3/3, recall 3/6 -> F1 = 2/3
    assert score([sample("是貝爾。")])["overall"]["char_f1"] == pytest.approx(2 / 3)
    assert score([sample(" 是貝爾 發明的！")])["overall"]["char_f1"] == pytest.approx(1.0)
    assert score([sample("不知道")])["overall"]["char_f1"] == 0.0


def test_answer_short_recall_is_the_share_of_its_characters_in_the_prediction():
    # answer_short is a key-point summary, often reworded and not a substring of the answer,
    # so we measure how many of its characters the prediction covers.
    samples = [
        sample("他在 1901 年加入。", answer_short="1901年"),  # 5/5, spacing ignored
        sample("他在1904年加入。", answer_short="1901年"),  # 1,9,0,年 of 1,9,0,1,年 -> 4/5
        sample("提供的資料沒有提到。", answer_short="", qtype="unanswerable"),  # not counted
    ]
    assert score(samples)["overall"]["answer_short_recall"] == pytest.approx((1.0 + 0.8) / 2)


def test_answer_short_recall_is_none_when_no_row_has_a_short_answer():
    assert score([sample("x", answer_short="")])["overall"]["answer_short_recall"] is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("提供的資料沒有提到柯氏豬籠草的花色。", True),  # group A / AB wording
        ("提供的圖片沒有拍到吉他手T恤的背面，無法看出背面是否有圖案。", True),  # group B wording
        ("資料中並未提及他的球桿品牌。", True),  # plausible model paraphrases from here on
        ("根據提供的資料，沒有提到他的球桿品牌。", True),
        ("根據圖片，無法看出背面是否有圖案。", True),
        ("無法從圖片判斷它的顏色。", True),
        ("圖片中看不出他穿什麼鞋。", True),
        ("沒有儀表進近程序的機場在霧中難以降落。", False),  # an answer that opens with 「沒有」
        ("高雪維爾高原機場的跑道沒有儀表進近程序。", False),  # "沒有" inside a real answer
        ("資料沒有明確說明年數，但可以知道是 2002 年之後。", False),  # partial answer, not a refusal
    ],
)
def test_refusal_is_judged_from_the_opening_phrase(text, expected):
    assert is_refusal(text) is expected


def test_refusal_rates_on_unanswerable_and_answerable_questions():
    samples = [
        sample("提供的資料沒有提到。", qtype="unanswerable", answer_short=""),  # correct refusal
        sample("是貝爾。", qtype="unanswerable", answer_short=""),  # made-up answer
        sample("提供的資料沒有提到。"),  # wrong refusal of an answerable question
        sample("是貝爾。"),
        sample("貝爾發明的。"),
        sample("是貝爾發明的。"),
    ]
    overall = score(samples)["overall"]
    assert overall["refusal_rate_unanswerable"] == pytest.approx(1 / 2)
    assert overall["false_refusal_rate_answerable"] == pytest.approx(1 / 4)


def test_metrics_are_broken_down_by_group_and_qtype():
    samples = [
        sample("是貝爾發明的。", group="A", qtype="fact"),
        sample("不知道", group="B", qtype="appearance"),
        sample("提供的圖片沒有拍到。", group="B", qtype="unanswerable", answer_short=""),
    ]
    result = score(samples)

    assert result["by_group"]["A"]["n"] == 1 and result["by_group"]["A"]["char_f1"] == pytest.approx(1.0)
    assert result["by_group"]["B"]["n"] == 2
    assert result["by_group"]["B"]["refusal_rate_unanswerable"] == pytest.approx(1.0)
    assert set(result["by_qtype"]) == {"fact", "appearance", "unanswerable"}
    assert result["by_qtype"]["appearance"]["char_f1"] == 0.0
    assert result["overall"]["n"] == 3


def test_bleu_and_rouge_reward_word_order_that_char_f1_ignores():
    same, shuffled = score([sample("是貝爾發明的。")])["overall"], score([sample("發明的是貝爾。")])["overall"]

    assert shuffled["char_f1"] == pytest.approx(1.0)  # same characters, so F1 cannot tell
    for metric in ("bleu_4", "rouge_1", "rouge_2", "rouge_l"):
        assert same[metric] == pytest.approx(1.0)
    assert shuffled["bleu_4"] < 0.9 and shuffled["rouge_2"] < 0.9 and shuffled["rouge_l"] < 0.9


def test_bleu_and_rouge_keep_traditional_characters():
    text = "提供的資料沒有提到柯氏豬籠草的花色。"
    overall = score([sample(text, answer=text)])["overall"]
    assert overall["rouge_1"] == pytest.approx(1.0) and overall["bleu_4"] == pytest.approx(1.0)


def test_bleu_and_rouge_score_an_empty_or_punctuation_only_prediction_near_zero():
    empty, stop = score([sample("")])["overall"], score([sample("。")])["overall"]
    assert empty["bleu_4"] == 0.0 and empty["rouge_1"] == 0.0 and empty["rouge_l"] == 0.0
    # As in LLaMA-Factory, punctuation counts: the matching 「。」 earns BLEU a smoothed sliver and
    # is one of ROUGE's five reference words (jieba: 是 / 貝爾 / 發明 / 的 / 。): R 1/5, P 1 -> F 1/3.
    assert stop["bleu_4"] < 0.01 and 0.0 < stop["rouge_1"] < 0.5 and stop["rouge_2"] == 0.0


def test_rouge_segments_with_the_scoring_segmenter(monkeypatch):
    import llmtrain.scoring as scoring

    class Segmenter:
        def __init__(self):
            self.texts = []

        def cut(self, text):
            self.texts.append(text)
            return list(text)

    segmenter = Segmenter()
    monkeypatch.setattr(scoring, "_segmenter", lambda: segmenter)
    scoring.ngram_scores("是貝爾。", "是貝爾發明的。")
    assert segmenter.texts == ["是貝爾。", "是貝爾發明的。"]


def test_jieba_dictionary_is_downloaded_once_and_checked_by_hash(tmp_path, monkeypatch):
    import hashlib

    import llmtrain.scoring as scoring

    data = "現在 3 t\n".encode("utf-8")
    calls = []

    class Response:
        def read(self):
            return data

    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: calls.append(url) or Response())
    monkeypatch.setattr(scoring, "JIEBA_DICT_SHA256", hashlib.sha256(data).hexdigest())
    path = tmp_path / "cache" / "dict.txt.big"

    assert scoring._fetch_jieba_dict(path).read_bytes() == data
    scoring._fetch_jieba_dict(path)
    assert calls == [scoring.JIEBA_DICT_URL]  # the second call reads the cached file


def test_jieba_dictionary_with_the_wrong_hash_is_refused(tmp_path, monkeypatch):
    import llmtrain.scoring as scoring

    class Response:
        def read(self):
            return b"tampered"

    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: Response())
    path = tmp_path / "dict.txt.big"
    with pytest.raises(RuntimeError, match="expected"):
        scoring._fetch_jieba_dict(path)
    assert not path.exists()


class FakeEmbedder:
    """Maps each known text to a fixed vector and records how it was called."""

    def __init__(self, vectors):
        self.vectors, self.calls = vectors, []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [self.vectors[t] for t in texts]


def test_semantic_similarity_is_the_mean_cosine_of_prediction_and_reference_embeddings():
    embed = FakeEmbedder({
        "是貝爾發明的。": [1.0, 0.0],
        "發明者為貝爾。": [3.0, 4.0],  # cosine with the reference: 3/5
        "不知道": [0.0, 2.0],  # orthogonal: 0
    })
    result = score([sample("發明者為貝爾。"), sample("不知道", group="B")], embed=embed)

    assert result["overall"]["semantic_similarity"] == pytest.approx(0.3)
    assert result["by_group"]["A"]["semantic_similarity"] == pytest.approx(0.6)
    assert len(embed.calls) == 1  # one batched call for all predictions and references


def test_semantic_similarity_is_none_without_an_embedder():
    assert score([sample("是貝爾。")])["overall"]["semantic_similarity"] is None


def test_tfidf_cosine_forgives_a_missing_common_character_more_than_a_rare_one():
    # 有 is in 9 of 10 corpus answers, 電 and 話 in one: idf ≈ 1.10 vs ≈ 2.70.
    idf = idf_weights(["是有"] * 9 + ["電話"])
    drop_common = score([sample("電話", answer="有電話")], idf=idf)["overall"]
    drop_rare = score([sample("有電", answer="有電話")], idf=idf)["overall"]

    assert drop_common["char_f1"] == pytest.approx(drop_rare["char_f1"])  # char_f1 cannot tell them apart
    assert drop_common["tfidf_cosine"] == pytest.approx(0.961, abs=1e-3)
    assert drop_rare["tfidf_cosine"] == pytest.approx(0.733, abs=1e-3)


def test_tfidf_cosine_is_one_for_the_same_characters_and_zero_for_none_shared():
    idf = idf_weights(["是貝爾發明的", "電話"])
    assert tfidf_cosine(" 是貝爾，發明的！", "是貝爾發明的。", idf) == pytest.approx(1.0)
    assert tfidf_cosine("電話", "是貝爾發明的。", idf) == 0.0
    assert tfidf_cosine("", "是貝爾發明的。", idf) == 0.0


def test_tfidf_cosine_is_none_without_idf_weights():
    assert score([sample("是貝爾。")])["overall"]["tfidf_cosine"] is None


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def meta_line(id_, answer, qtype="fact", group="A", answer_short="短"):
    return {"id": id_, "group": group, "doc_id": 1, "qtype": qtype, "answer": answer, "answer_short": answer_short}


def pred_line(id_, predict):
    # generated_predictions.jsonl as the vendored SFT trainer writes it: id / prompt / predict / label.
    return {"id": id_, "prompt": "...", "predict": predict, "label": "..."}


def evaluate(tmp_path, preds, metas, **kwargs):
    write_jsonl(tmp_path / "pred.jsonl", preds)
    write_jsonl(tmp_path / "meta.jsonl", metas)
    return evaluate_files(tmp_path / "pred.jsonl", tmp_path / "meta.jsonl", tmp_path / "metrics.json", **kwargs)


def test_evaluate_files_scores_llamafactory_predictions_against_meta(tmp_path):
    result = evaluate(
        tmp_path,
        [pred_line("t-0", "答案是短。"), pred_line("t-1", "提供的資料沒有提到。")],
        [meta_line("t-0", "答案是短。"), meta_line("t-1", "提供的資料沒有提到。", qtype="unanswerable", answer_short="")],
    )

    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8")) == result
    assert result["overall"]["char_f1"] == pytest.approx(1.0)
    assert result["overall"]["refusal_rate_unanswerable"] == 1.0


def test_evaluate_files_writes_every_metric_per_row_for_inspection(tmp_path):
    embed = FakeEmbedder({"答案是短。": [1.0, 0.0], "不知道": [0.0, 1.0], "答案是長。": [1.0, 0.0]})
    evaluate(
        tmp_path,
        [pred_line("t-0", "答案是短。"), pred_line("t-1", "不知道")],
        [meta_line("t-0", "答案是短。"), meta_line("t-1", "答案是長。", group="B")],
        embed=embed,
    )

    rows = [json.loads(line) for line in (tmp_path / "row_scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["t-0", "t-1"]
    assert rows[1]["group"] == "B" and rows[1]["prediction"] == "不知道" and rows[1]["answer"] == "答案是長。"
    assert rows[0]["char_f1"] == pytest.approx(1.0) and rows[0]["semantic_similarity"] == pytest.approx(1.0)
    assert rows[1]["semantic_similarity"] == pytest.approx(0.0)
    assert {"bleu_4", "rouge_1", "rouge_2", "rouge_l", "answer_short_recall", "refusal"} <= set(rows[0])


def test_evaluate_files_takes_tfidf_weights_from_the_training_split_next_to_the_meta(tmp_path):
    train_answers = ["是有", "是有", "電話"]
    write_jsonl(tmp_path / "mmqa_train.meta.jsonl", [meta_line(f"train-{i}", a) for i, a in enumerate(train_answers)])
    result = evaluate(tmp_path, [pred_line("t-0", "電話")], [meta_line("t-0", "有電話")])

    expected = tfidf_cosine("電話", "有電話", idf_weights(train_answers))  # not the scored split's IDF
    assert result["overall"]["tfidf_cosine"] == pytest.approx(expected)
    rows = [json.loads(line) for line in (tmp_path / "row_scores.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["tfidf_cosine"] == pytest.approx(expected)


def test_evaluate_files_skips_tfidf_without_the_training_split(tmp_path):
    result = evaluate(tmp_path, [pred_line("t-0", "a")], [meta_line("t-0", "a")])
    assert result["overall"]["tfidf_cosine"] is None and result["overall"]["char_f1"] == pytest.approx(1.0)


def test_mean_prediction_chars_shows_how_long_the_answers_are():
    overall = score([sample("是貝爾。"), sample("是貝爾發明的電話。")])["overall"]
    assert overall["mean_prediction_chars"] == pytest.approx((3 + 8) / 2)  # punctuation not counted


def test_evaluate_files_matches_predictions_by_id_not_by_line(tmp_path):
    answers = [f"第{i}個答案。" for i in range(5)]
    preds = [pred_line(f"t-{i}", a) for i, a in enumerate(answers)]
    result = evaluate(tmp_path, list(reversed(preds)), [meta_line(f"t-{i}", a) for i, a in enumerate(answers)])
    assert result["overall"]["char_f1"] == pytest.approx(1.0)


def test_evaluate_files_with_a_limit_scores_against_the_first_metadata_rows(tmp_path):
    # max_samples=N makes LLaMA-Factory predict only the first N test rows.
    result = evaluate(tmp_path, [pred_line("t-0", "a")], [meta_line("t-0", "a"), meta_line("t-1", "b")], limit=1)
    assert result["overall"]["n"] == 1


def test_evaluate_files_rejects_a_dropped_example(tmp_path):
    with pytest.raises(ValueError, match=r"1 ids not predicted \(first: \['t-1'\]\)"):
        evaluate(tmp_path, [pred_line("t-0", "a")], [meta_line("t-0", "a"), meta_line("t-1", "b")])


def test_evaluate_files_rejects_an_id_missing_from_the_metadata(tmp_path):
    with pytest.raises(ValueError, match=r"1 predicted ids not in the metadata \(first: \['x-9'\]\)"):
        evaluate(tmp_path, [pred_line("t-0", "a"), pred_line("x-9", "b")], [meta_line("t-0", "a")])


def test_evaluate_files_rejects_a_duplicated_id(tmp_path):
    with pytest.raises(ValueError, match="t-0 is predicted twice"):
        evaluate(tmp_path, [pred_line("t-0", "a"), pred_line("t-0", "a")], [meta_line("t-0", "a")])


def test_evaluate_files_rejects_predictions_without_ids(tmp_path):
    # Datasets prepared before ids existed: LLaMA-Factory writes "id": null.
    with pytest.raises(ValueError, match="re-run llmtrain.prepare"):
        evaluate(tmp_path, [pred_line(None, "a")], [meta_line("t-0", "a")])
