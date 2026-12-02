import json

import pytest

from llmtrain.rescore import rescore_all


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def meta_line(id_, answer):
    return {"id": id_, "group": "A", "doc_id": 1, "qtype": "fact", "answer": answer, "answer_short": "短"}


@pytest.fixture
def data(tmp_path):
    meta = tmp_path / "data" / "mmqa_test.meta.jsonl"
    write_jsonl(meta, [meta_line("test-00000", "甲乙"), meta_line("test-00001", "丙丁")])
    write_jsonl(tmp_path / "data" / "mmqa_train.meta.jsonl", [meta_line("train-00000", "甲乙丙")])
    return meta


def test_rescores_runs_with_ids_into_a_tagged_folder_and_keeps_the_original_metrics(tmp_path, data):
    run = tmp_path / "runs" / "predict-new"
    write_jsonl(run / "generated_predictions.jsonl",
                [{"id": "test-00001", "predict": "丙丁"}, {"id": "test-00000", "predict": "甲乙"}])
    (run / "metrics.json").write_text("old", encoding="utf-8")

    results = rescore_all(data, "t", runs_dir=tmp_path / "runs")

    assert results["predict-new"]["char_f1"] == pytest.approx(1.0)
    assert results["predict-new"]["tfidf_cosine"] == pytest.approx(1.0)
    assert (run / "rescore-t" / "metrics.json").is_file() and (run / "rescore-t" / "row_scores.jsonl").is_file()
    assert (run / "metrics.json").read_text(encoding="utf-8") == "old"


def test_predictions_without_ids_get_them_by_line_number_in_a_copy(tmp_path, data):
    run = tmp_path / "runs" / "predict-old"
    original = [{"prompt": "...", "predict": "甲乙", "label": "甲乙"}, {"prompt": "...", "predict": "戊", "label": "丙丁"}]
    write_jsonl(run / "generated_predictions.jsonl", original)

    results = rescore_all(data, "t", runs_dir=tmp_path / "runs")

    assert results["predict-old"]["char_f1"] == pytest.approx(0.5)  # line 0 right, line 1 wrong
    copy = [json.loads(line) for line in (run / "rescore-t" / "generated_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in copy] == ["test-00000", "test-00001"]
    assert [json.loads(line) for line in (run / "generated_predictions.jsonl").read_text(encoding="utf-8").splitlines()] == original


def test_runs_with_a_different_number_of_predictions_are_skipped(tmp_path, data):
    write_jsonl(tmp_path / "runs" / "predict-smoke" / "generated_predictions.jsonl", [{"id": "test-00000", "predict": "甲"}])
    assert rescore_all(data, "t", runs_dir=tmp_path / "runs") == {}
    assert not (tmp_path / "runs" / "predict-smoke" / "rescore-t").exists()
