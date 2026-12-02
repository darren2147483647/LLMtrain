import json
from pathlib import Path

import llmtrain.run as run

CONFIG = Path("configs/train_gemma4_e4b_qlora.yaml")


def test_source_tag_names_the_base_model_a_run_or_one_of_its_checkpoints():
    assert run._source_tag(CONFIG, None) == "gemma-4-E4B-it-base"
    assert run._source_tag(CONFIG, Path("runs/gemma-4-E4B-it-20261129-173830")) == "gemma-4-E4B-it-20261129-173830"
    assert (run._source_tag(CONFIG, Path("runs/gemma-4-E4B-it-20261129-173830/checkpoint-2382"))
            == "gemma-4-E4B-it-20261129-173830-checkpoint-2382")


def test_evalloss_evaluates_without_training_and_reads_back_the_loss(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []

    def fake_llamafactory(command, config, overrides, extra, record_dir):
        calls.append((command, overrides))
        (record_dir / "eval_results.json").write_text(json.dumps({"eval_loss": 1.23456}), encoding="utf-8")

    monkeypatch.setattr(run, "_llamafactory", fake_llamafactory)
    adapter = Path("runs/gemma-4-E4B-it-20261129-173830/checkpoint-1400")
    out = run.evalloss(CONFIG, tmp_path / "data", adapter, [])

    (command, overrides), = calls
    assert command == "train"
    assert overrides["do_train"] == "false" and overrides["do_eval"] == "true"
    assert overrides["adapter_name_or_path"] == adapter
    assert out.name.startswith("evalloss-gemma-4-E4B-it-20261129-173830-checkpoint-1400-")
    assert "eval_loss: 1.2346" in capsys.readouterr().out


def test_train_names_the_wandb_run_after_its_folder_and_keeps_wandb_files_there(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_DIR", raising=False)
    calls = []
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, e, d: calls.append(overrides))

    run_dir = run.train(CONFIG, tmp_path / "data", None, [])

    assert calls[0]["run_name"] == run_dir.name
    assert run.os.environ["WANDB_PROJECT"] == "llmtrain" and run.os.environ["WANDB_DIR"] == str(run_dir)


def test_train_records_the_dataset_revision_in_the_wandb_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.delenv("WANDB_NOTES", raising=False)
    monkeypatch.setattr(run, "_llamafactory", lambda *a: None)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"source": {"dataset": "u/qa", "revision": "2444b4d"}}), encoding="utf-8")

    run.train(CONFIG, data, None, [])

    assert run.os.environ["WANDB_NOTES"] == "data: u/qa@2444b4d"


def test_evalloss_does_not_report_to_wandb(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, e, d: calls.append(overrides))
    run.evalloss(CONFIG, tmp_path / "data", None, [])
    assert calls[0]["report_to"] == "none"


def test_evalloss_without_an_adapter_measures_the_untrained_model(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, e, d: calls.append(overrides))
    out = run.evalloss(CONFIG, tmp_path / "data", None, [])
    assert "adapter_name_or_path" not in calls[0]
    assert out.name.startswith("evalloss-gemma-4-E4B-it-base-")
