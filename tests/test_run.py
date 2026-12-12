import json
from pathlib import Path

import pytest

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
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, e, d, **kw: calls.append(overrides))

    run_dir = run.train(CONFIG, tmp_path / "data", None, [])

    assert calls[0]["run_name"] == run_dir.name
    assert run.os.environ["WANDB_PROJECT"] == "llmtrain" and run.os.environ["WANDB_DIR"] == str(run_dir)


def test_train_records_the_dataset_revision_in_the_wandb_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.delenv("WANDB_NOTES", raising=False)
    monkeypatch.setattr(run, "_llamafactory", lambda *a, **kw: None)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"source": {"dataset": "u/qa", "revision": "2444b4d"}}), encoding="utf-8")

    run.train(CONFIG, data, None, [])

    assert run.os.environ["WANDB_NOTES"] == "data: u/qa@2444b4d"


def test_evalloss_does_not_report_to_wandb(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, e, d, **kw: calls.append(overrides))
    run.evalloss(CONFIG, tmp_path / "data", None, [])
    assert calls[0]["report_to"] == "none"


def test_evalloss_without_an_adapter_measures_the_untrained_model(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, e, d, **kw: calls.append(overrides))
    out = run.evalloss(CONFIG, tmp_path / "data", None, [])
    assert "adapter_name_or_path" not in calls[0]
    assert out.name.startswith("evalloss-gemma-4-E4B-it-base-")


def test_sweep_predicts_with_the_base_model_and_every_checkpoint_in_step_order(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path / "runs")
    train_run = tmp_path / "runs" / "gemma-4-E4B-it-x"
    for step in (200, 1000, 400):
        (train_run / f"checkpoint-{step}").mkdir(parents=True)
    (train_run / "trainer_state.json").write_text(json.dumps({"log_history": [
        {"step": 10, "loss": 1.8}, {"step": 200, "eval_loss": 0.6}]}), encoding="utf-8")
    calls = []

    def fake_predict(config, data, adapter, extra):
        calls.append((adapter, extra))
        out = tmp_path / "runs" / f"predict-{len(calls)}"
        out.mkdir()
        (out / "metrics.json").write_text(json.dumps({"overall": {"char_f1": 0.1 * len(calls)}}), encoding="utf-8")
        return out

    monkeypatch.setattr(run, "predict", fake_predict)
    monkeypatch.setattr(run, "plot_sweep", lambda rows, history, path: None)

    out = run.sweep(Path("configs/predict_gemma4_e4b.yaml"), tmp_path / "data", train_run, [], batch=8)

    assert [a.name if a else None for a, _ in calls] == [None, "checkpoint-200", "checkpoint-400", "checkpoint-1000"]
    assert calls[0][1] == ["eval_dataset=mmqa_val", "per_device_eval_batch_size=8"]
    summary = json.loads((out / "sweep.json").read_text(encoding="utf-8"))
    assert [p["step"] for p in summary["points"]] == [0, 200, 400, 1000]
    assert summary["points"][1]["metrics"]["char_f1"] == pytest.approx(0.2)
    assert summary["points"][1]["predictions"].endswith("predict-2")
    assert summary["log_history"][1]["eval_loss"] == 0.6


def test_sweep_needs_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path / "runs")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no checkpoint"):
        run.sweep(Path("configs/predict_gemma4_e4b.yaml"), tmp_path / "data", tmp_path / "empty", [])


def test_plot_sweep_draws_metrics_and_losses(tmp_path):
    pytest.importorskip("matplotlib")
    rows = [{"step": 0, "metrics": {"char_f1": 0.5}}, {"step": 200, "metrics": {"char_f1": 0.7}}]
    run.plot_sweep(rows, [{"step": 10, "loss": 1.0}, {"step": 200, "eval_loss": 0.5}], tmp_path / "s.png")
    assert (tmp_path / "s.png").stat().st_size > 0


def test_small_profile_trains_one_example_at_a_time_and_key_value_arguments_still_win(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(run, "_llamafactory", lambda c, cfg, overrides, extra, d, **kw: calls.append((overrides, extra)))

    run.train(CONFIG, tmp_path / "data", None, [], profile="large")
    run.train(CONFIG, tmp_path / "data", None, ["learning_rate=5e-5"], profile="small")

    large, (small, extra) = calls[0][0], calls[1]
    assert "per_device_train_batch_size" not in large  # large keeps the config file's batch
    assert small["per_device_train_batch_size"] == 1 and small["gradient_accumulation_steps"] == 8
    assert small["per_device_eval_batch_size"] == 1
    # extra arguments come after the overrides on llamafactory-cli's command line, so they win
    assert extra == ["learning_rate=5e-5"]


def test_small_profile_sweeps_one_answer_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path / "runs")
    train_run = tmp_path / "runs" / "r"
    (train_run / "checkpoint-10").mkdir(parents=True)
    calls = []

    def fake_predict(config, data, adapter, extra):
        calls.append(extra)
        out = tmp_path / "runs" / f"p{len(calls)}"
        out.mkdir()
        (out / "metrics.json").write_text(json.dumps({"overall": {}}), encoding="utf-8")
        return out

    monkeypatch.setattr(run, "predict", fake_predict)
    monkeypatch.setattr(run, "plot_sweep", lambda *a: None)

    run.sweep(Path("configs/predict_gemma4_e4b.yaml"), tmp_path / "data", train_run, [], profile="small")

    assert all("per_device_eval_batch_size=1" in extra for extra in calls)


def test_sweep_command_line_batch_and_profile(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "sweep", lambda *a: seen.update(args=a))
    base = ["sweep", "configs/predict_gemma4_e4b.yaml", "--data", "d", "--run", "r"]

    run.main(base)
    assert seen["args"][5:] == (None, "large")  # batch, profile: the batch comes from the profile
    run.main(base + ["--profile", "small", "--batch", "4"])
    assert seen["args"][5:] == (4, "small")


def test_llamafactory_logs_wall_clock_time_next_to_the_command_even_when_it_fails(tmp_path, monkeypatch):
    clock = iter([100.0, 100.0 + 2 * 3600 + 5 * 60 + 7, 0.0, 61.0])
    monkeypatch.setattr(run.time, "monotonic", lambda: next(clock))
    outcomes = iter([None, run.subprocess.CalledProcessError(1, "llamafactory-cli")])

    def fake_run(args, check):
        outcome = next(outcomes)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(run.subprocess, "run", fake_run)
    run._llamafactory("train", CONFIG, {}, [], tmp_path)
    with pytest.raises(run.subprocess.CalledProcessError):
        run._llamafactory("train", CONFIG, {}, [], tmp_path)

    lines = (tmp_path / "commands.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert lines[1].endswith("done after 2h05m07s")
    assert lines[3].endswith("failed after 0h01m01s")


def test_split_model_trains_in_one_process_with_the_4bit_model_spread_over_the_visible_gpus(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(run, "_llamafactory",
                        lambda c, cfg, overrides, e, d, **kw: calls.append((overrides, kw)))

    run.train(CONFIG, tmp_path / "data", None, [])
    run.train(CONFIG, tmp_path / "data", None, [], split_model=True)

    (plain, plain_kw), (split, split_kw) = calls
    assert "quantization_device_map" not in plain and not plain_kw.get("single_process")
    assert split["quantization_device_map"] == "auto" and split_kw["single_process"] is True


def test_llamafactory_single_process_runs_the_trainer_directly_instead_of_llamafactory_cli(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(run.subprocess, "run", lambda args, check: seen.append(args))

    run._llamafactory("train", CONFIG, {"quantization_device_map": "auto"}, ["x=1"], tmp_path, single_process=True)

    # llamafactory-cli would start torchrun (one model copy per GPU) as soon as it sees two GPUs
    assert seen == [[run.sys.executable, "-m", "llamafactory.launcher", str(CONFIG),
                     "quantization_device_map=auto", "x=1"]]


def test_train_command_line_split_model(monkeypatch):
    seen = {}
    monkeypatch.setattr(run, "train", lambda *a, **kw: seen.update(args=a, kw=kw))
    base = ["train", str(CONFIG), "--data", "d"]

    run.main(base)
    assert not seen["kw"].get("split_model")
    run.main(base + ["--split-model"])
    assert seen["kw"]["split_model"] is True
