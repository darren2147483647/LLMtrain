import json

import pytest

import llmtrain.hwcheck as hw


def test_advice_steps_up_with_vram():
    assert hw.advice(6).startswith("不建議")
    assert "--profile small" in hw.advice(7.9) and "image_max_pixels" in hw.advice(7.9)
    assert "跑不了裁判" in hw.advice(24)
    assert "--profile large" in hw.advice(80)


def test_project_scales_the_probe_speed_to_a_full_run(tmp_path):
    (tmp_path / "train_results.json").write_text(json.dumps({"train_samples_per_second": 0.5}), encoding="utf-8")
    p = hw.project(tmp_path, n_train=3600)
    assert p["hours"] == {2: pytest.approx(4.0), 3: pytest.approx(6.0)}
    assert p["vs_h100_round1"] == pytest.approx(0.5 / (8 / 4.8))


def test_project_needs_a_finished_probe(tmp_path):
    with pytest.raises(SystemExit, match="train_results.json"):
        hw.project(tmp_path, n_train=10)


def test_peak_gpu_mib_reads_an_nvidia_smi_log(tmp_path):
    log = tmp_path / "gpu.csv"
    log.write_text("memory.used [MiB]\n512 MiB\n7300 MiB\n\n6900 MiB\n", encoding="utf-8")
    assert hw.peak_gpu_mib(log) == 7300


def test_machine_report_runs_without_a_gpu(monkeypatch, capsys):
    monkeypatch.setattr(hw, "gpus", lambda: [])
    hw.main(["--no-bench"])
    out = capsys.readouterr().out
    assert "RAM" in out and "找不到 NVIDIA GPU" in out
