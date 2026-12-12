"""Launch LLaMA-Factory training, prediction and export with traceable run folders.

    python -m llmtrain.run train   CONFIG --data DATA_DIR [--profile large|small] [--resume RUN_DIR] [--split-model]
                                   [key=value ...]
    python -m llmtrain.run predict CONFIG --data DATA_DIR [--adapter RUN_DIR] [key=value ...]
    python -m llmtrain.run evalloss CONFIG --data DATA_DIR [--adapter RUN_DIR] [key=value ...]
    python -m llmtrain.run sweep   CONFIG --data DATA_DIR --run RUN_DIR [--profile large|small] [--split val]
                                   [--batch N]
    python -m llmtrain.run export  CONFIG --adapter RUN_DIR [--out EXPORT_DIR] [key=value ...]

train   creates runs/<model>-<YYYYmmdd-HHMMSS>/ and saves next to the checkpoints the exact
        config, the data manifest (dataset revision, seed, split doc_ids, image failures) and
        the command. --resume RUN_DIR re-runs into that folder; LLaMA-Factory then continues
        from its latest checkpoint.
predict creates runs/predict-<training run | model-base>-<timestamp>/, writes
        generated_predictions.jsonl and scores it into metrics.json and row_scores.jsonl
        (llmtrain.scoring). --no-semantic skips the embedding model.
evalloss creates runs/evalloss-<training run | model-base>-<timestamp>/ and computes only the
        eval_loss of a training config's eval_dataset, exactly as training's periodic evaluation
        does; without --adapter it measures the untrained model (the curve's step 0).
--adapter is a training run folder (its best adapter) or one of its checkpoint-N folders.
sweep   runs predict (CONFIG is the predict config) on the --split questions for the untrained
        model (step 0) and every checkpoint-N of --run, --batch questions at a time, and writes
        runs/sweep-<run>-<timestamp>/ with sweep.json (every point's metrics and predictions
        folder, plus the run's loss log) and sweep.png (metrics against the training step, and
        train / eval loss). Each point's generated_predictions.jsonl stays in its predict folder
        for an LLM judge run later (llmtrain.judge); sweep itself runs no judge.
export  merges the adapter into the bf16 base model (default: <RUN_DIR>/merged).

--profile large (default) | small sets how much GPU train and sweep may use; see PROFILES.
Extra key=value arguments are passed to llamafactory-cli and override the config file and profile.
"""

import argparse
import functools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from llmtrain.scoring import evaluate_files

RUNS_DIR = Path("runs")


def _config_value(config: Path, key: str) -> str | None:
    """A top-level scalar from a LLaMA-Factory YAML file (no YAML parser needed for these keys)."""
    match = re.search(rf"^{re.escape(key)}:\s*([^\s#]+)", config.read_text(encoding="utf-8"), re.MULTILINE)
    return match.group(1) if match else None


def _setting(key: str, config: Path, extra: list[str]) -> str | None:
    """A key=value override from the command line, else the config file's value."""
    override = next((a.split("=", 1)[1] for a in extra if a.startswith(f"{key}=")), None)
    return override or _config_value(config, key)


def _model_tag(config: Path) -> str:
    model = _config_value(config, "model_name_or_path") or config.stem
    return model.rstrip("/").split("/")[-1]


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _llamafactory(command: str, config: Path, overrides: dict, extra: list[str], record_dir: Path,
                  single_process: bool = False) -> None:
    if single_process:
        # Runs LLaMA-Factory's trainer (run_exp) directly: llamafactory-cli would start torchrun with
        # one full model copy per visible GPU instead of one model split across them.
        launcher = [sys.executable, "-m", "llamafactory.launcher"]
    else:
        launcher = [shutil.which("llamafactory-cli") or "llamafactory-cli", command]  # which() finds .cmd shims
    args = [*launcher, str(config), *(f"{k}={v}" for k, v in overrides.items()), *extra]
    with open(record_dir / "commands.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}  {shlex.join(args)}\n")
    print(shlex.join(args), flush=True)
    # Wall-clock time of the whole command (model loading, training, evaluation, saving), logged
    # next to the command whether it succeeds or fails. Trainer's train_runtime covers less.
    start = time.monotonic()
    status = "failed"
    try:
        subprocess.run(args, check=True)
        status = "done"
    finally:
        elapsed = _duration(time.monotonic() - start)
        with open(record_dir / "commands.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}  {status} after {elapsed}\n")
        print(f"{command} {status} after {elapsed}", flush=True)


def _duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


def _record_inputs(run_dir: Path, config: Path, data: Path | None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Keep every config a resumed run was started with, rather than overwriting the first.
    shutil.copy2(config, run_dir / f"config-{_timestamp()}{config.suffix}")
    if data is not None and (data / "manifest.json").is_file():
        shutil.copy2(data / "manifest.json", run_dir / "data_manifest.json")


def _data_overrides(output_dir: Path, data: Path) -> dict:
    # Images in the prepared data are relative to the data folder, so it is also media_dir.
    return {"output_dir": output_dir, "dataset_dir": data, "media_dir": data}


WANDB_PROJECT = "llmtrain"

# --profile: how much GPU a run may use. "large" (the default) trains with the config file's batch
# size and, in sweep, generates 16 answers at a time. "small" is for a GPU of ~8 GB: one example at
# a time with gradients accumulated over 8 (the first run's settings, learning rate included, so
# the effective batch stays 8), and a sweep that generates one answer at a time.
# key=value arguments still win.
PROFILES = {
    "large": {"train": {}, "sweep_batch": 16},
    "small": {
        "train": {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 8,
                  "learning_rate": "1.0e-4", "per_device_eval_batch_size": 1},
        "sweep_batch": 1,
    },
}


def _data_source(data: Path) -> dict | None:
    """The {"dataset", "revision"} llmtrain.prepare recorded in the data folder's manifest."""
    manifest = data / "manifest.json"
    return json.loads(manifest.read_text(encoding="utf-8")).get("source") if manifest.is_file() else None


def train(config: Path, data: Path, resume: Path | None, extra: list[str], profile: str = "large",
          split_model: bool = False) -> Path:
    run_dir = resume or RUNS_DIR / f"{_model_tag(config)}-{_timestamp()}"
    if resume is not None and not resume.is_dir():
        raise SystemExit(f"--resume: {resume} is not a run folder")
    _record_inputs(run_dir, config, data)
    # With report_to: wandb, the W&B run carries the run folder's name and keeps its local files
    # in that folder (not ./wandb in the repo). Both are ignored when W&B is not used.
    os.environ.setdefault("WANDB_PROJECT", WANDB_PROJECT)
    os.environ["WANDB_DIR"] = str(run_dir)
    # The dataset revision, so runs on different versions of the QA data can be told apart in W&B.
    source = _data_source(data)
    if source:
        os.environ["WANDB_NOTES"] = f"data: {source.get('dataset')}@{source.get('revision')}"
    overrides = {**_data_overrides(run_dir, data), "run_name": run_dir.name, **PROFILES[profile]["train"]}
    if split_model:
        # The 4-bit model's layers spread over every visible GPU (naive model parallel: one GPU
        # computes at a time), for a model plus activations too big for one card.
        overrides["quantization_device_map"] = "auto"
    _llamafactory("train", config, overrides, extra, run_dir, single_process=split_model)
    print(f"run folder: {run_dir}")
    return run_dir


def _source_tag(config: Path, adapter: Path | None) -> str:
    """<training run>, <training run>-checkpoint-N, or <model>-base for the untrained model."""
    if adapter is None:
        return f"{_model_tag(config)}-base"
    adapter = Path(adapter)
    if adapter.name.startswith("checkpoint-"):
        return f"{adapter.parent.name}-{adapter.name}"
    return adapter.name


def predict(config: Path, data: Path, adapter: Path | None, extra: list[str], no_semantic: bool = False) -> Path:
    out_dir = RUNS_DIR / f"predict-{_source_tag(config, adapter)}-{_timestamp()}"
    _record_inputs(out_dir, config, data)
    overrides = _data_overrides(out_dir, data)
    if adapter is not None:
        overrides["adapter_name_or_path"] = adapter
    _llamafactory("train", config, overrides, extra, out_dir)  # do_predict runs through `train`

    eval_dataset = _setting("eval_dataset", config, extra) or "mmqa_test"
    max_samples = _setting("max_samples", config, extra)
    meta = data / f"{eval_dataset}.meta.jsonl"
    embed = None if no_semantic else _try_load_embedder()
    result = evaluate_files(
        out_dir / "generated_predictions.jsonl", meta, out_dir / "metrics.json",
        embed=embed, limit=int(max_samples) if max_samples else None,
    )
    overall = result["overall"]
    print(f"scored {overall['n']} predictions against {meta}: " + ", ".join(
        f"{k}={v:.3f}" for k, v in overall.items() if isinstance(v, float)
    ))
    print(f"prediction folder: {out_dir}")
    return out_dir


def evalloss(config: Path, data: Path, adapter: Path | None, extra: list[str]) -> Path:
    out_dir = RUNS_DIR / f"evalloss-{_source_tag(config, adapter)}-{_timestamp()}"
    _record_inputs(out_dir, config, data)
    # report_to none: a loss measurement is not a training run to monitor in W&B.
    overrides = {**_data_overrides(out_dir, data), "do_train": "false", "do_eval": "true", "report_to": "none"}
    if adapter is not None:
        overrides["adapter_name_or_path"] = adapter
    _llamafactory("train", config, overrides, extra, out_dir)  # do_eval runs through `train`
    results = out_dir / "eval_results.json"
    if results.is_file():
        print(f"eval_loss: {json.loads(results.read_text(encoding='utf-8'))['eval_loss']:.4f}")
    print(f"evalloss folder: {out_dir}")
    return out_dir


def _checkpoint_step(path: Path) -> int:
    return int(path.name.split("-")[-1])


def _log_history(run: Path) -> list[dict]:
    """Trainer's log entries (train loss, eval_loss, ... with their step), from the run folder,
    or from its latest checkpoint if training did not finish."""
    candidates = [run / "trainer_state.json"] + sorted(
        run.glob("checkpoint-*/trainer_state.json"), key=lambda p: _checkpoint_step(p.parent), reverse=True)
    for state in candidates:
        if state.is_file():
            return json.loads(state.read_text(encoding="utf-8")).get("log_history", [])
    return []


def sweep(config: Path, data: Path, run: Path, extra: list[str], split: str = "val", batch: int | None = None,
          profile: str = "large") -> Path:
    """Answer the `split` questions with the untrained model (step 0) and every checkpoint of a
    training run, score them, and chart every metric against the training step."""
    batch = PROFILES[profile]["sweep_batch"] if batch is None else batch
    checkpoints = sorted(run.glob("checkpoint-*"), key=_checkpoint_step)
    if not checkpoints:
        raise SystemExit(f"--run: no checkpoint-N folders in {run}")
    sweep_dir = RUNS_DIR / f"sweep-{run.name}-{_timestamp()}"
    sweep_dir.mkdir(parents=True)
    overrides = [f"eval_dataset=mmqa_{split}", f"per_device_eval_batch_size={batch}", *extra]
    points = [(0, None)] + [(_checkpoint_step(c), c) for c in checkpoints]
    predicted = [(step, adapter, predict(config, data, adapter, overrides)) for step, adapter in points]

    rows = [{
        "step": step,
        "adapter": str(adapter) if adapter else None,
        "predictions": str(out_dir),
        "metrics": json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))["overall"],
    } for step, adapter, out_dir in predicted]
    history = _log_history(run)
    summary = {"run": str(run), "split": split, "points": rows, "log_history": history}
    (sweep_dir / "sweep.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_sweep(rows, history, sweep_dir / "sweep.png")
    print(f"sweep folder: {sweep_dir}")
    return sweep_dir


SWEEP_METRICS = ("char_f1", "bleu_4", "rouge_l", "tfidf_cosine", "semantic_similarity", "answer_short_recall")


def plot_sweep(rows: list[dict], history: list[dict], path: Path) -> None:
    """Top: each metric against the step. Bottom: train loss at every log and eval_loss."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    steps = [r["step"] for r in rows]
    for name in SWEEP_METRICS:
        values = [r["metrics"].get(name) for r in rows]
        if any(v is not None for v in values):
            top.plot(steps, values, marker="o", label=name)
    top.set_ylabel("score (0-1)")
    top.legend(fontsize=8)
    top.grid(alpha=0.3)
    train = [(h["step"], h["loss"]) for h in history if "loss" in h]
    evals = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    if train:
        bottom.plot(*zip(*train), linewidth=0.8, alpha=0.7, label="train loss (every log)")
    if evals:
        bottom.plot(*zip(*evals), marker="o", label="eval_loss")
    bottom.set_xlabel("training step")
    bottom.set_ylabel("loss")
    bottom.legend(fontsize=8)
    bottom.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


@functools.lru_cache(maxsize=1)
def _try_load_embedder():
    # The predictions are already paid for in GPU time; a failed embedding-model download should
    # cost only semantic_similarity (re-score later with python -m llmtrain.scoring), not the run.
    try:
        from llmtrain.semantic import load_embedder
        return load_embedder()
    except Exception as e:  # noqa: BLE001
        print(f"warning: semantic_similarity skipped, embedding model failed to load: {e!r}", flush=True)
        return None


def export(config: Path, adapter: Path, out: Path | None, extra: list[str]) -> Path:
    export_dir = out or adapter / "merged"
    overrides = {"adapter_name_or_path": adapter, "export_dir": export_dir}
    _llamafactory("export", config, overrides, extra, adapter)
    print(f"merged model: {export_dir}")
    return export_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "predict", "evalloss", "sweep", "export"):
        p = sub.add_parser(name)
        p.add_argument("config", type=Path)
        if name in ("train", "predict", "evalloss", "sweep"):
            p.add_argument("--data", type=Path, required=True, help="output folder of llmtrain.prepare")
        if name in ("train", "sweep"):
            p.add_argument("--profile", choices=sorted(PROFILES), default="large",
                           help="large: the config's batch size, and in sweep 16 answers at a time; "
                                "small: one example at a time, for a GPU of ~8 GB")
        if name == "train":
            p.add_argument("--resume", type=Path, help="existing run folder to continue")
            p.add_argument("--split-model", action="store_true",
                           help="one process, the 4-bit model split across every visible GPU "
                                "(CUDA_VISIBLE_DEVICES), for a model too big for one card")
        if name in ("predict", "evalloss"):
            p.add_argument("--adapter", type=Path, help="training run folder (its best adapter) or a checkpoint-N in it")
        if name == "predict":
            p.add_argument("--no-semantic", action="store_true", help="skip the embedding-based semantic_similarity")
        if name == "sweep":
            p.add_argument("--run", type=Path, required=True, help="training run folder with checkpoint-N folders")
            p.add_argument("--split", default="val", choices=["val", "test", "held_out"])
            p.add_argument("--batch", type=int, help="questions generated at a time (default: 16 large, 1 small)")
        if name == "export":
            p.add_argument("--adapter", type=Path, required=True)
            p.add_argument("--out", type=Path)
    args, extra = parser.parse_known_args(argv)
    bad = [a for a in extra if "=" not in a]
    if bad:
        parser.error(f"unrecognized arguments: {' '.join(bad)} (overrides must be key=value)")

    if args.command == "train":
        train(args.config, args.data, args.resume, extra, args.profile, split_model=args.split_model)
    elif args.command == "predict":
        predict(args.config, args.data, args.adapter, extra, args.no_semantic)
    elif args.command == "evalloss":
        evalloss(args.config, args.data, args.adapter, extra)
    elif args.command == "sweep":
        sweep(args.config, args.data, args.run, extra, args.split, args.batch, args.profile)
    else:
        export(args.config, args.adapter, args.out, extra)


if __name__ == "__main__":
    sys.exit(main())
