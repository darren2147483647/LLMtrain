"""Re-score every complete prediction run with the current metrics, without touching its results.

    python -m llmtrain.rescore --meta data/mmqa/mmqa_test.meta.jsonl --tag 20261202 [--no-semantic]

For each runs/predict-*/generated_predictions.jsonl with exactly one prediction per metadata row,
writes metrics.json and row_scores.jsonl into <run>/rescore-<tag>/ and prints the overall
metrics. Runs with another number of predictions (smoke tests with max_samples) are skipped.

Predictions from before 2026-11-29 carry no id. Those files list the test rows in metadata order
(checked in WORKLOG 2026-11-29: line i is test-{i:05d}), so their ids are added by line number
into a copy in the rescore folder; the original file is left as it is.
"""

import argparse
import json
from pathlib import Path

from llmtrain.scoring import evaluate_files

RUNS_DIR = Path("runs")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rescore_all(meta: Path, tag: str, embed=None, runs_dir: Path = RUNS_DIR) -> dict:
    """{run folder name: overall metrics} for every rescored run."""
    n_meta = len(_read_jsonl(meta))
    results = {}
    for predictions in sorted(runs_dir.glob("predict-*/generated_predictions.jsonl")):
        run = predictions.parent
        rows = _read_jsonl(predictions)
        if len(rows) != n_meta:
            print(f"skip {run.name}: {len(rows)} predictions, metadata has {n_meta}", flush=True)
            continue
        out_dir = run / f"rescore-{tag}"
        out_dir.mkdir(exist_ok=True)
        if all(r.get("id") is None for r in rows):
            split = meta.name.removeprefix("mmqa_").removesuffix(".meta.jsonl")  # mmqa_held_out.meta.jsonl -> held_out
            predictions = out_dir / "generated_predictions.jsonl"
            with open(predictions, "w", encoding="utf-8") as f:
                for i, r in enumerate(rows):
                    f.write(json.dumps({**r, "id": f"{split}-{i:05d}"}, ensure_ascii=False) + "\n")
            print(f"{run.name}: no ids, added by line number", flush=True)
        result = evaluate_files(predictions, meta, out_dir / "metrics.json", embed=embed)
        results[run.name] = result["overall"]
        print(f"{run.name}: " + ", ".join(
            f"{k}={v:.3f}" for k, v in result["overall"].items() if isinstance(v, float)
        ), flush=True)
    return results


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--tag", required=True, help="names the output folder rescore-<tag>")
    parser.add_argument("--no-semantic", action="store_true")
    args = parser.parse_args(argv)
    embed = None
    if not args.no_semantic:
        from llmtrain.semantic import load_embedder
        embed = load_embedder()
    rescore_all(args.meta, args.tag, embed)


if __name__ == "__main__":
    main()
