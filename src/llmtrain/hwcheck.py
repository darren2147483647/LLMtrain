"""Check what a machine can run before spending hours on it.

Stage 1, seconds, no model download (works without torch: falls back to nvidia-smi):
    python -m llmtrain.hwcheck
prints the GPUs, RAM, free disk, installed packages and a bf16 matmul speed.

Stage 2, after a short training probe (RUNBOOK, "評估工作站算力"):
    python -m llmtrain.hwcheck --run runs/<probe run> --data data/mmqa [--gpu-log logs/gpu_mem.csv]
reads the probe's train_results.json and projects a full training run from it.
"""
import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

PACKAGES = ["torch", "transformers", "bitsandbytes", "peft", "llamafactory", "wandb", "jieba"]
# Round 1 on an H100 (WORKLOG 2026-11-29): 4.8 s per step of 8 examples, eval and saving included.
H100_EXAMPLES_PER_SECOND = 8 / 4.8
JUDGE_VRAM_GB = 42  # openai/gpt-oss-20b in bf16


def advice(vram_gb: float) -> str:
    """Rough guidance for Gemma 4 E4B QLoRA with images; the stage-2 probe decides."""
    if vram_gb < 7:
        return "不建議：E4B 的 4-bit 權重加上圖片，7 GB 以下幾乎放不下"
    if vram_gb < 16:
        return "用 --profile small，可能還要調低 image_max_pixels / cutoff_len；跑不了裁判"
    if vram_gb < JUDGE_VRAM_GB + 6:
        return "--profile small 應該夠，可以試 per_device_train_batch_size 2~4；跑不了裁判"
    return "可以試 --profile large（先做 batch 測試）；放得下裁判 gpt-oss-20b"


def ram_gb() -> float | None:
    if sys.platform == "win32":
        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = Status(dwLength=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullTotalPhys / 2**30
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpus() -> list[dict]:
    """One dict per GPU: name, vram_gb, and (with torch) capability, bf16, free_gb."""
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.cuda.is_available():
        found = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, _ = torch.cuda.mem_get_info(i)
            found.append({"name": p.name, "vram_gb": p.total_memory / 2**30, "free_gb": free / 2**30,
                          "capability": f"{p.major}.{p.minor}", "bf16": torch.cuda.is_bf16_supported()})
        return found
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [{"name": name.strip(), "vram_gb": float(mib) / 1024}
            for name, mib in (line.rsplit(",", 1) for line in out.strip().splitlines())]


def matmul_tflops(device: int = 0, n: int = 4096, iters: int = 50) -> float:
    import torch

    a = torch.randn(n, n, device=f"cuda:{device}", dtype=torch.bfloat16)
    b = torch.randn(n, n, device=f"cuda:{device}", dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize(device)
    return 2 * n**3 * iters / (time.perf_counter() - start) / 1e12


def peak_gpu_mib(gpu_log: Path) -> float:
    """Highest memory.used in an `nvidia-smi --query-gpu=memory.used --format=csv -l 5` log."""
    values = []
    for line in gpu_log.read_text(encoding="utf-8").splitlines():
        number = line.strip().split()[0] if line.strip() else ""
        if number.replace(".", "", 1).isdigit():
            values.append(float(number))
    if not values:
        raise SystemExit(f"no memory.used values in {gpu_log}")
    return max(values)


def project(run: Path, n_train: int, epochs=(2, 3)) -> dict:
    """Project full training from a probe run's train_results.json."""
    results_file = run / "train_results.json"
    if not results_file.exists():
        raise SystemExit(f"{results_file} not found: did the probe finish?")
    results = json.loads(results_file.read_text(encoding="utf-8"))
    per_second = results["train_samples_per_second"]
    return {
        "examples_per_second": per_second,
        "vs_h100_round1": per_second / H100_EXAMPLES_PER_SECOND,
        "hours": {e: n_train * e / per_second / 3600 for e in epochs},
    }


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def report_machine(bench: bool) -> None:
    print(f"系統：{platform.system()} {platform.release()}，Python {platform.python_version()}")
    print(f"CPU：{platform.processor() or platform.machine()}，{os.cpu_count()} 個邏輯核心")
    ram = ram_gb()
    print(f"RAM：{ram:.0f} GB" if ram else "RAM：讀不到")
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    for label, path in (("目前資料夾", Path.cwd()), ("HF 快取", hf_home)):
        probe = path if path.exists() else path.anchor or Path.cwd()
        print(f"可用磁碟（{label} {path}）：{shutil.disk_usage(probe).free / 2**30:.0f} GB")
    print("套件：" + "，".join(f"{k} {v or '未安裝'}" for k, v in package_versions().items()))

    found = gpus()
    if not found:
        print("GPU：找不到 NVIDIA GPU（torch 看不到，nvidia-smi 也沒有）")
        return
    for i, g in enumerate(found):
        extra = ""
        if "capability" in g:
            extra = f"，compute {g['capability']}，bf16 {'可' if g['bf16'] else '不可'}，目前可用 {g['free_gb']:.1f} GB"
        print(f"GPU {i}：{g['name']}，{g['vram_gb']:.1f} GB{extra}")
        print(f"  → {advice(g['vram_gb'])}")
        if bench and "capability" in g:
            print(f"  bf16 矩陣乘法：{matmul_tflops(i):.0f} TFLOPS（H100 實測通常數百；只看量級，實際速度以步驟 2 為準）")
    if "capability" not in found[0]:
        print("（torch 不能用 GPU，只從 nvidia-smi 讀到名稱和 VRAM）")


def report_probe(run: Path, data: Path, gpu_log: Path | None) -> None:
    n_train = _count_lines(data / "mmqa_train.jsonl")
    p = project(run, n_train)
    print(f"訓練速度：每秒 {p['examples_per_second']:.2f} 題，"
          f"約是第一輪 H100 的 {p['vs_h100_round1']:.0%}（H100 每秒約 {H100_EXAMPLES_PER_SECOND:.2f} 題）")
    for epochs, hours in p["hours"].items():
        print(f"訓練集 {n_train} 題 × {epochs} epoch：約 {hours:.1f} 小時（不含評估）")
    if gpu_log:
        print(f"GPU 記憶體最高：{peak_gpu_mib(gpu_log) / 1024:.1f} GB")
    print("短測試含啟動和前幾步的暖機，估計會偏慢一點。")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-bench", dest="bench", action="store_false", help="skip the matmul speed test")
    parser.add_argument("--run", type=Path, help="a finished training probe to project from")
    parser.add_argument("--data", type=Path, default=Path("data/mmqa"))
    parser.add_argument("--gpu-log", type=Path, help="nvidia-smi memory.used log written during the probe")
    args = parser.parse_args(argv)
    if args.run:
        report_probe(args.run, args.data, args.gpu_log)
    else:
        report_machine(args.bench)


if __name__ == "__main__":
    main()
