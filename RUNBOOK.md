# 工作站操作說明

在遠端工作站上，從安裝到匯出模型的完整步驟。**所有指令都在 repo 根目錄（`~/LLMtrain`）執行**：資料、設定檔和輸出都用相對路徑。訓練和預測的輸出會放在 `runs/`，資料放在 `data/mmqa/`，這兩個資料夾都不會被 git 追蹤。

### 在國網 Nano5 上

- **登入節點不能執行計算工作。** 下面的指令要在計算節點上執行：可以在 VS Code tunnel 的終端機裡執行（tunnel 本身就是一個 Slurm 工作），或用 `sbatch` 送出。
- **超過幾分鐘的工作用 `sbatch` 送出**（資料準備、預測、訓練），不要依賴 tunnel：tunnel 最長 2 小時（`dev` partition），斷線或結束時，在裡面執行的程式都會一起停止。
- 送出工作前先 `cd ~/LLMtrain && mkdir -p logs`：工作會在送出時所在的目錄執行，而 Slurm 不會自動建立 log 資料夾。
- 送出時沿用目前的環境變數。先啟用 conda 環境（`ml load miniconda3/24.11.1 && conda activate llmtrain`）再 `sbatch`，工作裡的 `python` 才會是 `llmtrain` 環境的版本。
- 一行送出：`sbatch -A <計畫代碼> -p normal -t 03:00:00 --gpus-per-node=1 -c 4 -J <名稱> -o logs/%x_%j.log --wrap "<指令>"`。
- 查看工作：`squeue -u $USER`（只查一次，不要用 `watch`）；取消：`scancel <工作編號>`。

## 0. 需求

- Linux 和 NVIDIA GPU。Gemma 4 E4B 用 QLoRA 4-bit 訓練時，粗估需要 6 GB 以上的 VRAM；圖片和長文件會增加用量，實際需求以步驟 3 冒煙測試量到的為準。
- Python 3.11 以上。
- 磁碟空間：圖片約 15 GB 以上（下載的是維基原圖）、模型快取約 20 GB、checkpoint 每個數百 MB。
- 可以連到 `huggingface.co` 和 `upload.wikimedia.org`。

## 1. 安裝

```bash
git clone https://github.com/darren2147483647/LLMtrain.git
cd LLMtrain
ml load miniconda3/24.11.1          # 國網 Nano5 用模組提供 conda；其他機器略過這行
conda create -n llmtrain python=3.11 -y
conda activate llmtrain
# 先安裝和 GPU 驅動相容的 torch。nvidia-smi 右上角的 "CUDA Version" 是驅動支援的最高版本，
# torch 的 CUDA 版本不能比它新，否則會出現 "NVIDIA driver on your system is too old"。
# 國網 Nano5 的驅動是 CUDA 12.4，用這行（cu124 最新只到 torch 2.6.0）：
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
# 驅動是 12.6 以上的機器，可改用 cu126 / cu128，見 https://pytorch.org/get-started/locally/
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 最後必須是 True
pip install -e ".[test]"
python -m pytest -q   # 應該全部通過
```

LLaMA-Factory 已經內建在 `src/llamafactory/`（從上游 commit `8bf4811` 複製後自己維護，見 [THIRD_PARTY.md](THIRD_PARTY.md)），所以不需要另外安裝。`pip install -e .` 會一起安裝 `llmtrain` 和 `llamafactory` 兩個套件，以及它們需要的套件：transformers 5.5–5.8、peft、trl、bitsandbytes，還有預測時需要的 `jieba`、`nltk`、`rouge-chinese`。`llamafactory-cli` 指令也由這一步提供。

### 用 uv 安裝（沒有 conda 的工作站）

需要 [uv](https://docs.astral.sh/uv/) 0.6.9 以上（沒有的話：`curl -LsSf https://astral.sh/uv/install.sh | sh`）。`scripts/setup_uv.sh` 會在 repo 裡建立 `.venv`（Python 3.11），依驅動版本裝上對應 CUDA 的 torch，再裝這個專案和測試：

```bash
git clone https://github.com/darren2147483647/LLMtrain.git
cd LLMtrain
bash scripts/setup_uv.sh cu124    # 依驅動挑 CUDA 版本，見下面；torch 必須 2.6 以上
source .venv/bin/activate         # 之後的 python -m llmtrain.run ... 都在這個環境裡執行
```

- 腳本最後會印出 GPU、torch 版本、`torch.cuda.is_available()`，並跑一次測試。
- **不要用 `uv sync` 或 `uv run`：** 它們會照 PyPI 重新解析 torch，可能換掉對應 CUDA 的版本。進入 `.venv` 後直接用 `python`。
- 要加裝套件時用 `uv pip install --torch-backend auto <套件>`，torch 才不會被換掉。
- **有好幾張 GPU、和別人共用的機器，一定要先設定 `export CUDA_VISIBLE_DEVICES=<空的那張>`。** LLaMA-Factory 看到不只一張 GPU 時，會自動用 torchrun 在每一張上都開一個訓練程序（DDP），會用到別人正在用的卡，或是不支援 bf16 的舊卡（例如 RTX 2080 Ti）。用 `nvidia-smi` 找記憶體用量接近 0 的那張。**同時要設 `export CUDA_DEVICE_ORDER=PCI_BUS_ID`：** CUDA 預設把最快的卡排成 0 號，和 `nvidia-smi` 的編號不同（cuda3 上 `nvidia-smi` 的 0 號是 3090，torch 的 0 號卻是 4090），不設的話 `CUDA_VISIBLE_DEVICES` 會選到別張卡。機器上有 RTX 40 系列的卡（cuda3 有 4090）時，accelerate 會檢查整台機器的卡而不是只看你選的那張，沒設 `export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 就會在開始前報 `NotImplementedError: Using RTX 4000 series ...`；單卡訓練不需要卡和卡之間的通訊，設了沒有影響。
- **CUDA 版本：** 驅動 550 以上可用 `auto`（uv 依驅動自動挑）或 `cu126`、`cu128`。驅動只支援到 CUDA 12.2（例如 535 版）時，`auto` 不一定挑得到合適的版本：挑到 `cu121` 就是 torch 2.5.1，而 transformers 5.x 在 torch 2.6 以下不讓 `torch.load` 執行（CVE-2025-32434），`--resume` 接續訓練會失敗。所以這種驅動用 `cu124`（torch 2.6，和國網相同，靠 CUDA 12 的小版本相容性執行）。腳本會檢查 torch 版本，低於 2.6 就停下並提示。
- 沒有 Slurm 的機器，後面所有 `sbatch swork.sh <指令>` 都直接執行 `<指令>`；跑很久的工作用 `nohup <指令> > logs/<名稱>.log 2>&1 &` 放到背景，或在 `tmux` 裡執行，斷線也不會停。

### 從舊版升級（2026-11-28 之前裝過的環境）

舊版是從 GitHub 另外安裝上游的 LLaMA-Factory。升級時要先移除它，否則 Python 可能載入舊的那份，範本的修正就不會生效。安裝套件不需要 GPU，可以直接在登入節點執行：

```bash
cd ~/LLMtrain && git pull
~/.conda/envs/llmtrain/bin/python -m pip uninstall -y llamafactory
~/.conda/envs/llmtrain/bin/python -m pip install -e ".[test]"
~/.conda/envs/llmtrain/bin/python -c "import llamafactory; print(llamafactory.__file__)"   # 必須是 ~/LLMtrain/src/llamafactory/__init__.py
command -v llamafactory-cli                                                               # 必須是 ~/.conda/envs/llmtrain/bin/llamafactory-cli
```

套件的版本範圍和舊版相同，所以已經裝好的 torch、transformers 等不會被更動。測試要用 GPU 節點跑（範本測試會載入 torch），所以用 `sbatch swork.sh python -m pytest -q` 送出。

裝套件時用 `python -m pip install ...`，確保裝進目前這個 Python 所屬的環境；直接打 `pip` 可能會用到別的環境的 pip。

## 2. 準備資料（第一次約 1 小時）

```bash
python -m llmtrain.prepare --out data/mmqa
```

- 這一步會從 Hugging Face 讀取 QA 團隊審核過的 `A_final`、`B_final`、`AB_final` 三組問答，並下載 B 和 AB 組的維基圖片（每秒約 1 張）。
- 切分：團隊已經切好 train / test / held_out，我們再把 train 的文件隨機取 10% 當驗證集（val），用來挑 checkpoint。輸出四個切分：
  - `mmqa_train`、`mmqa_val`：訓練和挑 checkpoint 用；
  - `mmqa_test`：團隊挑的測試題，**團隊註明還在人工檢查、可能會改**，正式分數要等定案；
  - `mmqa_held_out`：和 test 在同一批文件上的其他題目，**不能拿來訓練**，可以當補充的評估集。
- 中斷後重跑同一個指令即可，已經下載的圖片不會重新下載。
- 完成後會印出：
  - 各切分的文件數和筆數，以及各題型的筆數；
  - 因為圖片下載失敗而被排除的筆數；
  - 各組的文字 token 長度分佈（p50 / p90 / p99 / max）。
- 下載失敗的圖片清單、資料集版本和切分結果，都記錄在 `data/mmqa/manifest.json`。
- 每筆資料都有一個 `id`（例如 `test-00042`），`.meta.jsonl` 的同一題也有相同的 `id`。LLaMA-Factory 會把它原樣寫進預測檔，評分時用它對題。

**重新產生資料時，用同一個資料集版本：** 不指定 `--revision` 時會讀 Hugging Face 上最新的版本，資料集如果更新過，切分就會不同，和之前的基準不能比較。版本記在 `manifest.json` 裡：

```bash
REV=$(python -c "import json; print(json.load(open('data/mmqa/manifest.json'))['source']['revision'])")
python -m llmtrain.prepare --out data/mmqa --revision $REV
```

版本和 seed 相同時，切分和每個切分裡的順序都和上次一樣。

**決定 `cutoff_len`：** token 長度統計只算文字，不含圖片 token。如果 p99 加上圖片 token 數接近或超過 4096，就調高訓練和預測設定檔（例如 `configs/train_gemma4_31b_qlora.yaml` 和 `configs/predict_gemma4_31b.yaml`）裡的 `cutoff_len`。

## 3. 冒煙測試（幾分鐘）

這一步用極小的模型 LFM2.5-VL-1.6B 跑 12 步，確認整條流程能跑通，再開始花 GPU 時間訓練主模型。

```bash
python -m llmtrain.run train configs/smoke_lfm25vl_qlora.yaml --data data/mmqa
```

確認以下幾點：

- 訓練跑完沒有錯誤，log 中有評估 loss（`eval_loss`）。
- `runs/LFM2.5-VL-1.6B-<日期時間>/` 裡有：
  - 最多 3 個 `checkpoint-*` 資料夾；
  - 最終的 adapter（`adapter_model.safetensors`）；
  - 當次的設定 `config-*.yaml`、資料清單 `data_manifest.json`，以及執行過的指令 `commands.txt`。
- **續訓：** 訓練中途按 Ctrl+C 中斷，再執行

  ```bash
  python -m llmtrain.run train configs/smoke_lfm25vl_qlora.yaml --data data/mmqa --resume runs/LFM2.5-VL-1.6B-<日期時間>
  ```

  log 應該顯示 `Resuming training from ...checkpoint-*`。

**冒煙模型只用來測試訓練，不能用來測試預測。** 這個 LLaMA-Factory 版本在 LFM2-VL 產生答案時，會把 `image_rows` / `image_cols` / `image_sizes` 傳給 `generate()`，transformers 會以 `The following model_kwargs are not used by the model` 報錯。預測和評分流程在步驟 4 用 Gemma 4 E4B 驗證。

**主模型（2026-12-09 起）是 Gemma 4 31B**（`configs/*_gemma4_31b*.yaml`）。E4B 的設定檔（`configs/*_gemma4_e4b*.yaml`）留著，用來重現第一輪或做對照；以下指令把 `31b` 換成 `e4b` 就是 E4B。31B 在 24 GB 的 GPU 上一律加 `--profile small`，原因見最後的「換成更大的模型」。

## 4. 基準：未微調的 Gemma 4 31B

```bash
python -m llmtrain.run predict configs/predict_gemma4_31b.yaml --data data/mmqa
```

**先做快速測試：** 在指令後面加上 `max_samples=48`，只評測試集的前 48 題。資料已經打亂，所以組別是混合的。用這次的實際速度，估計跑完 792 題需要多久，再決定 `swork.sh` 的時間上限。LLaMA-Factory 要等全部跑完才寫出預測，如果中途因為時間到而被取消，會什麼都沒留下。

在 Nano5 上用 `sbatch` 送出，partition 用 `normal`、時間設 3 小時。第一次執行會先下載模型（31B 約 62 GB，E4B 約 16 GB）。

完成時會印出 `scored 792 predictions ...` 和各項指標（指標的意義見步驟 6）。輸出在 `runs/predict-gemma-4-31B-it-base-<日期時間>/metrics.json`，這就是之後要比較的基準。

失敗時，log 最後幾行只是 `run.py` 回報「LLaMA-Factory 失敗了」，真正的原因在前面：

```bash
grep -n -E "Error|error:" logs/<log 檔> | grep -v CalledProcessError | head -n 5
```

## 5. 主訓練

```bash
python -m llmtrain.run train configs/train_gemma4_31b_qlora.yaml --data data/mmqa --profile small
```

- 3 個 epoch。訓練前（第 0 步）先算一次評估 loss，之後每 10% 的總步數存一個 checkpoint 並算一次評估 loss，全部保留；結束時 run 資料夾另存評估 loss 最低的 adapter。
- 中斷後用 `--resume runs/gemma-4-31B-it-<日期時間>` 繼續訓練。
- `plot_loss: true` 會在 run 資料夾中產生 loss 曲線圖。

**`--profile`：GPU 小的機器用 `small`。** 預設是 `large`。

| | `large`（預設） | `small` |
|---|---|---|
| 訓練 batch | 設定檔的 batch（給 80 GB 的 H100） | 一次 1 題，累積 8 題的梯度更新一次，學習率 1e-4（第一輪的設定） |
| 評估 loss 時 | 設定檔的 `per_device_eval_batch_size` | 一次 1 題 |
| `sweep` 產生答案 | 一次 16 題 | 一次 1 題 |

```bash
python -m llmtrain.run train configs/train_gemma4_31b_qlora.yaml --data data/mmqa --profile small
python -m llmtrain.run sweep configs/predict_gemma4_31b.yaml --data data/mmqa --run runs/<run> --profile small
```

**`--split-model`：一張卡放不下時，把模型切到幾張卡上。** 31B 在一張 24 GB 的卡上，光 4-bit 權重就佔約 17 GB，剩下的空間不夠放長題目的 logits（詞表 262k，每個 token 的 fp32 logits 佔 1 MiB），`small` 也會 OOM。`--split-model` 讓單一 process 把模型的層平均分到 `CUDA_VISIBLE_DEVICES` 的每張卡上（每張卡輪流算，所以不會比一張卡快）。沒有它的話，`llamafactory-cli` 看到兩張卡就會啟動 torchrun，每張卡各放一份完整模型，反而更放不下。

在沒有排程器的實驗室工作站（cuda3）上，先用 `nvidia-smi` 找空的卡，再從 repo 根目錄用 `.` 載入 `scripts/cuda3_env.sh`（啟用 .venv、設定 GPU 與各項環境變數）：

```bash
GPUS=0,1 . scripts/cuda3_env.sh   # 兩張空的卡；印出的 CUDA_VISIBLE_DEVICES 要確認
python -m llmtrain.run train configs/train_gemma4_31b_qlora.yaml --data data/mmqa --profile small --split-model
```

命令列上另外寫的 `key=value`、`--batch` 優先於 profile。8 GB 左右的 GPU 仍可能放不下，這時再照下面「VRAM 不夠時」調低 `image_max_pixels`、`cutoff_len`。`small` 只改 batch，不改資料和模型，所以結果仍可和 `large` 比較，只是 batch 大小不同。

**用 W&B 監控：** 設定檔是 `report_to: wandb`，loss、學習率和 GPU 使用率、記憶體、功耗都會即時傳到 W&B，可以從網頁看訓練有沒有讓 GPU 滿載。第一次使用前，在登入節點上做一次：

```bash
conda activate llmtrain
pip install wandb
wandb login   # 貼上 https://wandb.ai/authorize 的 API key；存在 ~/.netrc，不要放進 repo
```

- W&B 的專案是 `llmtrain`，每次訓練的名稱就是 run 資料夾的名稱。要換專案，送出前設定 `export WANDB_PROJECT=<名稱>`。
- entity（W&B 的帳號或團隊）不寫在 repo 裡：沒設定時用 `wandb login` 帳號的預設 entity。要記到團隊下，在 `~/.bashrc` 加上 `export WANDB_ENTITY=<團隊名稱>`。
- 每個 run 的 Notes 會寫上資料集和版本（取自資料夾的 `manifest.json`），config 裡有 LLaMA-Factory 的全部參數。
- W&B 的本機檔案寫在 run 資料夾裡。
- 不想用 W&B 時，在指令後面加上 `report_to=none`。`evalloss` 一律不送 W&B。

**VRAM 不夠時**，依序嘗試以下調整。可以直接改設定檔，也可以在指令後面加上 `key=value` 臨時覆寫：

1. 調低 `image_max_pixels`，例如 `image_max_pixels=262144`；
2. 調低 `cutoff_len`；
3. 調低 `lora_rank`。

調整後的參數會記錄在 run 資料夾的 `commands.txt`。

**`key=value` 的值照 YAML 解讀：** LLaMA-Factory 用 OmegaConf 讀命令列的覆寫值，`no`、`yes`、`off`、`on` 會變成布林值。要傳字串就加引號，例如 `eval_strategy=\"no\"`（放在 `bash -c '...'` 裡時就這樣寫）。2026-12-02 的 batch 測試（513195）就是因為 `eval_strategy=no` 被讀成 False 而失敗。

**checkpoint 存在哪裡、哪些可以刪：** 每個 checkpoint 是 run 資料夾裡的 `checkpoint-<步數>/`；run 資料夾本身（`runs/gemma-4-E4B-it-<日期時間>/`）另外存一份訓練結束時採用的 adapter。每個 checkpoint 裡有：

| 檔案 | 用途 | 訓練完成後 |
|---|---|---|
| `adapter_model.safetensors`、`adapter_config.json` | LoRA 權重本身，`sweep`、`predict --adapter`、`export` 都只用這兩個 | 保留 |
| `optimizer.pt` | AdamW 的狀態，約是權重的兩倍大，checkpoint 裡最大的檔案 | 只有 `--resume` 接續訓練才需要，可以刪 |
| `scheduler.pt`、`rng_state.pth`、`training_args.bin` | 接續訓練用 | 可以刪 |
| `trainer_state.json` | 到這一步為止的 loss 紀錄 | 保留（很小） |
| tokenizer 和 processor 的檔案 | 每個 checkpoint 都存一份相同的 | 可以刪，載入時用基礎模型的 |

訓練確定不再接續之後，可以這樣清掉接續訓練用的檔案（先用 `du -sh runs/<run>/checkpoint-*` 看大小）：

```bash
rm runs/<run>/checkpoint-*/{optimizer.pt,scheduler.pt,rng_state.pth}
```

## 6. 評估微調後的模型

```bash
python -m llmtrain.run predict configs/predict_gemma4_31b.yaml --data data/mmqa --adapter runs/gemma-4-31B-it-<日期時間>
```

把產生的 `metrics.json` 和步驟 4 的基準比較。

每個指標各自報告，不合併成一個總分，避免某一項很好而掩蓋了另一項很差。所有指標都在 0～1 之間。

| 指標 | 意義 | 期望 |
|---|---|---|
| `char_f1` | 預測與參考答案的字元級 F1，不管順序；回答成簡體字也會被扣分 | 高於基準 |
| `bleu_4` | 以字元計算的 BLEU-4，考慮順序 | 高於基準 |
| `rouge_1` / `rouge_2` / `rouge_l` | 以 jieba 斷詞計算的 ROUGE F 值，用 jieba 官方對繁體支援較好的詞典 `dict.txt.big`；`rouge_l` 看最長的共同子序列 | 高於基準 |
| `tfidf_cosine` | 逐字的 TF-IDF 向量 cosine，IDF 固定用訓練集的參考答案（`mmqa_train.meta.jsonl`）。會壓低答案裡常見的字，包括「有」「沒」和拒答句，所以這類錯誤扣分較少。僅供參考 | 高於基準 |
| `semantic_similarity` | 預測和參考答案的 embedding cosine（`intfloat/multilingual-e5-large`）；唯一能認出同義改寫的指標，但對數字錯誤或否定不敏感。數值集中在約 0.7～1.0，只適合拿來比較 | 高於基準 |
| `answer_short_recall` | 參考要點（`answer_short`）的字元有多少出現在預測中 | 高於基準 |
| `refusal_rate_unanswerable` | 無法回答題中，模型拒答的比例 | 越高越好 |
| `false_refusal_rate_answerable` | 可回答題中，模型誤拒答的比例 | 越低越好 |

BLEU 的算法和 LLaMA-Factory 相同，所以 `overall` 的 `bleu_4` 應該和 run 資料夾裡 `predict_results.json` 的 BLEU-4 一致（那裡用 0～100 表示，而且沒有拆組別）。ROUGE 不再一致：LLaMA-Factory 用 jieba 預設的詞典（以簡體語料為主），我們從 2026-12-02 起改用 `dict.txt.big`。

**jieba 詞典：** 第一次評分時會從 jieba 的 GitHub（固定的 commit）下載 `dict.txt.big`（約 8.6 MB）到 `~/.cache/llmtrain/`，檢查 sha256 後才使用，之後直接讀快取。計算節點連不上 GitHub 時評分會失敗，但預測檔已經寫好，之後可以用 `llmtrain.scoring` 或 `llmtrain.rescore` 重新評分。

`metrics.json` 裡還有依組別（`by_group`：A / B / AB）和題型（`by_qtype`）拆開的指標。

預測和參考資料用 `id` 對題，不靠行號。如果有題目沒被預測到（例如 LLaMA-Factory 丟掉了格式不合的樣本）、預測了不在參考資料裡的題目，或者同一題出現兩次，評分會直接報錯，並列出是哪幾個 `id`。

`row_scores.jsonl` 列出每一題的 `id`、所有指標，以及預測和參考答案。可以用來找出指標互相矛盾的題目，例如 `semantic_similarity` 很高但 `char_f1` 很低的答案，通常是換句話說或簡體字。

**semantic_similarity 的模型：** 第一次執行會下載約 2.2 GB。下載或載入失敗時，預測工作不會失敗，只是少了這一項，並印出 `warning: semantic_similarity skipped`。不需要這一項時，在指令後面加上 `--no-semantic`。

**tfidf_cosine 的語料：** 評分時會讀取和 `--meta` 同一個資料夾裡的 `mmqa_train.meta.jsonl`。找不到時，這一項是 null，並印出 `warning: tfidf_cosine skipped`。

**重新評分：** 想補上 `semantic_similarity` 或 `tfidf_cosine`，或評分方式改了的時候，不需要重跑預測，只要重新評分。預測檔必須有 `id`：2026-11-29 之前跑的預測沒有 `id`，不能用現在的程式重新評分。這一步會用到 embedding 模型，所以也要用 `sbatch` 送出：

```bash
sbatch swork.sh python -m llmtrain.scoring --predictions runs/<預測資料夾>/generated_predictions.jsonl \
    --meta data/mmqa/mmqa_test.meta.jsonl --out runs/<預測資料夾>/metrics.json
```

**一次重新評分所有預測：** `llmtrain.rescore` 會找出 `runs/predict-*/` 裡預測數和 meta 相同的資料夾，全部重新評分，結果寫到各自的 `rescore-<tag>/`，不動原本的 `metrics.json`。題數不同的（例如 `max_samples` 的試跑）會略過。2026-11-29 之前的預測沒有 `id`，會按行號補上，寫成 `rescore-<tag>/` 裡的副本。embedding 模型只載入一次：

```bash
sbatch swork.sh python -m llmtrain.rescore --meta data/mmqa/mmqa_test.meta.jsonl --tag <日期>
```

**評估某個 checkpoint：** `--adapter` 也可以指向 run 資料夾裡的 `checkpoint-N`，輸出資料夾會叫 `predict-<run>-checkpoint-N-<時間>`。加上 `eval_dataset=mmqa_val`，就改成用評估集算分數。

**只算 eval_loss：** `evalloss` 用訓練設定檔，在評估集上算 eval_loss，算法和訓練中的定期評估相同，但不訓練。不加 `--adapter` 就是訓練前的模型，可以當作 loss 曲線的第 0 步：

```bash
python -m llmtrain.run evalloss configs/train_gemma4_31b_qlora.yaml --data data/mmqa [--adapter runs/<run>/checkpoint-N]
```

**評估每個 checkpoint 並畫圖（sweep）：** 訓練會保留每一個 checkpoint（總步數的每 10% 一個）。`sweep` 用評估集的題目，讓第 0 步（未微調的模型）和每個 checkpoint 各產生一次答案、算全部指標，最後畫出指標對訓練步數的圖：

```bash
sbatch swork.sh python -m llmtrain.run sweep configs/predict_gemma4_31b.yaml --data data/mmqa --run runs/<run 資料夾> --profile small
```

- 輸出在 `runs/sweep-<run>-<日期時間>/`：`sweep.json`（每個點的指標、預測資料夾，以及訓練時的 loss 紀錄）和 `sweep.png`（上：各指標對步數；下：每次紀錄的訓練 loss 和 eval_loss）。
- 每個點產生的答案（`generated_predictions.jsonl`）和逐題分數照常留在各自的 `runs/predict-...` 資料夾，之後可以交給 LLM 裁判。
- `--batch`（`large` 預設 16、`small` 預設 1）一次產生幾題的答案；一次 16 題，比一次 1 題快很多；左側補齊（left padding）可能讓 greedy 的結果和一次 1 題時略有不同，所以同一張圖裡的點都用同一個 batch 大小。
- `--split test` 或 `--split held_out` 改用測試集或 held_out（挑選 checkpoint 時不要用）。

**LLM 裁判（還沒接上）：** 本地跑裁判模型太貴，2026-12-09 起 `sweep` 不跑裁判，只保留產生的答案。`llmtrain.judge` 留著評分標準（prompt）、判定的解析和統計；之後決定用哪個 API，再補上呼叫 API 的那一段，對保留下來的 `generated_predictions.jsonl` 評分。裁判看不到圖片和原始文件，只判斷回答和參考答案的意思是否相符。

## 7. 匯出完整模型

```bash
python -m llmtrain.run export configs/export_gemma4_31b.yaml --adapter runs/gemma-4-31B-it-<日期時間>
```

這一步會把 adapter 合併進 bf16 基礎模型，輸出到 `runs/gemma-4-31B-it-<日期時間>/merged/`。合併在 CPU 上做，31B 要約 62 GB 的可用 RAM，輸出也約 62 GB。

## 換成更大的模型（Gemma 4 31B）

`configs/train_gemma4_31b_qlora.yaml`、`configs/predict_gemma4_31b.yaml`、`configs/export_gemma4_31b.yaml` 和 E4B 的設定只差模型（`google/gemma-4-31B-it`）、範本（`gemma4`）和評估 batch（1）。資料、prompt、訓練排程都相同，所以結果可以直接和 E4B 比較。

**範本：** 31B（和 26B-A4B）官方的 chat template 在不思考模式下，生成提示是 `<|turn>model
<|channel>thought
<channel|>`，多一個空的思考區塊；E4B 沒有。所以 `gemma4` 範本用 `Gemma4LargeTemplate`（2026-12-09 補上），把這個空區塊放在 prompt 裡、不算 loss，訓練和預測都和官方格式一致。

**在一張 24 GB 的 GPU 上（例如 RTX 3090、A5000）：** 以下是從模型的 config 算出來的估計，還沒實測。

| 項目 | 約略大小 |
|---|---|
| 60 層的線性層，4-bit | 約 15 GB |
| embedding（262,144 × 5,376，維持 bf16） | 約 2.8 GB |
| 視覺模型（維持 bf16） | 約 0.8 GB |
| LoRA（rank 16，約 1.2 億個參數）的權重、梯度、AdamW 狀態，fp32 | 約 2 GB |
| **合計（還沒算 activation）** | **約 21 GB** |

剩下約 3 GB 給 activation，batch 只能 1。這份資料的文字最長約 950 token，加上圖片約 1,000～2,000 token，應該勉強放得下，最長的幾題可能會 OOM。所以：

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # 編號和 nvidia-smi 一致
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1   # 機器上有 RTX 40 系列時 accelerate 要求
export CUDA_VISIBLE_DEVICES=0      # 只用一張空的 24 GB GPU，見步驟 1「用 uv 安裝」
python -m llmtrain.run train configs/train_gemma4_31b_qlora.yaml --data data/mmqa --profile small   max_steps=20 eval_strategy=\"no\" save_strategy=\"no\" eval_on_start=false load_best_model_at_end=false   skip_memory_metrics=false report_to=none
```

- 放得下：拿掉 `max_steps` 之後的參數，用 `--profile small` 正式訓練；`sweep` 也加 `--profile small`。
- OOM：依序試 `image_max_pixels=262144`、`lora_rank=8`、`cutoff_len=2048`。還是不行，就要用多張 GPU 的 FSDP + QLoRA（LLaMA-Factory 的 `examples/extras/fsdp_qlora`，把 4-bit 權重分散到 2～3 張卡），`llmtrain.run` 目前還不支援，要另外加。
- 速度：計算量約是 E4B 的 6～8 倍，3090 又比 H100 慢很多，完整訓練可能要好幾天。

**Gemma 4 26B-A4B 不行：** transformers 5.5 把它的 128 個 experts 存成合併的 3D 參數（`Gemma4TextExperts.gate_up_proj` / `down_proj`，不是 `nn.Linear`）。bitsandbytes 只量化 `nn.Linear`，所以這部分約 228 億個參數維持 bf16，約 46 GB，一張 24 GB 放不下；LoRA 的 `lora_target: all` 也碰不到 experts。

**Gemma 4 12B 目前不能用。** 它的模型類型是 `gemma4_unified`，transformers 要到 main 分支才有，而 LLaMA-Factory 只允許到 transformers 5.8.0。
