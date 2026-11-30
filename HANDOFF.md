# 交接：繁中多模態問答 QLoRA 訓練

最後更新：2026-11-30。完整經過見 [WORKLOG.md](WORKLOG.md)，操作步驟見 [RUNBOOK.md](RUNBOOK.md)。

## 現在的狀態

程式、設定和測試都在 `main`。在國網 Nano5 上已經完成：安裝、資料準備、冒煙測試的訓練和續訓、未微調 E4B 的基準評估、主訓練、微調後模型的測試集評估。**還沒有匯出完整模型。**

| 步驟（RUNBOOK） | 狀態 | 結果 |
|---|---|---|
| 1. 安裝 | ✅ | torch 2.6.0+cu124；42 個測試通過 |
| 2. 準備資料 | ✅ | 7,945 筆，圖片失敗 0，輸出在 `~/LLMtrain/data/mmqa` |
| 3. 冒煙測試訓練、續訓 | ✅ | `runs/LFM2.5-VL-1.6B-20261118-105455`，最佳 `checkpoint-12`（eval_loss 0.803） |
| 3. 冒煙測試預測 | ❌ 不做 | LFM2-VL 的預測在 LLaMA-Factory 中不能用（見下方「已知問題」） |
| 4. 基準評估（Gemma 4 E4B） | ✅ | 工作 507342，32 分鐘；char_f1 0.567，誤拒答 9.1%（分數見 WORKLOG） |
| 5. 主訓練 | ✅ | 工作 508245，3 小時 54 分；最好的是第 1,400 步（eval_loss 0.524），第 3 個 epoch 過擬合 |
| 6. 評估微調後的模型 | ✅ | 工作 508876；char_f1 0.567 → 0.718，誤拒答 58 → 1 題（見 WORKLOG） |
| **7. 匯出** | **⬜ 下一步** | |

## 在 Nano5 上的工作方式

- **所有工作都用 `sbatch swork.sh <指令>` 送出**，不加其他 sbatch 選項。Slurm 的設定寫在 `swork.sh` 的 `#SBATCH` 裡：目前是 `normal` partition、3 小時、1 張 GPU。只有在工作真的需要更長時間時，才去改 `swork.sh` 的時間上限。
- 輸出在 `logs/swork_<工作編號>.log`。開頭會記錄節點、時間上限、使用的 Python 和完整指令，用來分辨是哪個工作。
- **tunnel 只用來編輯和刪除檔案，不用來執行工作。** 指令可以從 SSH 的登入節點送出。
- 送出之後執行一次 `squeue -u $USER` 或 `sh scheck.sh`，確認沒有重複送出。之前曾經同時跑了兩個 tunnel，也重複送出過兩個基準評估。
- **策略：** 先用 Gemma 4 E4B（或更小的模型）確認流程可行、微調確實有幫助，之後才考慮換更大的模型。

## 基準評估（已完成）

完整經過見 WORKLOG 2026-11-28：
- 第一次（479091）3 小時超時，每題 22.7 秒；
- 根本原因是 LLaMA-Factory 的 `gemma4n` 範本把 `<|think|>` 寫死，E4B 每題都用英文寫 1,000 字以上的推理（#11）；
- 把 LLaMA-Factory 改為內建並修正範本（#12），驗證後（#13）重跑完整的 792 題（#14，工作 507342），只花 31 分鐘。

**基準分數**在 WORKLOG「完整基準評估」那一節，分成全部和 A / B / AB 三組。微調後的模型就和這組數字比較。

## 下一個工作

**微調的效果已經確認**（#17）：每一組、每一項指標都進步或持平；AB 組進步最多，B 組現在最弱。完整的比較表在 WORKLOG「微調後的測試集評估」。

可以做的事（還沒決定）：
- **匯出完整模型**（RUNBOOK 步驟 7，#7 的最後一項）：把 adapter 合併進 bf16 的基礎模型。合併後預測可能會變快：微調後每題 4.56 秒，基準是 2.35 秒，推測是沒合併的 LoRA 拖慢了速度，還沒驗證。
- **分析 B 組剩下的錯誤**：用 `runs/predict-gemma-4-E4B-it-20261129-173830-20261130-012132/row_scores.jsonl`。
- **重新訓練 2 個 epoch：** 只會省時間。最好的 checkpoint 本來就在 epoch 1.76，效果應該差不多。

**主訓練的結果**在 WORKLOG「主訓練完成」那一節。重點是第 3 個 epoch 過擬合；之後要重新訓練時，改成 2 個 epoch 就夠了。

**節點問題：** 508168 被分配到 hgpn05，Slurm 有分配 GPU，但 torch 看不到。重送到 hgpn19 就正常了。`swork.sh` 現在會在開頭印出 GPU 型號、驅動版本，以及 GPU 是否可用；再遇到這種情況，看 log 開頭就知道是不是節點的問題。

**每個要在 Nano5 上跑的工作，都先開一支 GitHub 工單**，在工單上記錄 Job ID。

**失敗時：** log 最後幾行只是 `run.py` 的 `CalledProcessError`，真正的原因在前面：

```bash
grep -n -E "Error|error:" logs/swork_<工作編號>.log | grep -v CalledProcessError | head -n 5
```

## 不在 repo 裡的檔案

**只在本機和工作站：** `vscode_tunnel.sh`、`prepare_data.sh`、`swork.sh`。它們含有計畫代碼和 email，所以列在 `.gitignore`，不推送到 GitHub。這個 repo 是公開的，不要把它們 commit 進去。

**只在工作站：**
- `data/mmqa/`：資料和約 2,000 張圖片；
- `runs/`：訓練和預測的輸出；
- `logs/`：Slurm 工作的 log。

這些都在 `.gitignore` 裡。重要的數字記在 WORKLOG 裡就好，檔案本身不需要推送。

## 已知問題和注意事項

- **torch：** Nano5 的驅動是 CUDA 12.4，只能用 `torch==2.6.0` 的 cu124 版本。
- **安裝套件：** 用 `~/.conda/envs/llmtrain/bin/python -m pip install ...`，只打 `pip` 曾經裝到別的環境。
- **LFM2-VL 不能產生答案：** 錯誤是 `model_kwargs are not used by the model: ['image_rows', 'image_cols', 'image_sizes']`，原因是 LLaMA-Factory 支援不完整。冒煙模型只用來測試訓練。
- **Gemma 4 12B 不能用：** 它的模型類型是 `gemma4_unified`，LLaMA-Factory 允許的 transformers 版本（最高 5.8.0）不支援。要升級模型時，改用同為 `gemma4` 類型的 26B-A4B 或 31B，只需要改設定檔。
- **LLaMA-Factory 已經內建，由我們自己維護：** 上面 LFM2-VL 和 12B 的問題，現在都可以直接改 `src/llamafactory/` 來修。每個改動都要記在 THIRD_PARTY.md 的修改紀錄裡。
- **換成 26B-A4B 或 31B 時要注意：** Gemma 4 的 model card 說明，除了 E2B 和 E4B 以外的模型，即使關閉思考，回答時也會先輸出一個空的思考區塊 `<|channel>thought\n<channel|>`。目前的範本是依照 E4B 的格式寫的（不加這個區塊）。換模型前，要先確認訓練的目標答案要不要包含這個區塊。
- **tunnel 只用來編輯和短時間的測試：** 最長 2 小時，常常斷線。關掉介面不會停止計費，用完要 `scancel`。
- **Slurm 的寄信通知目前收不到：** 還沒確認原因。查看工作狀態用 `sh scheck.sh`。
- **`warmup_ratio is deprecated` 警告：** 不影響訓練，可以忽略。

## Issue 狀態

- **#2、#3、#4、#5：** 已完成並關閉。
- **#6、#9～#15：** 已完成並關閉（預測和評分的串接、評分指標、基準評估超時的分析、內建 LLaMA-Factory 和範本修正、完整基準評估、預測檔帶 id）。
- **#7：主訓練、匯出、操作說明。** 等主訓練跑完才能驗證。
- **#1：** 規格本身，保持開啟，直到 #6 和 #7 都完成。

## 中途做出的決定

詳細原因見 #1 的留言。

- 主模型從 Gemma 4 12B 改為 **Gemma 4 E4B**。
- `answer_short` 的評分改用**字元召回率**，不用「是否命中」。
- 資料準備會打亂每個切分裡的資料順序，因為 LLaMA-Factory 的 `max_samples` 只取前 N 筆。
- 圖片下載原圖；工作站的空間足夠。
