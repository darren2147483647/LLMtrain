# 工作紀錄

## 2026-11-11

### 目標

用 LLaMA-Factory 微調一個繁體中文多模態問答模型：給模型一份資料（文字、圖片或兩者）和一個問題，模型只根據這份資料回答；資料中沒有答案時要明確拒答。模型不需要檢索能力。本地只負責建構程式和設定，實際訓練在遠端工作站執行。

### 已確定的決定

| 項目 | 決定 |
|---|---|
| 模型 | Gemma 4 E4B（`google/gemma-4-E4B-it`）。原本選 Gemma 4 12B，因 transformers 不支援而更換（見下方「下午」段落）。之後可能換成更大的模型，只需改設定檔 |
| 方法 | QLoRA（4-bit 量化，只訓練 LoRA adapter） |
| 不使用的模型 | 中國模型（Qwen、InternVL、GLM 等）不能作為被訓練的模型；訓練資料中有部分內容由 Qwen 生成是允許的 |
| 訓練資料 | `ysh1257/multimodal-ir-zh-tw-qa` 的 A（純文字）、B（圖片）、AB（文字＋圖片）三組，共約 7,945 筆 |
| 無法回答題 | 保留在訓練資料中，讓模型學會拒答 |
| B 組提示詞 | 放標題和圖片說明 |
| 干擾文件 | 暫時不放 |
| 切分 | 訓練／評估／測試＝8/1/1，按文件（`doc_id`）切分，同一份文件不會同時出現在訓練和測試 |
| 依賴管理 | `pyproject.toml`（LLaMA-Factory 本身沒有 `requirements.txt`） |
| 圖片 | 先假設工作站可以存取維基圖片 |

### 研究發現

- A、B、AB 分別是純文字、圖片、文字＋圖片，與原本的猜測一致；第三組的名稱是 `AB`。
- 兩個資料集都沒有圖片檔，只有維基的圖片網址，訓練前要先下載。維基限制大約每秒 1 張。
- B 組全部 1,926 筆都有圖片網址，資料集的 `image_missing` 欄位全部為 `False`，沒有發現漏放圖片的情況。
- 問答資料由 `claude-haiku-5-5` 生成；語料庫的部分圖片說明由 Qwen3-VL 生成。
- Llama 3.2 Vision 只支援英文的圖文輸入，不適用。
- Gemma 4 預設會開啟「思考模式」，訓練時必須關閉，否則每個答案前都會被加上空的思考標記。

詳細的來源和比較記錄在 [research/llamafactory-multimodal-zhtw.md](research/llamafactory-multimodal-zhtw.md)。

### 規格和工作項目

完整的訓練計畫寫在 GitHub issue [#1](https://github.com/darren2147483647/LLMtrain/issues/1)，包含模型、方法、訓練架構、各組別的輸入與輸出欄位、checkpoint 保存方式和預期結果。

計畫拆成 6 個工作項目：

| Issue | 內容 | 需要先完成 | 狀態 |
|---|---|---|---|
| [#2](https://github.com/darren2147483647/LLMtrain/issues/2) | 專案骨架＋A 組資料準備 | — | 完成，待合併 |
| [#3](https://github.com/darren2147483647/LLMtrain/issues/3) | 圖片下載＋B / AB 組資料準備 | #2 | 完成，待合併 |
| [#4](https://github.com/darren2147483647/LLMtrain/issues/4) | 評估評分 | #2 | 完成，待合併 |
| [#5](https://github.com/darren2147483647/LLMtrain/issues/5) | 冒煙測試訓練＋checkpoint 保存 | #3 | 程式和設定完成，待工作站執行 |
| [#6](https://github.com/darren2147483647/LLMtrain/issues/6) | 預測＋評估串接（基準流程） | #4、#5 | 程式和設定完成，待工作站執行 |
| [#7](https://github.com/darren2147483647/LLMtrain/issues/7) | 主訓練（改為 Gemma 4 E4B）、匯出、操作說明 | #6 | 程式、設定和操作說明完成，待工作站執行 |

（狀態更新於當天稍晚，見下方「下午」段落。）

### 完成的程式（#2）

分支 `issue-2-a-data-prep`：

- `pyproject.toml`：專案依賴。LLaMA-Factory 從官方 GitHub 安裝，鎖定 commit `8bf4811`，所以工作站不需要本地的 LLaMA-Factory 副本。
- `src/llmtrain/prompts.py`：system 指令和提示詞格式，訓練和評估共用。
- `src/llmtrain/split.py`：按文件切分 8/1/1，固定隨機種子。
- `src/llmtrain/prepare.py`：資料準備。目前處理 A 組，輸出 LLaMA-Factory 可以直接讀取的訓練、評估、測試資料，以及評估用的 metadata 和記錄資料版本、切分結果的清單。
- `tests/`：7 個自動化測試，使用假資料，不需要網路，在本地 conda 環境 `llm-factory`（只有 Python 3.11 和 pytest）中全部通過。

另外用 300 筆真實的 A 組資料跑過一次資料準備，輸出正常。

### 其他調整

- 本地的 `LLaMA-Factory/` 資料夾不再被 git 追蹤，只作為查閱原始碼的參考。
- 文件放置原則：給 agent 讀的文件放在 `docs/`（不推送）；給人讀的文件（例如這份紀錄、之後的工作站操作說明）放在會推送到 GitHub 的位置。

### 待確認

- 用 `datasets` 從 Hugging Face 讀取資料的部分還沒有實際執行過（本地沒有安裝 `datasets`），要在工作站第一次執行時確認。
- 遠端工作站的 GPU 規格。

### 下一步

（已完成，見下方「下午」段落。）

### 下午：#3–#7

**模型改為 Gemma 4 E4B。** 實作時查證發現，`google/gemma-4-12B-it` 的模型類型是 `gemma4_unified`，transformers 要到 main 分支才有，而 LLaMA-Factory（鎖定版本和最新版都一樣）只允許 transformers 到 5.8.0，也還沒有支援這個類型。Gemma 4 的 E4B、26B-A4B、31B 是 `gemma4` 類型，transformers 5.5.0 起就支援。主模型因此改用 E4B，之後要升級時，可以換成同類型的 26B-A4B 或 31B，只需要改設定檔。

**完成的內容：**

- **圖片下載（#3）：**
  - 從維基下載 B 和 AB 組的圖片，每秒約 1 張。
  - 遇到限流時會依伺服器要求的時間等待後重試。
  - 中斷後重跑時，已經下載的圖片會跳過。
  - 下載失敗的資料會被排除並記錄，不影響切分結果。
  - 實際下載過 6 張圖片測試，全部成功。下載的是原圖，B 和 AB 組估計需要 15 GB 以上的空間，目前先假設工作站空間足夠。
- **評估評分（#4）：**
  - **字元級 F1：** 預測與參考答案的字元重疊程度。
  - **要點召回率（`answer_short_recall`）：** 參考要點的字元有多少出現在預測中。原本規格寫的是「`answer_short` 命中率」，但 `answer_short` 是改寫過的要點摘要，連參考答案本身都只有 47% 直接包含它，所以改用字元召回率。參考答案的召回率約 0.98，別題的答案約 0.2，分得出好壞。
  - **拒答率和誤拒答率：** 拒答是依答案開頭的句型判定。用全部 7,945 筆真實答案驗證，1,225 筆無法回答題全部判為拒答；可回答題只有 1 筆被判為拒答，而那一筆的內容其實就是拒答。
  - 所有指標都分組別（A / B / AB）和題型報告。
- **訓練啟動腳本（#5、#6）：** `python -m llmtrain.run train / predict / export`。
  - **train：** 每次訓練會建立一個以模型和時間命名的資料夾，存放 checkpoint，以及當次的設定、資料清單和執行過的指令。
  - **續訓：** 只要再跑一次同一個資料夾，就會從最新的 checkpoint 接著訓練。
  - **predict：** 預測完成後會自動評分。
- **設定檔（#5、#7）：**
  - 冒煙測試用 LFM2.5-VL-1.6B 跑 12 步。
  - 主訓練是 Gemma 4 E4B QLoRA，每 200 步存檔並評估，最多保留 3 個 checkpoint，結束時保留評估 loss 最低的一個。
  - 另有預測和匯出的設定。
- **操作說明：** [RUNBOOK.md](RUNBOOK.md)，涵蓋工作站上從安裝到匯出的每一步。
- **測試：** 共 42 個，在本地全部通過。啟動腳本用假的 `llamafactory-cli` 跑過完整流程。

**還沒驗證、需要在工作站上確認的事：**

1. 從 Hugging Face 讀取資料，以及完整下載所有圖片。
2. 冒煙測試能跑完，checkpoint 的保留數量正確，中斷後能續訓。
3. 預測結果和參考資料能正確對上，評分能產出結果。
4. Gemma 4 E4B 能載入，VRAM 足夠訓練，`cutoff_len` 夠用。

### 下一步

在工作站上照 [RUNBOOK.md](RUNBOOK.md) 依序執行步驟 1 到 3（安裝、準備資料、冒煙測試）。之後再跑基準評估（步驟 4）和主訓練（步驟 5）。

## 2026-11-17 至 11-18：在國網 Nano5 上測試

### 環境

- 工作站是國網中心的 **晶創主機 Nano5**（H100，Slurm 排程）。登入節點不能執行計算工作，所有程式都在計算節點上執行。
- 用 **VS Code tunnel** 管理遠端程式：tunnel 是一個 Slurm 工作，在計算節點上執行 VS Code CLI（1.146.0，與本機版本相同），本機透過 Remote - Tunnels 擴充套件連線。tunnel 最長 2 小時（`dev` partition），常常斷線，所以超過幾分鐘的工作改用 `sbatch` 送出。
- 個人的 Slurm 腳本含有計畫代碼和 email，**只放在本機和工作站，不推送到 GitHub**（都列在 `.gitignore`）：
  - `vscode_tunnel.sh`：開 tunnel；
  - `prepare_data.sh`：資料準備；
  - `swork.sh`：用 `sbatch swork.sh <指令>` 執行任意指令，在登入節點上直接執行時會報錯退出。
- `scheck.sh`：一次查看自己所有的 Slurm 工作、工作裡的程式，以及今天結束的工作，用來取代反覆執行 `squeue`。
- **計費：** H100 以 GPU 小時計費（學術計畫每 GPU 小時 50 元），工作從開始到結束都計費，閒置也一樣；儲存空間每 GB 每天另計。

### 遇到的問題和解法

| 問題 | 原因 | 解法 |
|---|---|---|
| 訓練時出現 `Your setup doesn't support bf16/gpu` | Nano5 的 GPU 驅動只支援 CUDA 12.4，裝到的 torch 是 CUDA 12.6 以上的版本 | 改裝 `torch==2.6.0` 的 cu124 版本（cu124 的最新版）。已寫進 RUNBOOK |
| 預測時出現 `jieba was not found` | LLaMA-Factory 在 `predict_with_generate` 時強制要求 `jieba`、`nltk`、`rouge-chinese` | 加進 `pyproject.toml`。安裝要用 `~/.conda/envs/llmtrain/bin/python -m pip install ...`，只打 `pip` 會裝到別的環境 |
| 冒煙測試的預測出現 `model_kwargs are not used by the model: ['image_rows', 'image_cols', 'image_sizes']` | LLaMA-Factory 對 LFM2-VL 產生答案的支援不完整（訓練沒問題） | 不修。冒煙模型只用來測試訓練；預測流程改用 Gemma 4 E4B 驗證。已刪除 `predict_smoke_lfm25vl.yaml` |
| 資料輸出到了 `~/data/mmqa` | 在家目錄執行 `prepare`，`--out data/mmqa` 是相對路徑 | 搬到 `~/LLMtrain/data/mmqa`。RUNBOOK 已註明所有指令都在 `~/LLMtrain` 執行 |
| tunnel 工作被取消（477475） | 不確定原因，`sacct` 的結果沒有記錄下來 | 重開 tunnel；資料準備改用 `sbatch` |

### 已驗證

- **安裝：** 42 個測試在工作站上通過；`llamafactory-cli` 可以執行。
- **資料準備：** 從 Hugging Face 讀取資料正常，45 分鐘跑完（工作 477829）。
  - 7,945 筆全部納入：train 6,346 / val 807 / test 792；文件數 1,638 / 205 / 204。
  - 下載約 2,000 張圖片，**失敗 0 張**。
  - 無法回答題全部保留：A 614、B 291、AB 320。
  - 文字 token 最長：A 448、B 950、AB 414，遠低於 `cutoff_len` 4096。
- **冒煙測試訓練**（LFM2.5-VL-1.6B，12 步，`runs/LFM2.5-VL-1.6B-20261118-105455`）：
  - 評估 loss：0.824（第 4 步）→ 0.808（第 8 步）→ 0.803（第 12 步）；結束時保留了 loss 最低的 `checkpoint-12`。
  - 訓練 loss 不穩定是正常的：每一步只用 2 筆資料。
  - **續訓：** log 顯示 `Resuming training from .../checkpoint-12` 和 `global step 12`，續訓後的評估 loss 一樣是 0.8033。

### 還沒驗證

1. 預測 → 對齊 → 評分的流程（要用 Gemma 4 E4B 跑）。
2. Gemma 4 E4B 能載入，圖片 token 加上文字之後 `cutoff_len` 夠用，以及訓練時 VRAM 是否足夠。

### 下一步

用 `sbatch` 跑**基準評估**（[RUNBOOK.md](RUNBOOK.md) 步驟 4）：

```bash
cd ~/LLMtrain && mkdir -p logs
sbatch -J baseline_e4b -p normal -t 03:00:00 swork.sh python -m llmtrain.run predict configs/predict_gemma4_e4b.yaml --data data/mmqa
```

成功的話，接著跑主訓練（步驟 5，`-p normal -t 12:00:00` 左右）。詳細的交接內容見 [HANDOFF.md](HANDOFF.md)。

## 2026-11-28：評分指標擴充

原本的評分只有字元 F1、要點召回率和拒答率。字元 F1 不管順序，也不懂意思，所以加上以下指標。**每個指標都分開報告，不合併成總分**，避免某一項很好而掩蓋了另一項很差。

| 新指標 | 補上的能力 | 成本 |
|---|---|---|
| `bleu_4`、`rouge_1/2/l` | 考慮順序；算法和 LLaMA-Factory 相同，`overall` 可以和 `predict_results.json` 對照 | 免費，CPU 幾秒 |
| `semantic_similarity` | 用 `intfloat/multilingual-e5-large`（Microsoft，MIT 授權）的 embedding 算 cosine，唯一能認出同義改寫的指標 | 下載約 2.2 GB；在 GPU 上幾秒 |

另外每次評分都會寫出 `row_scores.jsonl`，列出每一題的所有指標，方便找出指標互相矛盾的題目。

**討論後決定不做的：**
- **TF-IDF / BM25：** 會壓低答案裡常見、卻決定對錯的字，分數還會隨語料改變。（原本寫「不、沒、有」，2026-12-02 用資料檢查後更正：被壓低的是「有」「沒」和拒答句，「不」並不常見。2026-12-02 改為加上 `tfidf_cosine`，僅供參考。）
- **CLIP：** 比的是圖文相似度，不是答案對不對。
- **本地 LLM 裁判：** Gemma 4 31B 約 62 GB，工作站家目錄只有約 90 GB，暫時不做。
- **Claude API 裁判：** 使用者不想接 API。

**保留字元 F1：** 它會懲罰簡體字的答案。BLEU 和 ROUGE 也是以原始字形比較，同樣會懲罰簡體字。如果之後有人反映簡體的問題，再另外加一個「簡體字比例」指標。

**驗證：** 本機 48 個測試通過（新增 6 個）。`semantic.py` 需要 torch，本機沒有，要在 Nano5 上跑過一次才算驗證。

## 2026-11-28：基準預測超時（原因分析中）

**發生了什麼：** 基準預測（工作 479091）跑滿 `swork.sh` 的 3 小時上限，792 題只跑了 474 題（平均每題 22.7 秒），被 Slurm 取消。LLaMA-Factory 要等全部跑完才寫出 `generated_predictions.jsonl`，所以沒有留下任何預測。

**已經查證、排除的原因：**
- **不是用 fp32 計算：** 我一開始這樣推測，但這是錯的。沒有設 `bf16` 時，LLaMA-Factory 會自動選 bf16（`patcher.py` 的 `infer_optim_dtype`），所以 4-bit 權重是用 bf16 計算的。
- **KV cache 有開：** 預測時 `is_trainable` 為 False，`use_kv_cache` 預設為 True。
- **停止符號設定正確：** eos 包含 `<turn|>`，模型只要輸出 `<turn|>` 就會停。
- **每題重複出現的 `text_config is None` 訊息：** 只是 transformers 在比對預設設定時建立了一個空的 config 物件，花費在毫秒等級。

**從 log 分析每題耗時：** 用第 455～474 題的時間戳計算（共 20 題）：
- 最短 11.6 秒，中位數 24.8 秒，平均 23.4 秒；
- 有 9 題落在 27.0～27.8 秒，而且沒有任何一題超過 27.8 秒。

**結論：** 慢是兩個原因加在一起。
- **答案太長：** 擠在上限的那 9 題，是寫滿 `max_new_tokens: 512` 的特徵，所以約一半的題目被截斷。最短的一題也約 200 token，而參考答案只有一兩句（約 30～80 token）。
- **每個 token 很慢：** 約每 token 53 毫秒（每秒 19 token），這是 4-bit、一次只跑一題的正常速度。

照目前的設定，跑完 792 題約要 5.1 小時。微調後的模型如果學會寫短答案，估計約 45 分鐘就能跑完。

**還不知道：** 模型為什麼寫那麼長。可能是單純很囉嗦、重複繞圈，或是在寫思考內容（gemma4n 範本的 system 段固定帶 `<|think|>`）。下一步只用 16 題、設定完全不改跑一次，親眼看答案，再決定要改什麼。

**已經加上的工具：**
- `run.py predict` 支援 `max_samples=N`，只評前 N 題；
- 評分新增 `mean_prediction_chars`（平均答案長度）。

預測設定先不改，等原因確定了再改。

## 2026-11-28：找到慢的根本原因：範本讓 E4B 開始思考

**抽樣（工作 507183，16 題，設定不改，hgpn05）：**
- 預測 16 題花了 6 分 47 秒，平均每題 25.4 秒；
- 平均答案長度 1,056 字（參考答案約 40 字）。

**答案的內容：** 16 題全部以英文的 `Here's a thinking process to arrive at the desired answer:` 開頭，寫 1,000～1,800 字的英文推理，最後才接上中文答案。其中 7 題寫到 512 token 的上限，連答案都沒寫出來。

**原因：** LLaMA-Factory 的 `gemma4n` 範本和 Gemma 4 官方格式不一致。
- **官方格式**（`google/gemma-4-E4B-it` 的 `chat_template.jinja` 和 model card）：關閉思考時，system 段沒有 `<|think|>`，回答的開頭只有 `<|turn>model\n`。model card 也說明，E2B 和 E4B 關閉思考時不會產生空的思考區塊。
- **LLaMA-Factory 的 `gemma4n` 範本：** system 段固定帶 `<|think|>`，而 `enable_thinking: false` 只是在回答前加一個空的思考區塊 `<|channel>thought\n<channel|>`。模型收到「開啟思考」的訊號，思考區塊卻已經被關上，就把思考內容當成一般文字寫出來。

**影響：**
- 507183 的指標量到的是思考文字，不能當成基準；
- 主訓練用的是同一個範本，要在訓練之前修正；
- 冒煙測試用的是 LFM2.5-VL 和它自己的範本，不受影響。

**驗證過的附帶結果：**
- BLEU 和 ROUGE 和 LLaMA-Factory 的 `predict_results` 一致；
- `semantic_similarity` 的 embedding 模型可以在 Nano5 上執行；
- swork.sh 改成判斷 `CONDA_DEFAULT_ENV` 之後，可以正確啟用 llmtrain（507182 曾經因為用了 base 環境而失敗）。

## 2026-11-28：LLaMA-Factory 改為內建，並修正 Gemma 4 的範本（#12）

**決定：** 切斷和上游 LLaMA-Factory 的依賴，把程式碼複製進本 repo 自己維護。理由：
- 上游 main（2026-11-28）仍然沒有修 Gemma 4 的思考問題；
- 之前也有其他問題得等上游處理（LFM2-VL 不能產生答案、不支援 Gemma 4 12B）。

**做法（三個 commit）：**
1. `6617c6e`：原樣複製上游 commit `8bf4811` 的 `src/llamafactory/`，附上 Apache-2.0 授權和 THIRD_PARTY.md。233 個檔案逐一比對，內容和上游完全相同。順便修了 `.gitignore`：原本的 `data/` 沒有前導斜線，會連 `src/llamafactory/data/` 一起忽略。
2. `c4d9132`：`pyproject.toml` 拿掉 git 依賴，改成列出 LLaMA-Factory 原本的核心套件，版本範圍不變，並提供 `llamafactory-cli` 指令。`run.py` 和設定檔都不用改。
3. `61b9063`：新增 `Gemma4Template`。`enable_thinking: false` 時，輸出改成 Gemma 4 官方的關閉思考格式：
   - system 段不帶 `<|think|>`；
   - 沒有 system 時，不輸出 system 段；
   - 回答前不加空的思考區塊。

   開啟思考時的輸出和上游完全相同。

**驗證：**
- 本機 50 個測試通過。
- 範本測試需要 torch，在本機會略過。不過我在本機用假的模組替掉需要 torch 的部分，暫時跑過一次：
  - 我們的版本 10 項全部通過；
  - 上游原版在 6 項「關閉思考」的測試失敗。

  這證明測試確實抓得到這個問題。
- 還要在 Nano5 上重裝後再驗證一次：跑全部測試，加上用同樣的 16 題重跑預測。

**Nano5 驗證（#13，工作 507239，hgpn20）：** 全部通過。
- 重裝後 60 個測試通過，沒有 skipped，範本測試真的跑了；
- 提示詞的 system 段沒有 `<|think|>`，結尾只有 `<|turn>model`；
- 用和 #11 同樣的 16 題重跑：

| | #11（修正前） | #13（修正後） |
|---|---|---|
| 16 題的預測時間 | 6 分 47 秒 | 45 秒（每題約 2.8 秒） |
| 平均答案長度 | 1,056 字 | 55 字 |
| char_f1 | 0.080 | 0.525 |
| semantic_similarity | 0.885 | 0.936 |
| refusal_rate_unanswerable | 0.000 | 1.000（16 題中只有 1 題無法回答） |
| false_refusal_rate_answerable | 0.000 | 0.133（15 題可回答題中有 2 題被拒答） |

照這個速度，完整的 792 題約 37 分鐘，再加上載入模型和評分，3 小時的上限足夠，不需要改 bf16 或 batch size。

## 2026-11-28：完整基準評估（#14，工作 507342）

未微調的 Gemma 4 E4B（4-bit、batch 1、範本已修正），792 題測試集。

- 節點 hgpn20；`predict_runtime` 31 分 01 秒，每題約 2.35 秒，整個工作約 32 分鐘。
- `scored 792 predictions`，沒有 semantic 的 warning；`label_mismatches` 為 0。
- LLaMA-Factory 自己算出的 BLEU-4 是 28.61，ROUGE-1/2/L 是 54.64 / 35.95 / 47.12，和我們的分數差不到 0.01。

**基準分數（之後比較微調效果就用這組數字）：**

| | 全部 | A（純文字） | B（圖片＋圖說） | AB（圖片＋內文） |
|---|---|---|---|---|
| 題數 | 792 | 403 | 192 | 197 |
| 其中無法回答題 | 152 | 56 | 27 | 69 |
| char_f1 | 0.567 | 0.632 | 0.513 | 0.488 |
| bleu_4 | 0.292 | 0.369 | 0.230 | 0.198 |
| rouge_1 | 0.546 | 0.607 | 0.479 | 0.487 |
| rouge_2 | 0.359 | 0.425 | 0.258 | 0.326 |
| rouge_l | 0.471 | 0.533 | 0.393 | 0.421 |
| semantic_similarity | 0.937 | 0.945 | 0.940 | 0.920 |
| answer_short_recall | 0.831 | 0.854 | 0.869 | 0.722 |
| refusal_rate_unanswerable | 0.987（150/152） | 1.000（56/56） | 0.963（26/27） | 0.986（68/69） |
| false_refusal_rate_answerable | 0.091（58/640） | 0.072（25/347） | 0.085（14/165） | 0.148（19/128） |
| mean_prediction_chars | 46.5 | 44.5 | 57.5 | 39.7 |

題數括號裡的分子分母是從比率和題數推算的。

**初步觀察（只看分組平均，還沒看個別題目）：**
- **A 組最好**，各項重疊指標都最高。
- **B 組內容對，但說法不同：** `answer_short_recall` 是三組最高（0.869），但 `rouge_2` 最低（0.258），答案也最長（57.5 字）。要點有答到，只是用詞和句型跟參考答案差很多。
- **AB 組最弱：** 重疊指標和 `answer_short_recall`（0.722）都最低，誤拒答 14.8%，是 A 組的兩倍。要看個別題目才能判斷，是答案在圖片裡而模型沒看出來，還是內文太長、模型找不到答案。
- **無法回答題幾乎都正確拒答**（150/152），所以微調的重點應該放在可回答題的誤拒答（58 題）和答案的寫法。
- **`semantic_similarity` 區分不出差異：** 三組都在 0.92～0.95，即使是最弱的 AB 組也有 0.920。

## 2026-11-29：預測檔帶 id，評分改用 id 對題（#15）

**起因：** LLaMA-Factory 的 `generated_predictions.jsonl` 沒有題號，評分只能用行號接到 `.meta.jsonl`，再用 `label` 間接檢查。舊的程式在少題時會因為行數不符而報錯，所以不會悄悄算錯；這次的改動不是修正確性，而是讓出錯時能指出是哪一題，並且不再依賴「輸出順序等於資料順序」。

**做法（`db483d8`）：**
- `prepare.py` 給每筆資料和 meta 相同的 id（`test-00042`），並在 `dataset_info.json` 註冊；
- 內建的 LLaMA-Factory 把 id 帶到預測檔（改了 5 個檔案，記在 THIRD_PARTY.md）；
- `scoring.py` 用 id 對題，有缺題、多題或重複時報錯並列出 id，拿掉 `label_mismatches`。

**Nano5 驗證（工作 508094，hgpn19）：** 全部通過。
- 用 `manifest.json` 記錄的版本 `2444b4d` 重新產生資料：筆數和之前相同（test 792 筆），圖片 0 失敗、沒有重新下載；
- 62 個測試通過，沒有 skipped；
- 預測檔每行都有 id，第一行是 `test-00000`；
- 新的測試集去掉 id 之後和舊的完全相同，所以 507342 的基準仍然有效。舊的 `row_scores.jsonl` 第 i 行（`line: i`）就是 `test-{i:05d}`；
- 16 題的分數和 507239 完全相同（char_f1 0.525、false_refusal 0.133），再次確認順序和模型輸出都沒變。

## 2026-11-29：基準的個別題目分析（507342）

**平均長度（字元，含標點）：**

| | 預測 | 參考答案 |
|---|---|---|
| A | 51.7 | 58.4 |
| B | 67.5 | 53.5 |
| AB | 44.6 | 75.0 |

**AB 組的誤拒答（19 題，看了前 8 題）：大多不是真的拒答，而是「先否認、再答對」。** 8 題的證據都在圖片裡，模型的回答都是同一個模式：

> 提供的資料沒有提到河水呈混濁土黃色、兩岸長滿綠色垂柳的河流的全長。資料中提到波托河是一條 141 英里長的河流。

問題用圖片的外觀來指稱對象，模型在文字裡找不到這些外觀描述，就先說「資料沒有提到」，接著從內文答出正確答案。也就是說，**模型沒有把圖片當成「提供的資料」**，也沒有把圖片和內文的主題連起來。system prompt 只說「請只根據提供的資料」，沒有提到圖片，可能加重了這個問題。

這些回答的開頭符合拒答的判斷規則，所以算進了 `false_refusal_rate_answerable`。答案的內容其實大多正確，但對使用者來說，先說「資料沒有提到」仍然是錯的回答方式，所以維持現在的算法，只是解讀時要知道：AB 組的 14.8% 主要是這種「先否認再回答」。

**AB 組的答案太短：** 參考答案平均 75 字，預測只有 44.6 字。`integrate` 題的參考答案會在內文資訊之外，再加上圖片的描述（「照片中可見……」），模型幾乎都沒有描述圖片。這也是 AB 組 `answer_short_recall` 最低的原因。

**B 組答得太長，格式也不對：** 預測平均 67.5 字，參考答案 53.5 字。部分回答用了 Markdown 的條列和粗體（`*`、`**`），參考答案都是一兩句的純文字。31 題要點有答到但 `rouge_2` 很低，看了前 8 題，大多只是換句話說，或者少了參考答案裡「從照片看……」的補充。

**資料本身的雜訊：** 第 102 題的問題叫「斯氏星龍」，內文卻是「長鼻象鼻蟲（Anagotus stephenensis）」，應該是資料集翻譯時名稱不一致。模型在這種題目拒答是合理的。

**結論：** 參考答案的寫法（把圖片當成證據、描述照片、一兩句純文字、不用 Markdown）正好是基準模型做不到的地方，主訓練應該能直接改善。主訓練前不改 system prompt，否則就分不出進步是來自提示詞還是訓練。

**使用者的看法（2026-11-29）：** 從預測和參考答案來看，模型讀得懂資料，只是不一定把提供的資料當成正確答案。這可能也跟 QA 資料本身有關：如果問題的描述很模糊，卻要求很細節的回答，就算把正解直接給模型，模型也不一定會接受。結果先保留，不改資料或提示詞，直接進主訓練。

## 2026-11-29：主訓練第一次啟動就失敗（#16，工作 508168）

- 節點 **hgpn05**，時間上限 12 小時。LLaMA-Factory 在解析參數時停下：`ValueError: Your setup doesn't support bf16/gpu`，代表這個工作裡的 torch 看不到 GPU。
- 之前成功的工作都在別的節點：507342 在 hgpn20、508094 在 hgpn19，環境和 `swork.sh` 都相同。所以目前懷疑是 hgpn05 這個節點的 GPU 或驅動有問題，還沒證實。
- `sacct` 顯示 Slurm **有分配** GPU：`FAILED`、hgpn05、`billing=4,cpu=4,gres/gpu=1,mem=200G,node=1`，10 秒就結束。也就是 GPU 分到了，torch 卻用不了，更像是 hgpn05 的 GPU 或驅動有問題。
- `swork.sh`（不在 repo 裡）的開頭改為多印兩行：GPU 型號和驅動版本（`nvidia-smi`），以及 torch 版本、CUDA 版本、GPU 是否可用。以後每個工作都能直接看出是不是節點的問題。
- 重送為工作 508245（`swork.sh` 已在遠端加上 GPU 檢查的兩行）。

## 2026-11-29：主訓練完成（#16，工作 508245）

- 節點 hgpn19（H100 80GB，驅動 550.127.08），`exit code 0`。
- 訓練 3 小時 46 分，2,382 步，每步約 4.8 秒；每次評估約 167 秒（807 題）。工作從 17:38 跑到 21:32，總共約 3 小時 54 分。
- 可訓練參數 38,879,232，佔全部的 0.49%。
- 輸出：`runs/gemma-4-E4B-it-20261129-173830`。

**loss：**

| epoch | 訓練 loss（每 10 步的平均） | 該 epoch 內的 eval_loss |
|---|---|---|
| 0～1 | 0.642（最後 50 步 0.536） | 0.588 → 0.562 → 0.541 → **0.527** |
| 1～2 | 0.423（最後 50 步 0.395） | 0.535 → 0.533 → **0.524（第 1,400 步，最低）** → 0.530 |
| 2～3 | 0.279（最後 50 步 0.285） | 0.597 → 0.594 → 0.597 → 0.597 |

- **最好的 checkpoint 是第 1,400 步**（epoch 1.76，eval_loss 0.5238）。`load_best_model_at_end` 有生效：最後的 eval metrics 也是 0.5238，所以 run 資料夾裡的 adapter 就是第 1,400 步的版本。
- **第 3 個 epoch 過擬合：** 一進入第 3 個 epoch，eval_loss 就從 0.53 跳到 0.60，訓練 loss 則繼續降到 0.28。這是模型第 3 次看到同樣的題目，開始背答案。第 2 個 epoch 的 eval_loss 也只比第 1 個 epoch 結束時好一點（0.527 → 0.524）。之後再訓練，2 個 epoch 就夠了，可以省下約 1 小時 15 分。
- 警告 `We recommend enable upcast_layernorm in quantized training` 不影響訓練完成，先不處理。

**順便發現：** B 組輸入裡的「圖片說明」是用 Markdown 寫的長篇描述（`**主體建築：**`、`**總結：**` 等）。基準模型在 B 組用 Markdown 回答，很可能是在模仿輸入的格式，不是模型本身的習慣。

## 2026-11-30：微調後的測試集評估（#17，工作 508876）

adapter：`runs/gemma-4-E4B-it-20261129-173830`（第 1,400 步）。設定和基準（507342）完全相同，只多了 `--adapter`。

- 節點 hgpn05，這次 `GPU 可用 True`，所以 508168 那次應該是暫時性的問題。
- `predict_runtime` 1:00:09，每題約 4.56 秒，是基準的兩倍，但答案只長了 4.6 字。推測是 adapter 沒有合併進模型，batch 1 時每層多出的 LoRA 小運算拖慢了速度；**還沒驗證**。
- LLaMA-Factory 自己算出的 BLEU-4 是 49.21，ROUGE-1/2/L 是 67.99 / 49.73 / 62.06，和我們的分數一致。

**基準 → 微調後：**

| | 全部 | A（純文字） | B（圖片＋圖說） | AB（圖片＋內文） |
|---|---|---|---|---|
| char_f1 | 0.567 → **0.718** | 0.632 → 0.748 | 0.513 → 0.660 | 0.488 → **0.713** |
| bleu_4 | 0.292 → **0.500** | 0.369 → 0.543 | 0.230 → 0.400 | 0.198 → **0.510** |
| rouge_1 | 0.546 → 0.680 | 0.607 → 0.716 | 0.479 → 0.613 | 0.487 → 0.671 |
| rouge_2 | 0.359 → 0.497 | 0.425 → 0.553 | 0.258 → 0.377 | 0.326 → 0.500 |
| rouge_l | 0.471 → 0.621 | 0.533 → 0.657 | 0.393 → 0.535 | 0.421 → 0.629 |
| semantic_similarity | 0.937 → 0.966 | 0.945 → 0.967 | 0.940 → 0.966 | 0.920 → 0.965 |
| answer_short_recall | 0.831 → 0.924 | 0.854 → 0.937 | 0.869 → 0.909 | 0.722 → **0.907** |
| 無法回答題的拒答 | 150/152 → 150/152 | 56/56 → 56/56 | 26/27 → 26/27 | 68/69 → 68/69 |
| 可回答題的誤拒答 | 58/640 → **1/640** | 25/347 → 0 | 14/165 → 0 | 19/128 → 1 |
| mean_prediction_chars | 46.5 → 51.1 | 44.5 → 47.0 | 57.5 → 47.1 | 39.7 → 63.4 |

**觀察：**
- **每一組、每一項指標都進步或持平，沒有一項變差。**
- **AB 組進步最多：** char_f1 +0.224、BLEU-4 +0.312、answer_short_recall +0.185。和 A 組的 char_f1 差距從 0.144 縮小到 0.035。答案從 39.7 字變成 63.4 字，模型學會了在內文的資訊之外，再描述照片。
- **誤拒答幾乎消失（58 → 1），拒答能力沒有退步：** 無法回答題的拒答數完全不變。基準分析看到的「先說資料沒有提到、再答對」，模型已經不這樣回答了。
- **B 組變成最弱的一組：** char_f1 0.660、rouge_2 0.377。B 組的答案從 57.5 字縮短到 47.1 字，不再用 Markdown 條列。B 組的題目大多是描述外觀，同一張照片可以有很多種描述方式，參考答案的用詞本來就比較難對上。
- **`semantic_similarity` 仍然區分不出差異：** 各組都在 0.965 上下。
- 這只是一次訓練、一次評估，沒有重複實驗。不過進步的幅度遠大於隨機變動可能造成的差異。

## 2026-11-30：第 2,382 步的測試集評估失敗兩次（#18）

- **509711：** 有兩個原因。
  - `--adapter $R/checkpoint-2382` 裡的 `$R` 沒有設定，路徑變成 `/checkpoint-2382`；
  - 又分配到 hgpn05，`GPU 可用 False`，LLaMA-Factory 改用 CPU。

  log 在模型載入後就以 `exit code 1` 結束，沒有任何預測，所以是真的失敗，不是「跑成功卻回傳失敗值」。另外 pytest 是 62 passed，代表工作站還沒有 `git pull` 到 `f0bb4bb`。
- **509671：** 原因沒有查。
- **hgpn05 第二次看不到 GPU**（第一次是 508168；508876 在同一個節點卻正常），所以這個節點的 GPU 是時好時壞。
- **處理方式：** `swork.sh`（不在 repo 裡）做了兩個改動：
  - 加上 `#SBATCH --exclude=hgpn05`；
  - torch 看不到 GPU 時直接停止，並印出節點名稱。

## 2026-11-30：第 2,382 步的測試集評估（#18，工作 509718）

adapter：`runs/gemma-4-E4B-it-20261129-173830/checkpoint-2382`（epoch 3 結束，eval_loss 0.597）。設定和第 1,400 步的評估（508876）完全相同。

- 節點 hgpn19，`GPU 可用 True`；65 個測試通過。
- `predict_runtime` 59:03，每題約 4.47 秒。
- 輸出：`runs/predict-gemma-4-E4B-it-20261129-173830-checkpoint-2382-20261130-204024`。

**第 1,400 步 → 第 2,382 步（全部 792 題）：**

| | 第 1,400 步 | 第 2,382 步 |
|---|---|---|
| char_f1 | 0.718 | 0.718 |
| bleu_4 | 0.500 | 0.495 |
| rouge_1 | 0.680 | 0.678 |
| rouge_2 | 0.497 | 0.496 |
| rouge_l | 0.621 | 0.620 |
| semantic_similarity | 0.966 | 0.965 |
| answer_short_recall | 0.924 | 0.927 |
| 無法回答題的拒答 | 150/152 | 150/152（0.987 推算） |
| 可回答題的誤拒答 | 1/640 | 0/640 |
| mean_prediction_chars | 51.1 | 51.5 |

**結論：看不出差別。** 所有指標的差距都在 0.005 以內，方向也不一致。eval_loss 從 0.52 升到 0.60，生成的答案品質卻沒有變差，所以 eval_loss 上升不代表答案變差。依照事先定的規則，下一步是用評估集評估留下的 checkpoint，但這次只留下第 1,400、2,200、2,382 步三個，畫不出完整的曲線。分組的數字要等重新評分（#20）後再補。

## 2026-12-02：TF-IDF 的權重檢查，以及加上 `tfidf_cosine`（#19）

**為什麼檢查：** 2026-11-28 決定不做 TF-IDF，理由是它會壓低「不、沒、有」。這次用資料檢查這個說法。

**做法：**
- 語料是 A、B、AB 三組的全部參考答案，共 7,945 個，每個答案算一份文件。資料來自 Hugging Face 的 datasets-server，是目前的 main 版本，不保證就是 2444b4d，但三組的筆數相同。
- 逐字計算，idf = ln(N/df)，df 是含有這個字的答案數。
- 共有 3,136 種字，中位數的字 idf 6.21，只出現在大約 16 個答案裡。

| 字 | 含此字的答案比例 | idf | 相當於中位數字的權重 |
|---|---|---|---|
| 的 | 82.0% | 0.20 | 3% |
| 是 | 64.1% | 0.44 | 7% |
| 有 | 40.4% | 0.91 | 15% |
| 年 | 32.2% | 1.13 | 18% |
| 沒 | 16.3% | 1.81 | 29% |
| 不 | 4.0% | 3.22 | 52% |
| 無 | 2.8% | 3.57 | 57% |
| 非 | 2.0% | 3.89 | 63% |
| 否 | 1.2% | 4.43 | 71% |
| 未 | 0.6% | 5.05 | 81% |

**發現：**
- **之前的說法只對了一部分。** 「有」和「沒」確實被壓得很低。「不、無、非、否、未」在答案裡並不常見，權重中等偏高，沒有被壓低。
- **「沒」常見，主要是因為拒答句。** 「沒有」出現在 16.2% 的答案裡，「沒有提到」出現在 11.8%。用報告裡的拒答規則檢查，參考答案本身有 15.4% 是拒答句。所以在 TF-IDF 下，該拒答卻硬答（或反過來）的扣分會變小。
- **IDF 隨語料改變，差距不小。** 「年」只用 A 組算時 idf 是 0.92，只用 B 組算是 3.52，因為 B 組多是外觀題，很少出現年份。「無」在 A 組是 4.75，在 B 組是 2.53。
- **數字也被壓低：** 「1」出現在 34% 的答案裡，idf 1.09；「4」是 2.16。所以「1901 年」和「1904 年」只差一個低權重的字。

**決定：** 使用者決定把 TF-IDF 加進指標，看實際的分數。報告裡標為「僅供參考」。

**做法（`scoring.py` 的 `tfidf_cosine`）：**
- 逐字計算，和 `char_f1` 一樣去掉空白和標點，不用結巴。
- 為了避免分數隨語料改變，IDF 固定用訓練集的參考答案（`mmqa_train.meta.jsonl`，和被評分的 meta 檔放在同一個資料夾）。評估 val 或 test 時，權重都一樣。
- 用平滑後的 idf = ln((1+N)/(1+df)) + 1，和 scikit-learn 的預設相同。訓練集沒出現過的字拿到最高權重。
- 分數是預測和參考答案的 TF-IDF 向量的 cosine。
- 找不到訓練集的 meta 檔時，這一項是 null，並印出警告。

**驗證：** 本機 60 個測試通過（新增 5 個）。基準和微調模型的分數要等國網恢復後重新評分，才能填進報告。

## 2026-12-02：ROUGE 改用 jieba 的繁體詞典 `dict.txt.big`

**原因：** jieba 的預設詞典以簡體語料為主，繁體詞常被切錯。jieba 官方沒有另外的繁中版本，只提供「支持繁体分词更好的词典文件」`dict.txt.big`（README 的「其他词典」）。使用者決定：官方有就用官方的。

**比較（同一句）：**
- 「才更名為現在的」：預設詞典切成「為現/在」，`dict.txt.big` 切成「為/現在」；
- 「豬籠草」：預設詞典切成「豬籠/草」，`dict.txt.big` 是一個詞；
- 「之後」「為主」：預設詞典拆成兩個字，`dict.txt.big` 是一個詞。

**做法（`scoring.py`）：**
- pip 的 jieba 只附預設詞典，所以第一次評分時從 jieba 的 GitHub 下載 `dict.txt.big`，網址固定在 commit `67fa2e3`，sha256 不符就報錯，存到 `~/.cache/llmtrain/`；
- 用獨立的 `jieba.Tokenizer`，不改 jieba 的全域詞典；
- 測試用 jieba 預設詞典（`tests/conftest.py`），不需要網路；下載和 hash 檢查另外測。

**影響：**
- ROUGE 不再和 LLaMA-Factory 的 `predict_results.json` 一致，只剩 BLEU-4 可以交叉驗證；
- 第一輪的 ROUGE（包括 513177 的重新評分，它用的是改動之前的程式）是預設詞典算的，不能和之後的 ROUGE 直接比較。

**驗證：** 本機 69 個測試通過（新增 3 個）；實際下載一次，大小 8,583,143 bytes，hash 相符。

## 2026-12-02：第二輪訓練的準備：W&B、LLM 裁判、checkpoint sweep

使用者要求重新訓練一次，解決第一輪報告留下的問題（loss 曲線點太少、多數指標分不出好壞、結巴用簡中詞典、不確定該用哪個 checkpoint、無法證明過擬合、batch 太小、沒有範例）。QA 組也更新了資料集，第二輪改用新版本。計畫寫在第二輪報告（Claude Docs）。

**W&B（`0fdf852`、`2870f22`）：** 訓練設定改成 `report_to: wandb`。專案 `llmtrain`，run 名稱就是 run 資料夾名稱，Notes 寫資料集版本，本機檔案寫在 run 資料夾。entity 不進 repo（公開）。`evalloss` 不送 W&B。

**batch 探測（#21，工作 513195）：** 試 8、16、32 筆、不累積梯度，各 30 步。送出時工作站還沒 pull W&B，所以這次只看 log。使用者說明：權重更新次數變少不是問題，之後資料會更多。

**LLM 裁判：從 gpt-oss-120b 改成 gpt-oss-20b。**
- 原本選 120b（不是 Gemma 家族，也不是產生參考答案的 Claude；參考答案由 `claude-haiku-5-5` 產生，資料集的 `model` 欄位）。
- 120b 用不了，有兩個原因：
  - 家目錄 100 GB 只剩 52 GB，權重約 65 GB 放不下；
  - transformers 5.5 的 MXFP4 需要 Triton ≥ 3.4 和 `kernels` 套件，否則還原成 bf16（`quantizer_mxfp4.py`）。torch 2.6 附的 Triton 比 3.4 舊，120b 的 bf16 約 234 GB，一張 H100 放不下。
- 20b：權重約 13 GB，bf16 約 42 GB，H100 放得下，不用改訓練環境；選擇理由（不同家族）不變。
- 判定「正確／部分正確／錯誤」＋一句理由，`judge_score` = 1 / 0.5 / 0 的平均；無法解析的輸出記為 invalid，不列入平均。推理程度設為 low，greedy。
- 裁判只看文字（使用者同意：只要能比較兩句話的意思）。
- 準確度未知，要先人工標約 50 題校準。

**meta 加上 `question`：** 裁判需要題目原文；舊資料沒有這個欄位時，從 prompt 的「問題：」之後取出。

**`run.py sweep`：** 第 0 步（未微調）和每個 checkpoint 都在評估集上產生答案（`per_device_eval_batch_size` 預設 16）、評分、裁判判定，輸出 `sweep.json` 和 `sweep.png`（指標對步數；訓練 loss 每次紀錄＋eval_loss）。embedding 模型在同一個程序裡只載入一次。

**訓練設定：** `logging_steps: 1`；`eval_on_start: true`（第 0 步的 eval_loss）；`save_steps` 和 `eval_steps` 改成 0.1（總步數的 10%，不論 batch 都是 10 個點）；不再限制保留的 checkpoint 數；`per_device_eval_batch_size: 8`（只算 loss，不產生答案，所以不影響 greedy 的結果）。batch 和學習率等 513195 的結果再定。

**驗證：** 本機 81 個測試通過（2 個 skipped：需要 torch / matplotlib）。真正的裁判模型、batch 產生答案和 `eval_on_start` 都還沒在 Nano5 上跑過。

## 2026-12-05：國網暫時不能用；加上 `--profile small`

**情況：** 國網這段時間用不了，使用者打算在較小的工作站或本地跑（還沒決定哪一台）。本地筆電：RTX 5060 Laptop 8 GB、RAM 32 GB、Windows 11（沒有 WSL）；已有 conda 環境 `pytorch-cuda`（Python 3.12、torch 2.15+cu132，GPU 可用，支援 sm_120）。使用者決定**先不安裝**訓練用的套件。

**本地的限制：**
- Gemma 4 E4B 的 QLoRA（含圖片）在 8 GB 上放不放得下要實測；
- LLM 裁判（gpt-oss-20b，bf16 約 42 GB）本地跑不動。

**`--profile`（使用者要求）：** 最花 GPU 的是大 batch 和 LLM 裁判，所以 `train` 和 `sweep` 加上 `--profile large|small`，預設 `large`。
- `small`：
  - 訓練一次 1 題、累積 8 題、學習率 1e-4、評估一次 1 題（第一輪的設定）；
  - sweep 一次產生 1 題答案，不跑裁判。
- 命令列的 `key=value`、`--batch`、`--judge` / `--no-judge` 優先。

**驗證：** 本機 84 個測試通過（新增 3 個）。

## 2026-12-08：換到較小的工作站前先評估算力

**情況：** 使用者打算在另一台較小的工作站訓練，想先知道它跑不跑得動、要跑多久。

**做法：** 新增 `python -m llmtrain.hwcheck`（RUNBOOK 步驟 2.5），分兩步：
- 步驟 1，幾秒、不用下載模型：印出 GPU、VRAM、bf16 支援、RAM、可用磁碟、套件版本、bf16 矩陣乘法速度，以及依 VRAM 的粗略建議。沒有 torch 時改讀 `nvidia-smi`。
- 步驟 2：用 `--profile small` 實際訓練 30 步，同時記錄 `nvidia-smi` 的記憶體用量；`--run` 讀 `train_results.json` 的每秒題數，換算完整訓練 2 和 3 個 epoch 的時間，並和第一輪 H100（每秒約 1.7 題）比較。

**本機筆電的步驟 1 結果：** RTX 5060 Laptop 8 GB（compute 12.0，bf16 可，可用 6.9 GB），bf16 矩陣乘法約 30 TFLOPS，RAM 32 GB，C: 可用 760 GB。

**驗證：** 本機 89 個測試通過（新增 5 個）。

## 2026-12-09：改用沒有 conda 的工作站（uv）；拿掉 LLM 裁判；準備試 Gemma 4 31B

**情況：** 另一台工作站沒有 conda、也不用 Slurm，但據說可以跑 30B 的 QLoRA，所以速度應該不是問題，可以試大一點的 batch。使用者決定：
- 不再接本地的 LLM 裁判（太貴）；驗證時保留產生的答案，之後改用 API 評分（API 之後提供）。
- 想直接評估能不能改用 Gemma 4 約 30B 的模型做 QLoRA。
- 工作站不行的話，改在本機的 conda 環境 `llm-factory` 跑（使用者已在裡面裝好可用 GPU 的 torch）。

**改動：**
- `scripts/setup_uv.sh`：用 uv 建立 `.venv`（Python 3.11），`--torch-backend auto` 依驅動挑 CUDA 版的 torch，再裝專案和測試（RUNBOOK 步驟 1「用 uv 安裝」）。不用 `uv sync` / `uv run`，避免 torch 被換成 PyPI 的版本。
- `sweep` 不再跑裁判，`--judge` / `--no-judge` 和 profile 裡的裁判設定拿掉；每個點的 `generated_predictions.jsonl` 照常保留。`llmtrain.judge` 只留評分標準、解析和統計，本地 gpt-oss-20b 的載入程式和指令列拿掉，等 API 決定後再接。
- 新增 `configs/train_gemma4_31b_qlora.yaml`、`configs/predict_gemma4_31b.yaml`（只換模型和 `template: gemma4`）；RUNBOOK「換成更大的模型」改寫成 31B 的粗估需求和 20 步試跑指令。
- 移除 2026-12-08 加的 `llmtrain.hwcheck`（評估小機器算力用的，工作站夠大就不需要了；程式在 commit `76db559` 可以找回）。

**驗證：** 本機 83 個測試通過、2 個略過。`setup_uv.sh` 只檢查過語法，還沒在工作站上跑。

## 2026-12-09（續）：實驗室工作站 cuda3 能跑多大的模型

**cuda3 的 GPU（`nvidia-smi`）：** 驅動 535.171.04（CUDA 12.2），8 張卡，和其他人共用。

| GPU | 型號 | VRAM | 當時的使用情況 |
|---|---|---|---|
| 0、1 | RTX 3090 | 24 GB | 空 |
| 2、3 | RTX 2080 Ti | 11 GB | 別人在用；不支援 bf16 |
| 4 | RTX 4090 | 24 GB | 別人用了 19.9 GB |
| 5、6 | RTX A5000 | 24 GB | 別人在用 |
| 7 | RTX A5000 | 24 GB | 空 |

使用者說這台沒有執行時間限制，不需要測效能，只要放得下就好，想用最大的 Gemma 4。

**評估（從模型的 config.json 和 transformers 5.5 的原始碼）：**
- **31B（dense，60 層，hidden 5,376，vocab 262,144）：** 4-bit 線性層約 15 GB、bf16 embedding 約 2.8 GB、視覺模型約 0.8 GB、fp32 LoRA 和 AdamW 約 2 GB，合計約 21 GB；24 GB 的卡剩約 3 GB 給 activation，batch 1 勉強可能放得下，要實測。
- **26B-A4B（MoE）：** `Gemma4TextExperts` 把 experts 存成 3D 的 `nn.Parameter`，bitsandbytes 只量化 `nn.Linear`，所以約 228 億個 expert 參數維持 bf16（約 46 GB），一張 24 GB 放不下，LoRA 也碰不到 experts。不採用。
- 單機訓練時 LLaMA-Factory 把 4-bit 模型固定放在一張卡上（`quantization_device_map=auto` 只能推論用）；要跨卡只能用 FSDP + QLoRA，目前還沒支援。
- LLaMA-Factory 看到多張 GPU 會自動用 torchrun 開 DDP（`launcher.py`），共用機器上一定要設 `CUDA_VISIBLE_DEVICES`。

**改動：** 31B 設定檔的評估 batch 改 1；RUNBOOK 的 31B 一節改成 24 GB 的估計和 20 步試跑；uv 安裝一節加上 `CUDA_VISIBLE_DEVICES` 和 CUDA 12.2 驅動用 `cu124` 的說明。

**封存：** 使用者說國網的工具之後還會用到。`scheck.sh`、`swork.sh` 等都沒有刪。上一次移除的 `llmtrain.hwcheck` 和本地 gpt-oss 裁判，用 tag `archive/before-uv-workstation`（commit `76db559`）封存。

## 2026-12-09（續）：主模型改成 Gemma 4 31B；補上 31B 的範本差異

**使用者決定：** 主模型改成 `google/gemma-4-31B-it`；LLaMA-Factory 有不支援的地方就補上。

**檢查了什麼（transformers 5.5.0 的 wheel、HF 上 31B 和 E4B 的 config / chat template / processor config / 權重清單，和內建的 LLaMA-Factory）：**
- transformers 5.5.0 的 `Gemma4TextConfig` 有 31B 用到的 `attention_k_eq_v`、`global_head_dim`、`num_global_key_value_heads`，可以載入；LLaMA-Factory 允許的 5.5–5.8 都包含。
- LLaMA-Factory 已註冊 `google/gemma-4-31B-it`（範本 `gemma4`），`visual.py` 也處理了大模型沒有 `embed_audio` 的情況。processor config 和 E4B 完全相同，權重名稱（`model.vision_tower`、`model.embed_vision`、`model.language_model`）和凍結視覺模型的設定對得上。總參數 326.8 億（`model.safetensors.index.json`），bf16 約 62.5 GB。
- **不一致的地方：chat template。** 31B 官方 template 在 `enable_thinking=false` 時，生成提示是 `<|turn>model\n<|channel>thought\n<channel|>`（E4B 只有 `<|turn>model\n`）。我們 11-28 的 `Gemma4Template` 照 E4B 的格式拿掉了這個空區塊，用在 31B 會和官方格式不一致。

**改動：**
- `data/template.py` 新增 `Gemma4LargeTemplate`，`gemma4` 範本改用它：關閉思考時把空的思考區塊加在 prompt 結尾（不算 loss），system 仍不帶 `<|think|>`。`gemma4n`（E4B）不變。THIRD_PARTY.md 已記錄。
- `tests/test_gemma4_template.py` 改成依範本檢查生成提示結尾。這些測試需要 transformers，本機沒裝，**還沒跑過**；cuda3 上 `setup_uv.sh` 最後會跑。
- 新增 `configs/export_gemma4_31b.yaml`；RUNBOOK 步驟 4–7 的指令改用 31B 的設定檔並加 `--profile small`，E4B 的設定檔留著做對照。

## 2026-12-09（續）：改用 QA 團隊審核過的資料（`*_final`）

**發現：** cuda3 上跑 `prepare` 的結果和 11-18 完全相同。原因是程式讀的是舊的 `A`、`B`、`AB` 子集；QA 團隊在 12-09（commit `37dc3a6`）新增了 `A_final`、`B_final`、`AB_final`：Claude Haiku 和 Gemma 4 26B 生成的題目合併，經 LLM 裁判評兩次、刪掉低分和跨模型重複的題目，並切好 train 9,741 / test 734 / held_out 1,000 筆（測試題在 300 份文件上，不在 train 裡）。

**使用者決定：** val 從團隊的 train 按文件隨機取 10%。

**改動：**
- `prepare` 改讀 `*_final` 的三個切分，輸出 train / val / test / held_out 四個切分；test 和 held_out 照團隊的切分。train 和 test / held_out 有相同文件時直接停下。manifest 的 `ratios` 改成 `val_fraction`，`source` 多記讀了哪些子集。
- `run sweep --split` 可以選 `held_out`；`rescore` 從檔名取切分名稱時支援 `held_out`。
- 測試：補上 test / held_out 照原樣保留、文件洩漏時停下、未知切分名稱報錯。

**注意：** 團隊註明 test 還在人工檢查、可能會改。held_out 不能訓練。之前的結果（舊資料、8/1/1 切分）和之後的不能直接比較。

**資料產生結果（cuda3）：** train 8,784 / val 957 / test 734 / held_out 1,000 筆（文件 1,571 / 175 / 300 / 296），圖片失敗 0；文字 token 最長 943。test 的題型分布和 train 不同（QA 團隊篩選過），比較模型時要看各題型的分數。

**使用者決定：** 跳過 20 步試跑，直接開始 31B 的完整訓練（學長確認 30B + QLoRA 在 24 GB 上可行）。`llmtrain.run` 在每個 LLaMA-Factory 指令結束後，把整段花費的時間（成功或失敗）寫在該 run 資料夾的 `commands.txt`，訓練、預測和 sweep 都有。

