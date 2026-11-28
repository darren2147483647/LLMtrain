# 第三方程式碼

## LLaMA-Factory（`src/llamafactory/`）

- 來源：https://github.com/hiyouga/LLaMA-Factory
- 版本：commit `8bf48110e1b86f66e352d10b1a45a6d6e03142e1`（0.9.6.dev0），只取 `src/llamafactory/`
- 授權：Apache License 2.0，全文在 [src/llamafactory/LICENSE](src/llamafactory/LICENSE)
- 著作權：LLaMA-Factory 的作者群（各檔案開頭的版權聲明維持原樣）

從 2026-11-28 起，本專案不再依賴上游，改為自己維護這份程式碼（原因見 WORKLOG 2026-11-28 和 #12）。

**怎麼找到我們改了什麼：**
- 第一個 commit 是原樣複製，和上游的 `src/llamafactory/` 逐檔相同。之後對這個資料夾的每個改動，都可以用 `git log -- src/llamafactory` 查到。
- 依照 Apache-2.0 第 4(b) 條，修改過的檔案會在開頭加上一段 `Modified by the LLMtrain project` 說明。

## 修改紀錄

| 檔案 | 修改內容 |
|---|---|
| （尚無） | |
