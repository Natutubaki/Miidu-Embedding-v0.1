# JMTEB v1 全 28 タスク評価結果 (`Miidu-Embedding-v0.1`)

本ディレクトリには、`Miidu-Embedding-v0.1` に対する JMTEB v1 全 28 タスクの評価結果および検証済みマニフェストを収録しています。

## 評価条件

| 項目 | 値 |
| --- | --- |
| モデル | `Miidu-Embedding-v0.1` (Kaname + Saguru + Tabanu) |
| 入力プロファイル | `unbounded`（バイト切り捨てなし・長文は全バイト Tabanu 集約） |
| 長文クエリ規則 | `w_long` |
| 推論精度・GPU | `bf16` / NVIDIA L4 (Google Colab) |
| データセット | `sbintuitions/JMTEB` (revision: `6064d6d00e3eccca0f9673621022b409f79d1a18`) |
| 評価器 | `jmteb` (commit: `2ff5affa1c88dd4e29537802b4d74b0910f76261`) |
| 総 GPU 時間 | `6.659h`（標準 26 タスク: `2.386h` + 大規模検索 2 タスク: `4.273h`） |

## 集計結果

| 集計軸 | スコア | タスク数 |
| --- | ---: | ---: |
| 28 タスク マクロ平均 | 0.644483 | 28 |
| 5 カテゴリ マクロ平均 | 0.659696 | 28 |
| STS | 0.807005 | 2 |
| Clustering | 0.466787 | 3 |
| Classification | 0.675378 | 7 |
| Retrieval | 0.592827 | 11 |
| Reranking | 0.756482 | 5 |
| 非 Wiki 主体 (`non_wiki_17`) | 0.745295 | 17 |
| Wiki 関連 (`wiki_related_9`) | 0.542837 | 9 |
| 大規模 Wiki 検索 (`large_scale_wiki_2`) | 0.244989 | 2 |

## 収録ファイル

- `jmteb_v1_28_summary.json`: 全 28 タスクの公式集計 JSON（各タスクの個別 JSON の SHA-256 を含む）
- `jmteb_v1_28_results.csv`: 全 28 タスクのスコア一覧表（CSV）
- `standard_26/`: 標準 26 タスクの個別結果 JSON（`tasks/*.json`）、集計 JSON、実行マニフェスト
- `large_scale_2/`: 大規模検索 2 タスク（`mrtydi`, `miracl_retrieval`）の個別結果 JSON（`tasks/*.json`）、実行マニフェスト
