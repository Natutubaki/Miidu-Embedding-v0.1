# Miidu-Embedding-v0.1 アーキテクチャ解説・構造図

`Miidu-Embedding-v0.1` は、固定語彙トークナイザーおよび `nn.Embedding` テーブルを一切持たず、任意の UTF-8 バイト列から直接 768 次元の L2 正規化済み埋め込みベクトルを生成する統一型エンコーダです。基盤エンコーダの Kaname、短文検索用 LoRA アダプタの Saguru、長文チャンク集約ラッパーの Tabanu の 3 モジュールで構成されます。

---

## 1. 全体構造図

```mermaid
flowchart TD
    Input["UTF-8 バイト列 (任意長)"] --> ProfileCap["長さプロファイル制御\n(unbounded / deploy_8k / extrap_16k / stress_32k)"]
    ProfileCap --> LengthCheck{"バイト長 <= 1,024 B ?"}

    LengthCheck -- "Yes (短文経路)" --> ModeCheck{"mode"}
    ModeCheck -- "sym" --> BaseSym["Kaname (基盤エンコーダ)\n15.3M params\n※対称経路は基底とビット一致"]
    ModeCheck -- "query" --> ShortQuery["Kaname + Saguru (Query LoRA)\nロード時に静的マージ"]
    ModeCheck -- "doc" --> ShortDoc["Kaname + Saguru (Doc LoRA)\nロード時に静的マージ"]

    LengthCheck -- "No (長文経路 > 1,024 B)" --> Chunker["固定 1,024 B チャンク分割\n(fixed_1024, UTF-8 文字境界保護)"]
    Chunker --> ChunkEncode["各チャンクを Kaname (sym) で\n独立エンコード (N x 768)"]
    ChunkEncode --> Wrapper["Tabanu (長文ラッパー)\n3 層 Transformer + 残差集約 (9.6M params)"]

    BaseSym --> Norm["L2 正規化 (768 次元単位ベクトル)"]
    ShortQuery --> Norm
    ShortDoc --> Norm
    Wrapper --> Norm
```

---

## 2. 設計原則

本モデルはトークナイザーレスかつテーブルフリーで設計しています。`nn.Embedding` 層は 0、バイト埋め込みルックアップテーブル（`use_byte_table`）も無効のため、未知語（OOV）や新語、記号、コード断片、多言語混在文字列でも語彙分割による劣化や `<unk>` が発生しません。

`mode="sym"` かつ 1,024 B 以下の入力は、基盤エンコーダ Kaname と完全に同一の経路を通過します（CPU FP32 / CUDA FP32 / CUDA BF16 すべてでビット一致を検証済み）。一方、1,024 B を超える入力（`sym` / `query` / `doc` すべて、`long_query_rule="w_long"`）は UTF-8 文字境界を壊さずに最大 1,024 B のチャンク列へ分割され、各チャンクを Kaname で符号化したのち 3 層 Transformer 残差ラッパー Tabanu で単一の 768 次元ベクトルへ集約します。

---

## 3. コンポーネント詳細

### 3.1 基盤エンコーダ: Kaname (`miidu_embedding/kaname/`)

Kaname のパラメータ数は 15,303,168（全保存パラメータの約 58.0%）です。バイト特徴抽出（`byte_features.py`）では、生の UTF-8 バイト値（0〜255）からルックアップテーブルを用いずに決定論的なビット・文字種・UTF-8 構造特徴量を連続表現として生成します。続いて可変スパン分割（`span_segmenter.py`）でバイト列を動的にスパン単位へ集約し、階層型エンコーダ（`hierarchical_encoder.py`, `composer.py`, `encoder_b2_biattn.py`）で双方向アテンションおよび階層合成器により 768 次元ベクトルへ射影します。

### 3.2 短文検索アダプタ: Saguru (`miidu_embedding/saguru/`)

Saguru のパラメータ数は 1,438,720（全保存パラメータの約 5.5%）です。検索タスクの非対称性（クエリと文書）に対応するため、`query` 用と `doc` 用に独立した LoRA アダプタ（rank = 16）を学習しています。推論ロード時（`load_miidu_bundle`）に `merge_lora` で Kaname へ静的マージされるため、推論時の追加レイテンシは小さく抑えられます（RTX 5070 BF16 実測で query +1.02%、doc +0.47%）。

### 3.3 長文ラッパー: Tabanu (`miidu_embedding/tabanu/`)

Tabanu のパラメータ数は 9,644,033（全保存パラメータの約 36.5%）です。チャンク分割（`chunk_packer.py`）では `pack_mode="fixed_1024"` を採用し、UTF-8 マルチバイト文字の途中で切断しないようにしながら 1,024 B 以内のチャンク列へ分割します。1 回のバッチ呼び出しあたり最大チャンク数 32、最大チャンクバイト数 16,384 B で分割実行されます。

ラッパー集約（`wrapper_composer.py`, `long_wrapper_encoder.py`）では、`W_res`（残差接続付き）× `I_vec1`（単一ベクトルインターフェース）× 3 層 Transformer によりチャンク列全体の文脈を統合し、768 次元の長文ベクトルを生成します。入力長の上限は `PROFILE_MAX_BYTES` で制御でき、次の 4 プロファイルから選択できます。

- `unbounded`: 上限なし（既定・JMTEB 28 タスク評価で使用）
- `deploy_8k`: 8,192 B 上限
- `extrap_16k`: 16,384 B 上限
- `stress_32k`: 32,768 B 上限

---

## 4. パラメータ・ファイル内訳

| コンポーネント | 重みファイル | パラメータ数 | ファイルサイズ | 役割 |
| --- | --- | ---: | ---: | --- |
| Kaname | `Miidu-Kaname-v0.1.safetensors` | 15,303,168 | 61.2 MB | 短文 `sym` 経路および長文チャンク符号化器 |
| Saguru | `Miidu-Saguru-v0.1.safetensors` | 1,438,720 | 5.8 MB | `query` / `doc` 役割別 LoRA（ロード時静的マージ） |
| Tabanu | `Miidu-Tabanu-v0.1.safetensors` | 9,644,033 | 38.6 MB | 3 層 Transformer 残差集約器 |
| 合計 | 3 ファイル | 26,385,921 | 105.6 MB | `nn.Embedding == 0`, `use_byte_table == False` |

---
