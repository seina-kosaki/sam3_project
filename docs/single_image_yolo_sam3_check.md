# 単画像YOLO+SAM3動作確認ツール

## 目的

本APIと同じ推論経路で画像1枚を検証し、出力された結果を別APIの結果と手動で見比べられるようにする。別APIとの自動差分・比較機能は設けない。

## 入力・起動

- 単独実行スクリプトを `src/tests/` に追加する。画像パスはスクリプト内の定数で指定・変更する。
- `src/configs/capture.json` から本APIと同等の `prompt`、`min_score`、`yolo_confidence`、`checkpoint`、`bpe_path` を読み、`Sam3CapturePredictor` を `use_yolo=True` で利用する。YOLO重みなど、同predictorが参照する既存設定も本APIに従う。
- 指定画像から `CaptureSample` を組み立て、SHA256と実画像の幅・高さを設定する。capture対象全体の列挙やデータベースの初期化は行わず、1画像だけ処理する。
- 実行前にスクリプト内の `IMAGE_PATH` を対象画像のパスへ差し替える。相対パスはリポジトリルート基準とする。
- `uv run python src/tests/single_image_yolo_sam3_check.py` で実行する。

## 動作

- YOLO検出、bbox検証、SAM3推論、SAM3候補のフィルタリングは既存 `Sam3CapturePredictor` の経路を使う。これらの処理を複製せず、診断情報取得のためのYOLO再推論も行わない。
- 有効bboxが0件なら本APIと同じく、bboxなしでプロンプトのみのSAM3推論を行う。YOLO推論が失敗した場合は明示的なエラーで終了し、テキスト単独推論へ切り替えない。
- 1回の推論結果から、YOLO検出のbbox・scoreとSAM3候補のbbox・scoreをJSONへ記録する。各SAM3候補のmaskはPNGで保存し、そのファイルをJSONから参照できるようにする。
- 可視化画像には原画像を基に、YOLO bboxとSAM3 bbox/maskを識別可能に描画する。生成物を手動比較に使う。
- 出力はcombined可視化画像・JSON、YOLO単独可視化画像・JSON、mask PNGとする。元画像を上書きしない。
- YOLO単独のJSONと可視化には、同じ推論で得たYOLO bbox/scoreだけを記録・描画する。検出0件でも検出数0と空配列を記録し、元画像の複製を保存する。
- YOLO診断結果はpredictorの同一推論から返し、診断目的のYOLO再実行を行わない。

## 出力先

- 生成物は `src/tests/output/` に保存する。
- 画像ファイル名のstemを使い、`<stem>_visualization.png`、`<stem>_results.json`、`<stem>_sam3_mask_<候補番号>.png` とする。
- YOLO単独の結果は `<stem>_yolo_results.json`、YOLO bbox/confidenceだけの画像は `<stem>_yolo_visualization.png` とする。YOLO JSONにはsource image/path/hash/width/height、検出数、bbox/score一覧を記録する。
- JSONの `mask_png` と `visualization_png` はJSONファイルからの相対ファイル名である。
- 同名ファイルは次回実行時に置き換える。元画像のパスは出力先に使用しない。

## 制約

- `Sam3CapturePredictor` の推論・検証・フィルタ動作を独自実装で置き換えない。
- このツールの対象は単画像のローカルな動作確認であり、capture全体、DB、レビュー・公開処理は対象外。
- 対象はファイル内の画像パスで指定するローカルな1画像に限る。

## 受け入れ条件

1. `src/tests/` のスクリプトを単独実行でき、対象画像をファイル内定数で指定できる。
2. `capture.json` の合意済み推論設定を使い、既存 `Sam3CapturePredictor` のYOLO有効経路を通る。別のYOLO/SAM3推論や候補フィルタを実装しない。
3. `CaptureSample` のSHA256と寸法が実画像に一致し、capture全体の列挙やDB初期化なしに画像1枚を処理する。
4. 有効bbox 0件ではプロンプトのみで推論し、YOLO失敗時は明示エラーで終了する。
5. Combined JSONからYOLO bbox/score、SAM3 bbox/score、各mask PNGを確認でき、combined可視化画像で原画像・YOLO bbox・SAM3 bbox/maskを区別できる。YOLO単独JSON/可視化も確認でき、0件時は空配列と画像を出力する。
6. 別APIとの差分を自動計算せず、元画像を上書きしない。
7. 生成物は `src/tests/output/` に保存され、元画像は上書きされない。
8. 実装で `src/tests/` にファイルを追加する際は `docs/code-map.md` も更新する。新しい初出構文は避け、learning notesの更新は不要。
