# MiniMax H3プロンプト強化（Ollama）

日本語の動画アイデアと、必要に応じてI2V用の参照画像を受け取り、ローカルで動作するOllamaを使ってMiniMax H3向けの英語プロンプトを生成するComfyUIカスタムノードです。

このノードはMiniMax H3本体、Ollama、モデルファイルを含みません。プロンプト生成だけを担当します。

## 主な機能

- 日本語の動画アイデアを英語の動画生成プロンプトへ変換
- I2V用の参照画像をOllama Visionモデルで解析
- MiniMax H3向けのカメラ、動き、連続性、音声を指定
- BGM、効果音、セリフの有効・無効を個別に設定
- Ollamaのローカルモデル一覧をノード内の候補として表示
- 画像をMiniMax H3用のサイズへ整える補助ノードを同梱

## インストール

ComfyUIの`custom_nodes`フォルダで、次のコマンドを実行します。

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/congshanxia32-a11y/ComfyUI-minimax-h3-ollama-prompt.git
```

その後、Ollamaを別途インストールして起動し、少なくとも1つのテキスト生成モデルを用意してからComfyUIを再起動してください。

```bash
ollama pull <使用するモデル名>
```

Ollamaやモデルの自動ダウンロードは行いません。

## 必要なもの

- ComfyUI
- Ollama
- テキスト生成に対応したOllamaモデル
- 参照画像を使う場合は、画像入力に対応したVisionモデル

既定のOllama URLは次のとおりです。

```text
http://127.0.0.1:11434
```

## 使い方

1. Ollamaを起動します。
2. ComfyUIに`MiniMax H3プロンプト強化（Ollama）`を追加します。
3. `日本語の動画アイデア`に、作りたい動画の内容を入力します。
4. 必要に応じて`Load Image`などのIMAGE出力を参照画像入力へ接続します。
5. テキスト生成モデルと、画像を使う場合はVisionモデルを選択します。
6. 出力された`english_prompt`をMiniMax H3ワークフローのプロンプト入力へ接続します。

IMAGE入力がない場合は、テキストモデルだけでプロンプトを生成します。IMAGE入力がある場合は、参照画像を解析して人物、服装、構図、環境、照明、重要な小道具などの連続性情報をプロンプトへ反映します。

## 出力形式

出力は、MiniMax H3のT2VA/I2VA向けに整えた英語のプロンプトです。

- `integrated_multimodal_description`：映像と音の時間順の展開
- `overall_soundscape`：環境音、動作音、非言語の人声
- `non_diegetic_music`：映像内の出来事に属さないBGM。指定がなければ`N/A`
- カメラワークには`Push In`、`Tracking Shot`、`Pan Right`などの表現を使用
- セリフは`<d>[English] ...</d>`形式で保持
- Markdown、JSON、説明文、翻訳メモなどは出力しない

IMAGEを接続した場合、出力には次のI2VA参照指定が含まれます。

```text
For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.
```

## 音声設定

BGM、効果音、セリフは個別に有効・無効を切り替えられます。

無効にした音声要素はプロンプト内の内容から除外され、モデルが勝手に追加しにくいように明示的な制約も付加されます。

セリフを有効にした場合、入力したセリフの内容と言語を保持するように指示します。

## Mature / Non-Graphicモード

`content_mode`で`Mature / Non-Graphic`を選択すると、成人の登場人物を前提にした、非グラフィックな成人向け表現のガイダンスを追加します。

このモードでは、未成年または年齢が曖昧な人物、強制・不同意、性的暴力、近親相姦、露骨な性行為、グラフィックな解剖表現などを扱わないように指示します。

これはプロンプト生成時のガイダンスであり、下流のMiniMax H3ワークフローに対するコンテンツフィルターではありません。利用するモデルやサービス側の規約にも従ってください。

## 画像とプライバシー

IMAGEを接続すると、最初の1枚がBase64形式で設定されたOllama URLへ送信されます。既定の`127.0.0.1`ではローカル処理ですが、リモートのOllamaサーバーを設定した場合は画像が外部サーバーへ送信される可能性があります。

機密画像を扱う場合は、Ollama URLとネットワーク設定を確認してください。

## MiniMax H3公式資料

- [MiniMax H3 T2VA/I2VAプロンプトガイド](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
- [MiniMax H3フルリファレンスプロンプトガイド](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)

本ノードは参照画像を1枚だけ扱うため、主にT2VA/I2VA形式を使用します。複数の参照画像、動画、音声素材を扱うフルリファレンス形式には対応していません。

## ライセンス

このノードのコードはMIT Licenseで公開しています。MiniMax H3、Ollama、および各Ollamaモデルのライセンスはそれぞれの配布元の条件に従ってください。
