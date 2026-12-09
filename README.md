---
title: ゴルフスイング分析
emoji: 🏌️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# ゴルフスイング分析｜コマ調整オーバーレイ版

既知の長さの棒を基準に、P1（アドレス）からの腰の中心の左右・上下の移動量をP1〜P10で表示します。正面・後方の動画に対応しています。プレビューにはコマ調整のスライダーと前後ボタンが重なって表示され、「上へ」「下へ」で位置を切り替えられます。「ライン設定」はポップアップで開きます。

## Hugging Face Spaces で動かす

1. [Hugging Face](https://huggingface.co/new-space) で新しい Space を作成し、SDK に **Docker**（Blank）、ハードウェアに無料の **CPU basic** を選びます。
2. このリポジトリの中身（`app.py`、`core.py`、`web_components.py`、`web_ui.css`、`requirements.txt`、`Dockerfile`、`README.md` など）を Space のリポジトリへそのまま入れます。
3. Space が `Dockerfile` からイメージをビルドし、ポート 7860 でアプリを起動します。この README 先頭の設定（`sdk: docker`、`app_port: 7860`）が Space の設定として読み込まれます。
4. 骨格解析のAIモデル（MediaPipe Pose Landmarker Heavy）はビルド時に取得します。取得できなかった場合は最初の骨格解析時に取得します。

画面は NiceGUI で作っています。編集中の内容は同じブラウザーのタブで再読み込みしても復元されます（Spaceが再起動すると消えます）。

## パソコンで起動する

Python 3.11 または 3.12 を用意し、このフォルダーで次を実行して `http://localhost:7860` を開きます。

```text
python -m pip install -r requirements.txt
python app.py
```

Docker が使える場合は `docker build -t golf-swing .` と `docker run -p 7860:7860 golf-swing` でも起動できます。

## 腰の移動量を測る

動画をAI骨格解析し、P1をアドレスに合わせます。「基準棒・腰の移動量」を開き、「基準棒で腰の移動量を測る（cm）」で棒の長さを入力し、映像上で棒の両端をクリックします。カメラを固定し、棒と腰が同じ奥行きになるように撮影してください。表示値は画面上の2D推定値です。

Windowsでは、展開後に `start_windows.bat` で起動できます。詳しい操作は [日本語ガイド](README_日本語.md) を参照してください。
