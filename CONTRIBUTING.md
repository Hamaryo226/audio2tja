# 開発に参加する

修正の提案や再現できる不具合の報告を歓迎します。変更はテーマごとにまとめてください。

## 動作確認

リポジトリ直下で、基本の依存関係を入れた環境から実行します。

~~~sh
python -m pip install -r requirements.txt
python -X utf8 -B -m unittest discover -s scripts -p "test_*.py"
python -X utf8 -B -m unittest discover -s scripts/catalog -p "test_*.py"
python -X utf8 examples/demo.py -o output/demo
~~~

追加の音源を配布せずに再現できるよう、テストでは短いクリック音や合成リズムを使います。既存の出力先は再利用せず、新しいフォルダを指定してください。音源変換のテストにはFFmpegを使います。分離や認識の追加モデルが必要なテストを導入する場合は、通常のテストと分けてください。

## 主なファイル

| ファイル | 役割 |
| --- | --- |
| [scripts/generate.py](scripts/generate.py) | 単曲と一括処理、TJA出力、構造と時刻の再確認 |
| [scripts/analysis.py](scripts/analysis.py)・[scripts/stems.py](scripts/stems.py) | 発音、BPM、小節頭、音源分離 |
| [scripts/audio_cache.py](scripts/audio_cache.py)・[scripts/compare.py](scripts/compare.py) | 解析条件の識別と比較表 |
| [scripts/listening.py](scripts/listening.py)・[scripts/phrases.py](scripts/phrases.py) | 打点ごとの根拠と長いフレーズの再登場 |
| [scripts/ab.py](scripts/ab.py)・[scripts/duels.py](scripts/duels.py) | 区間ごとの試聴と選好学習 |
| [scripts/arrange.py](scripts/arrange.py)・[scripts/phrasing.py](scripts/phrasing.py) | 候補の作成と選択、リズムと配色 |
| [scripts/planning.py](scripts/planning.py)・[scripts/rhythm.py](scripts/rhythm.py) | 採点前の運手と反復、仕上げ後の比較と部分採用 |
| [scripts/triple_color.py](scripts/triple_color.py)・[scripts/hand_balance.py](scripts/hand_balance.py)・[scripts/peaks.py](scripts/peaks.py) | 3打の配色と運手、局所的な難所 |
| [scripts/catalog](scripts/catalog) | 手元のTJAから統計を作る処理 |
| [assets/review.html](assets/review.html) | 試聴・評価ページのテンプレート |

配色を変えるときは発音位置、大小、連打の終端、保護したフレーズも確認します。運手を変える場合は、交互打ちと利き手始動の両方を比較します。試聴画面の変更では生成したHTMLをブラウザーで開き、音源の読み込み、コース切り替え、難所への移動を確認します。

## 報告と公開データ

- OS、Pythonのバージョン、実行オプション、期待した結果と実際の結果を記載してください。
- ログを添付するときは端末のパス、ユーザー名、メモ、曲の識別情報を除いてください。
- 曲ファイル、既存の譜面、録音、打音入り試聴ファイル、評価履歴、個人用辞典、重みのバイナリをコミットしないでください。生成結果は `output/` に置くとGitの対象外になります。
- 統計ファイルを更新する場合は、元の音源を必要としない検証方法と、対象数・指標の変化を説明してください。
