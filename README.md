# audio2tja

音源から太鼓のオリジナル譜面（`.tja`）を作り、ブラウザーで打音と配置を確認できるツールです。Pythonのコマンドラインと、Codexの `$audio-to-tja` スキルの両方で使えます。

Generate original TJA drum charts from local audio. Preview hits, inspect difficult passages, and tune the results with your own feedback. No API key or game installation is required.

[導入](#導入) · [最初の1曲](#最初の1曲) · [試聴と評価](#試聴と評価) · [仕組み](#仕組み) · [開発に参加する](CONTRIBUTING.md)

## できること

- BPM、小節頭、音の立ち上がり、サビや反復を推定。音源だけで作譜できます。
- 既定ではおにと裏おにを1ファイルに出力。難易度や★、歌・ドラム・ベースなどの主役を指定できます。
- 同じ手が面と縁を素早く行き来する区間を検出。1秒・2秒・4秒の難所を小節別に試聴できます。
- 発音と音符の時間差や、歌・楽器の手掛かりを1打ずつ表示します。2案の同じ小節を聴き比べ、好みを次の生成に反映できます。
- 複数の音源の一括処理、Ogg Vorbisへの変換、自分で評価した区間や手直しからの調整に対応します。

## 導入

Python 3.10以上を用意してください。基本機能には NumPy、SciPy、SoundFile を使います。Ogg Vorbisへの変換には `libvorbis` が使えるFFmpegが必要です。

### コマンドラインで使う

~~~sh
git clone https://github.com/Hamaryo226/audio2tja.git
cd audio2tja
python -m venv .venv
~~~

WindowsのPowerShellでは `.\.venv\Scripts\Activate.ps1`、macOS・Linuxでは `source .venv/bin/activate` で仮想環境を有効にします。環境によっては `python` を `python3` に置き換えてください。

~~~sh
python -m pip install -r requirements.txt
python -X utf8 examples/demo.py
~~~

デモは短いリズム音源を合成し、おに★8と裏おに★9を生成します。`demo-output/review.html` をブラウザーで開いてください。FFmpegや分離モデルは不要です。やり直す場合は `python examples/demo.py -o demo-output-2` のように別の出力先を指定します。

### Codexのスキルとして使う

リポジトリ直下の [SKILL.md](SKILL.md) がスキルの入口です。PowerShellで個人用のスキルディレクトリに置く例です。すでに上記でクローンしている場合は、そのフォルダを `audio-to-tja` という名前で配置しても使えます。

~~~powershell
git clone https://github.com/Hamaryo226/audio2tja.git "$HOME/.agents/skills/audio-to-tja"
python -m pip install -r "$HOME/.agents/skills/audio-to-tja/requirements.txt"
~~~

Codexでスキルを読み込んだら、依存関係を入れたPythonを使って次のように依頼できます。

> $audio-to-tja で「曲名.ogg」からおに★8と裏おに★9を作成してください。裏ではベースの動きを拾い、打音つきの試聴画面も作ってください。

## 最初の1曲

以下はリポジトリ直下での実行例です。音源のパスと出力先を置き換えてください。出力先には存在しないフォルダを指定します。

~~~sh
python -X utf8 scripts/generate.py "曲名.ogg" --levels 8,9 --preview --review -o "output/曲名"
~~~

| ファイル | 内容 |
| --- | --- |
| `chart.tja` | CP932の譜面。既定ではおに・裏おにを収録 |
| `song.ogg` または `song.wav` | 譜面と同じフォルダに置く再生用音源 |
| `analysis.json` | BPM、OFFSET、ゴーゴー、配置、運手、警告など |
| `review.html` | `--review` で作る試聴・評価画面 |
| `preview-oni.wav`、`preview-edit.wav` | `--preview` と表裏セットで作る打音つき音源 |

### よく使う指定

~~~sh
# おにだけを作る
python scripts/generate.py "曲名.wav" --course Oni --level 7 -o output/oni

# 通常4コースをまとめて作る
python scripts/generate.py "曲名.ogg" --levels 3,5,7,8 -o output/four

# 裏で別の楽器を拾い、テンポと小節頭を固定する
python scripts/generate.py "曲名.ogg" --edit-style alternate --bpm 150 --offset -0.35 --review --preview -o output/alt

# フォルダ内を一括処理し、Ogg Vorbisに変換する
python scripts/generate.py "音源フォルダ" --ogg --review --preview -o output/batch
~~~

一括処理はサブフォルダも対象です。`summary.csv` で曲ごとの成否を、`index.html` で試聴一覧を確認できます。全オプションは `python scripts/generate.py --help` で表示します。

## 試聴と評価

1. `review.html` で冒頭・サビ・終盤を聴き、打音が曲の拍に合うか確認します。`--offset -0.35` は第1小節頭を音源の0.35秒後に置く指定です。
2. 「局所的な難所」が表示されたら、グラフを押して前後を聴きます。移動回数や★は推定値です。実際の手順や体感難度と違う場合があります。
3. 好きな小節や直したい大音符を記録し、評価JSONを保存します。後から [評価の取り込み方](references/studio.md) に沿って個人設定を作れます。

テンポの揺れ、変拍子、弱起、歌と伴奏の重なりは誤認することがあります。必要に応じて `--bpm`、`--meter`、`--offset`、`--gogo` を指定し、別フォルダで比較してください。文字コードの都合で曲名の一部が置換される場合は `--title` を使います。

### 同じ解析結果でA/B評価する

~~~sh
python -X utf8 scripts/ab.py "曲名.ogg" --levels 8,9 -o output/pair
~~~

`output/pair/ab.html` を開き、コース、1〜16小節の範囲、評価の観点を選びます。Aは通常案、Bは既定で打楽器を優先した技術寄りの案です。「評価をJSONで保存」でダウンロードしたファイルを使って、次の曲に好みを反映できます。

~~~sh
python scripts/coach.py --fit "投票.json" --archive output/history.json -o output/player.json
python scripts/generate.py "次の曲.ogg" --player output/player.json --review --preview -o output/next
~~~

通常生成では数値化した解析結果をローカルの `~/.audio2tja/audio/` に保存します。保存・再利用を止める場合は `--cache off`、同じ解析が必須なら `--cache require` を指定します。試聴の手掛かり、キャッシュ、比較表、投票の扱いは [比較と個人設定のガイド](references/comparison.md) を参照してください。

4拍子で補助統計を使う★6以上のおに・裏おにでは、音取りを組み直した案をまず曲全体で評価します。全体で見送った場合も、原曲の発音と運手を確かめ、小節内の変更を個別に採用できます。`--review` の「音取りの選択」から採用・見送りの理由と該当箇所を確認できます。曲全体の判定だけで生成するには `--rhythm-policy whole` を指定します。

初回の再構成案を見送ったときは、既定の `--planning phrase` でもう一組の候補を作ります。音源解析を再利用し、フレーズを選ぶ前に交互打ち・利き手始動の両方で小節をまたぐ動きを調べます。同じ歌やリフの入りをそろえ、語尾の変化を残します。追加の配置計算を省くときや、従来版と比較するときは `--planning classic` を指定してください。

## 仕組み

| 目的 | ガイド |
| --- | --- |
| 配色、休み、複合の選び方 | [作譜ノート](references/oni.md) · [配置の考え方](references/placement.md) |
| 音源分離、歌の解析、作風の選択 | [HDemucsの準備](references/arrangement.md) · [歌と楽器の解析](references/performance.md) |
| 難所の調整、配置辞典、個人設定 | [生成エンジン](references/engine.md) |
| 自分の譜面や評価を使う | [学習と検証](references/learning.md) · [試聴と手直し](references/studio.md) |

通常は `--separation auto` で利用可能なローカルモデルを確認し、未準備ならHPSSで打楽器と持続音を分けます。4パート分離と歌の単語タイミング推定はオプションです。生成中にモデルの自動取得や音源の外部送信は行いません。

## データとライセンス

[MIT License](LICENSE) · Copyright © 2026 Hamaryo226

同梱するのはコード、資料、生成用の統計と係数です。元の楽曲、収録譜面、個人の評価履歴、HDemucs・Whisperの重みは含みません。各外部ツールやモデルにはそれぞれのライセンスがあります。

出力フォルダには元の楽曲を再生できるファイルが含まれます。公開する場合は音源や素材の利用条件を確認し、評価・設定ファイルは手元に保管してください。特定のゲームの公式ツールではありません。
