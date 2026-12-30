# 同じ音源で配置を比較する

## 解析結果を固定する

既定では `~/.audio2tja/audio/` に数値の特徴量を保存する。`AUDIO2TJA_HOME` を指定した場合はその下の `audio/` を使う。デコード後のサンプル、解析処理の版、依存ライブラリ、選択した分離・歌唱解析方式、モデルの場所や更新情報などで区別する。曲名が同じでも内容が違えば別の解析になる。

| 指定 | 動作 |
| --- | --- |
| `--cache auto` | 一致すれば再利用し、未作成や破損時は計算する |
| `--cache require` | 一致しなければ止める。A/BのB案はこの設定 |
| `--cache refresh` | 再解析して該当するキャッシュを更新する |
| `--cache off` | 読み書きしない |

BPM・小節頭・拍子は数値化した音源の特徴から毎回求める。★や作風は解析後の設定なので、同じキャッシュを使って変更できる。完全な音源や歌詞のテキストはキャッシュに格納しない。歌声のスペクトルなど音源由来のデータを含むため、キャッシュは手元で管理する。容量の自動整理は行わない。不要な `.npz` は生成終了後に削除できる。

`analysis.json` の `audio_cache.status` が `hit` なら再利用済み。`features` は解析結果の識別子。初めて保存する場合は `miss`、破損時の再作成は `rebuilt`。書込み不能でも通常生成は続行して警告する。

~~~sh
python scripts/generate.py song.ogg --levels 8,9 -o output/A
python scripts/generate.py song.ogg --levels 8,9 --style technical --cache require -o output/B
python scripts/compare.py output/A output/B -o output/stats.csv
python scripts/ab.py --from-folders output/A output/B -o output/listen
~~~

`compare.py` は単曲の出力同士、または相対配置が同じ一括出力同士を比較する。音源ファイル、解析結果、小節頭、テンポ、拍子、コースが一致し、生成後のTJAが書き換わっていないことを確認する。旧版に解析識別子がない場合だけ、事情を確認して `--allow-unmatched-features` を使える。この場合、解析一致を検証できない行は `same_features=False` になる。A/B投票にはこの例外は使えない。

## 音取りと構成

- `courses.<course>.evidence` は判定音符1打ごとの小節、枠、時刻、色、推定した音の種類、主役、強さ、調整理由。小節は1始まり、枠は0始まり。`offset_ms` は検出した発音から譜面の打点を引いたミリ秒で、正なら発音が後。対応する発音がないときは空欄。連打類の始点と終端は `sustain_evidence` に記録する。
- `bridges` はグリッド上の発音検出に直接対応しなかった打点数。分離した楽器や歌が支持するものも含む。`alignment.weak` はその中でパートの根拠も弱い候補。`alignment.unselected` は強い発音を検出したが採用しなかった位置。休符や別パートの場合がある。再生して判断する。
- `arrangement.blocks` は4・8・16小節の反復、違う語尾、導入や展開を示す。端数の区間は短くなる。`phrase_breaths` は音楽が落ち着く語尾で任意の打点予算を減らした候補。実際に打点を変更した履歴は `timing_edits` に記録する。
- 補助統計を使う4拍子のおに・裏おに★6以上では、フレーズの打点を組み直した案と、従来の打点計画を優先した案を両方評価する。どちらにも同じ音源特徴と仕上げを適用する。配置の計算量は増える。
- `knowledge.phrase_color.instrument_changes` は楽器の強い対比に基づく配色変更。`variations` は4〜9打の同じ型が異なる楽曲フレーズに現れたときの弱い内部音の変更。明確な反復や強い打点は維持する。
- `difficulty_estimate` は平均密度、最密4秒、最長16分、16分間隔率、複合率から、同じコースで最も近い参考★を推定する。`range` はスコアが近い候補の幅。少数標本・候補の競合・参考からの乖離には `uncertain` が付く。指定した★の自動変更はしない。

## 音取りをどこで採用したか

~~~sh
python scripts/generate.py song.ogg --levels 8,9 --rhythm-policy whole --review -o output/whole
python scripts/generate.py song.ogg --levels 8,9 --rhythm-policy auto --cache require --review -o output/auto
python scripts/compare.py output/whole output/auto -o output/rhythm.csv
python scripts/ab.py --from-folders output/whole output/auto -o output/listen-rhythm
~~~

`whole` は曲単位の判定で終了する。既定の `auto` は再構成案を曲全体で見送った場合だけ、コース別に小節内の差分を検討する。比較対象外の曲では、この指定で打点は変わらない。試聴画面の「音取りの選択」で、採用した打点や見送った小節の前後に移動できる。ここで鳴るのは出力した譜面の音。変更前と聴き比べる場合は A/B を使う。

`analysis.json` の `arrangement.rhythm_comparison` を次の順に読む。

1. `whole_choice` は再構成案（`proposed`）か従来案（`stable`）。おに・裏おにを一緒に生成するときは、片方の負荷超過でも全曲採用を見送る。`reasons` に保護小節の欠落（`protected`）、最も忙しい2秒の同手移動増加（`peak`）、交互打ち・利き手始動の負荷増加が0.004を超えた場合（`alternate`・`lead`）、総合コスト増加が0.25を超えた場合（`score`）をすべて記録する。
2. `stable`・`proposed`・`final` は曲単位のコスト。補助打×0.35、裏付けの弱い打点×1、未採用の強い発音×0.22、両運手の速い同手移動×0.05を合計する。低い方が良い。`courses` の各差は再構成案から従来案を引いた値。`changed_bars` は配色なども含み、`timing_bars` は通常音符と大音符の打点時刻を比較する。
3. 最終の `choice` が `hybrid` なら部分採用あり。`local.Oni` または `local.Edit` の `accepted` に小節（1始まり）、追加・削除した位置（`added`・`removed`、0始まり）、発音の根拠と改善量が残る。近い打点の移動はまとめて判定し、同じ小節で複数件採ることもある。`skipped` は見送り箇所、`rejected` は理由別の件数。比較CSVの `recovered_bars` はコース別、判定とコストは曲単位なので二重に数えない。

部分採用では共通打点の配色を保ち、発音とのずれが24ミリ秒以内の追加や、発音とパートの裏付けがともに弱い補助打の休符化を検討する。保護小節、反復する入り、大音符と連打、他コースと共通の打点の削除には制限がある。変更を重ねるたび、元の譜面と比べて速い同手移動が新たな位置に生じないか、1・2・4秒の負荷、最長の16分、休みなく叩く時間、ドドカ・カドカ・カカカの回数を調べる。判定は運手の推定に基づくため、体感は試聴や演奏で確かめる。

## 運手と反復を考慮した候補を比べる

~~~sh
python scripts/generate.py song.ogg --levels 8,9 --planning classic -o output/classic
python scripts/generate.py song.ogg --levels 8,9 --planning phrase --cache require --review --preview -o output/phrase
python scripts/compare.py output/classic output/phrase -o output/phrases.csv
~~~

初回の再構成案が全曲判定を通ればそのまま使う。見送った場合、既定の `phrase` は同じ解析結果と従来の打数計画からもう一組の候補を作る。配置の計算が最大で2回から3回に増える。`classic` は追加計算を省く。`--rhythm-policy` はどちらの方式でも部分採用を使うかを制御する。

- **候補を作るとき**　3案または6案の配色を付けたあと、フレーズの採点前に、同じ拍に現れた別案の打点・配色を比較する。16分のグリッドで拍ごとの打数を保ち、弱い打点から発音とのずれが22ミリ秒以内の明瞭な音へ移す候補を作る。拍頭、歌のアクセント、保護した小節、大音符のある拍を避け、フレーズ末尾の拍は移動しない。既存の打点計画や別の候補で一致している反復の冒頭2拍を保護する。後半に違う応答がある場合はその違いを残す。
- **候補をつなぐとき**　直前の小節から運手を追い、変更前後の両運手で負荷や新たな速い同手移動を確認する。異なる案をつなぐ箇所では、各案を単独で続けた場合を上回る境界の負荷に追加の減点を与える。
- **仕上げたあと**　部分採用を有効にしていれば、全曲判定を通った追加案でも初回案の有効な打点を拾える。両方式の出力を比較し、総合コストが下がっても、各コースの運手・未採用の強い発音・反復の入り・3連打の偏り・1秒、2秒、4秒の同手移動などが悪化した場合は従来方式を残す。

`arrangement.rhythm_comparison.planning` は追加案を試した曲だけに付く。`classic_reasons` は初回案の見送り理由、`selected` は追加案の採否、`reasons` は追加案の見送り理由。`classic` と `phrase` は各方式のコスト。曲単位の値はコース間で合計しない。

`planning.courses` 内の `tested` と `changes` は各候補に対する検討件数と、候補内で決めた変更件数。後者は打点移動（`attack`）、運手に合わせた配色（`travel`）、反復の配色（`return`）に分かれる。`timing_bars` と `voicing_bars` は従来方式と追加案の差がある小節番号（1始まり）。後者には大小だけが違う小節も含む。見送り時にも検討内容が残る。比較CSVの `B_phrase_timing_bars` と `B_phrase_voicing_bars` は、Bで追加案を採用した場合だけ埋まる。実際のAとBの全変更小節は `bars` を確認する。

## 好みを学ばせる

~~~sh
python scripts/ab.py song.ogg --levels 8,9 --b-focus drums --b-style technical -o output/pair
~~~

`ab.html` で差のある小節を選ぶ。1〜16小節、コースごとに、同じ開始位置からAとBを再生する。Aは通常案、Bの主役と作風は変更できる。差がないコースは投票対象から外す。全く同じ譜面になった場合は別の作風で再試行する。

総合、音合わせ、配色、休み、反復、複合、大音符、難所から観点を決める。好きな方を選んでJSONを保存する。複数の投票と従来の評価をまとめる例を示す。

~~~sh
python scripts/coach.py --fit old-ratings.json duels.json --archive output/history.json -o output/profile.json
python scripts/generate.py next.ogg --player output/profile.json --review --preview -o output/next
~~~

同じ2譜面・区間・コース・観点は後の投票で上書きする。「同じ」は正負の重みを付けず、選んだ観点の特徴量が等しい投票でも重みは増えない。差のある有効な投票または通常評価が少なくとも1件必要。おに・裏おに、導入・通常・ゴーゴーを分けて重みを抑え、次の生成でフレーズ候補の順位に使う。`arrangements.duel_scores` が各候補の補正値。投票を理由に特定の譜面をそのまま再現したり、補助打だけを増やしたりしない。

投票ファイル、履歴、プロファイル、音源入りの試聴フォルダは非公開で管理する。既存の履歴を残す場合は、前回の履歴JSONを次の `--fit` に含める。
