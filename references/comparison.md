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
- 補助統計を使う4拍子・★6以上では、フレーズの打点を組み直した案と、従来の打点計画を優先した案を両方評価するため、配置の計算量は増える。`arrangement.rhythm_comparison` の `choice` に採用案、`reasons` に保護区間や負荷の制約が残る。どちらにも同じ音源特徴と仕上げを適用する。
- `knowledge.phrase_color.instrument_changes` は楽器の強い対比に基づく配色変更。`variations` は4〜9打の同じ型が異なる楽曲フレーズに現れたときの弱い内部音の変更。明確な反復や強い打点は維持する。
- `difficulty_estimate` は平均密度、最密4秒、最長16分、16分間隔率、複合率から、同じコースで最も近い参考★を推定する。`range` はスコアが近い候補の幅。少数標本・候補の競合・参考からの乖離には `uncertain` が付く。指定した★の自動変更はしない。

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
