"""Generate an original TaikoDive song folder from one audio file."""

import argparse
import copy
import audio_cache
import csv
import json
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import direction
import revisions
import coach
import instruments
import inspector
import numpy as np
import preference
import reference_source
import listening
import rhythm
import song_library
import regions
import soundfile as sf
import stems
from analysis import Features
from arrange import analyze_bars, arrange_all, climaxes
from difficulty import COURSES, LIMITS, TABLE, plan_levels


def decode(path):
    try:
        return sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        if path.suffix.lower() not in (".m4a", ".aac", ".mp3", ".opus", ".wma", ".flac", ".wav", ".ogg"):
            raise ValueError("対応していない音源形式です")
        if not shutil.which("ffmpeg"):
            raise ValueError("この形式のデコードにはFFmpegが必要です")
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-protocol_whitelist",
                "file",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "2",
                "-ar",
                "44100",
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            check=True,
        )
        return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2), 44100


def chart_text(title, wave, bars, meter, gogo, charts):
    tempos = [round(60 * meter / b.length, 6) for b in bars]
    lines = [
        f"TITLE:{title}",
        f"BPM:{tempos[0]}",
        f"WAVE:{wave}",
        f"OFFSET:{-bars[0].start:.6f}",
        f"DEMOSTART:{max(0, bars[gogo[0][0]].start) if gogo else 0:.3f}",
    ]
    for name, (rows, balloons, stats) in charts.items():
        lines.extend(["", f"COURSE:{name}", f"LEVEL:{stats['level']}"])
        if balloons:
            lines.append("BALLOON:" + ",".join(map(str, balloons)))
        lines.append("#START")
        if meter != 4:
            lines.append(f"#MEASURE {meter}/4")
        for i, row in enumerate(rows):
            if i and tempos[i] != tempos[i - 1]:
                lines.append(f"#BPMCHANGE {tempos[i]}")
            if any(i == a for a, _ in gogo):
                lines.append("#GOGOSTART")
            lines.append(row + ",")
            if any(i + 1 == b for _, b in gogo):
                lines.append("#GOGOEND")
        if gogo and gogo[-1][1] == len(bars):
            # TaikoDive commits a pending command on the next populated measure.
            lines.append("0,")
        lines.append("#END")
    return "\r\n".join(lines) + "\r\n"


def check(path, bars, charts, f, gogo):
    """Reconstruct the generated TJA subset from disk and compare every note to the grid."""
    tracks = {}
    finished = set()
    balloons = []
    for line in path.read_text(encoding="cp932").splitlines():
        if line.startswith("WAVE:") and not (path.parent / line[5:]).is_file():
            raise ValueError("WAVEの参照先がありません")
        if line.startswith("OFFSET:"):
            start = -float(line[7:])
        elif line.startswith("BPM:"):
            base = float(line[4:])
        elif line.startswith("COURSE:"):
            name = line[7:]
            tracks[name] = []
            balloons = []
        elif line.startswith("BALLOON:"):
            balloons = list(map(int, line[8:].split(",")))
        elif line == "#START":
            t, bpm, beats, count, roll, hot = start, base, 4, 0, False, False
            ranges = []
            padded = False
        elif line.startswith("#BPMCHANGE "):
            bpm = float(line.split()[1])
        elif line.startswith("#MEASURE "):
            beats = int(line.split()[1].split("/")[0])
        elif line in ("#GOGOSTART", "#GOGOEND"):
            if hot == (line == "#GOGOSTART"):
                raise ValueError("ゴーゴー区間が不正です")
            hot = not hot
            if hot:
                first = count
            else:
                ranges.append((first, count))
        elif line.endswith(","):
            if count == len(bars):
                if padded or line != "0," or not ranges or ranges[-1][1] != count:
                    raise ValueError("余分な小節があります")
                padded = True
                continue
            row = line[:-1]
            duration = 60 * beats / bpm
            if abs(t - bars[count].start) > 0.001 or row != charts[name][0][count]:
                raise ValueError(f"{name} {count + 1}小節目が設計と一致しません")
            for k, note in enumerate(row):
                if note == "0":
                    continue
                tick = t + duration * k / len(row)
                if not -0.0001 <= tick <= f.duration or abs(tick - bars[count].time(k)) > 0.001:
                    raise ValueError("音符の時刻が不正です")
                if roll != (note == "8") or note not in "12345678":
                    raise ValueError("連打の終端が不正です")
                roll = note in "567"
                if note == "7":
                    if not balloons or balloons.pop(0) <= 0:
                        raise ValueError("風船の打数が不正です")
                if note in "1234":
                    tracks[name].append((tick, note))
            count += 1
            t += duration
        elif line == "#END":
            if ranges != gogo or (ranges and ranges[-1][1] == count and not padded):
                raise ValueError("ゴーゴー区間が設計と一致しません")
            if (
                roll
                or hot
                or balloons
                or count != len(bars)
                or len(tracks[name]) != charts[name][2]["notes"]
            ):
                raise ValueError(f"{name} の小節数、音符数または区間の終端が不正です")
            finished.add(name)
    if finished != charts.keys():
        raise ValueError("コースが不足しています")
    return tracks


def preview(folder, audio, rate, track, filename="preview.wav"):
    # Original synthetic cues. Keep preview audio separate from WAVE.
    cues = np.zeros(len(audio), dtype="float32")
    x = np.arange(round(rate * 0.16)) / rate
    rng = np.random.default_rng(42)
    for tick, note in track:
        i = max(0, round(tick * rate))
        if note in "13":
            tone = np.sin(2 * np.pi * (132 * x + 1.6 * (1 - np.exp(-80 * x)))) * np.exp(-25 * x)
            tone += 0.22 * rng.standard_normal(len(x)) * np.exp(-220 * x)
        else:
            tone = (
                0.54 * np.sin(2 * np.pi * 852 * x)
                + 0.42 * np.sin(2 * np.pi * 1231 * x)
                + 0.26 * rng.standard_normal(len(x))
            ) * np.exp(-76 * x)
        tone *= 0.63 if note in "34" else 0.43
        cues[i : i + len(x)] += tone[: len(cues) - i]
    sf.write(folder / filename, np.tanh(0.62 * audio.mean(axis=1) + cues), rate)


def generate(
    path,
    output=None,
    course="all",
    focus="auto",
    title=None,
    bpm=None,
    offset=None,
    meter=None,
    make_preview=False,
    levels=None,
    ogg=False,
    ranges=None,
    separation="auto",
    style="auto",
    edit_style="auto",
    lyrics="auto",
    preferences=preference.DEFAULT,
    genre="auto",
    corrections=revisions.DEFAULT,
    player="auto",
    candidates=6,
    review=False,
    knowledge="auto",
    reference_dir=None,
    collection="auto",
    cache="auto",
    rhythm_policy="auto",
    planning="phrase",
):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("音源ファイルを指定してください")
    output = Path(output) if output else path.with_name(path.stem + "_tja")
    if output.exists():
        raise FileExistsError(f"上書き防止のため別の出力先を指定してください — {output}")
    if bpm is not None and not 40 <= bpm <= 320:
        raise ValueError("BPMは40〜320で指定してください")
    if offset is not None and not np.isfinite(offset):
        raise ValueError("OFFSETは有限の秒数で指定してください")
    if course not in ("pair", "all", *LIMITS) or meter not in (None, 3, 4):
        raise ValueError("コースまたは拍子が不正です")
    if lyrics not in ("auto", "off", "acoustic", "whisper"):
        raise ValueError("歌唱解析の指定が不正です")
    if candidates not in (3, 6):
        raise ValueError("候補数は3または6で指定してください")
    if rhythm_policy not in ("auto", "whole"):
        raise ValueError("音取りの選択方式が不正です")
    if planning not in ("phrase", "classic"):
        raise ValueError("候補の作成方式が不正です")
    if edit_style not in direction.EDIT_STYLES or (
        edit_style != "auto"
        and course not in ("pair", "Edit")
        and not (course == "all" and "Edit" in (levels or {}))
    ):
        raise ValueError("--edit-style は裏おにを出力するときに指定してください")
    original = unicodedata.normalize("NFC", (title or path.stem).strip())
    if not original or any(s in original for s in ("//", "\r", "\n", "\0")):
        raise ValueError("曲名に改行やコメント記号は使えません")
    title = original.encode("cp932", "replace").decode("cp932")
    # Decode the final Vorbis stream for timing. No repeated lossy compression.
    try:
        vorbis = path.suffix.lower() == ".ogg" and sf.info(path).subtype == "VORBIS"
    except sf.LibsndfileError:
        vorbis = False
    if (ogg or (path.suffix.lower() == ".mp3" and shutil.which("ffmpeg"))) and not vorbis:
        if not shutil.which("ffmpeg"):
            raise ValueError("OGG変換にはFFmpegが必要です")
        with tempfile.TemporaryDirectory() as tmp:
            encoded = Path(tmp) / "song.ogg"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(path),
                    "-map",
                    "0:a:0",
                    "-c:a",
                    "libvorbis",
                    "-q:a",
                    "6",
                    str(encoded),
                ],
                check=True,
            )
            if sf.info(encoded).subtype != "VORBIS":
                raise ValueError("OGG変換を確認できませんでした")
            return generate(
                encoded,
                output,
                course,
                focus,
                original,
                bpm,
                offset,
                meter,
                make_preview,
                levels,
                False,
                ranges,
                separation,
                style,
                edit_style,
                lyrics,
                preferences,
                genre,
                corrections,
                player,
                candidates,
                review,
                knowledge,
                reference_dir,
                collection,
                cache,
                rhythm_policy,
                planning,
            )
    settings = reference_source.resolve(knowledge, reference_dir, player, collection)
    audio, rate = decode(path)
    if not len(audio):
        raise ValueError("音源にサンプルがありません")
    f, edges, meter, cache_info = audio_cache.analyze(
        audio,
        rate,
        bpm,
        meter,
        offset,
        separation,
        lyrics,
        course in ("Oni", "Edit", "pair", "all"),
        cache,
    )
    if lyrics == "whisper" and (f.vocals is None or f.vocals["report"]["method"] != "whisper"):
        raise ValueError("単語の解析にはHDemucsとローカルの音声認識モデルが必要です")
    mix = Features(f.times, f.strength, f.bands, f.energy, f.duration)
    recovered = stems.add_onsets(f)
    bars, similarities = analyze_bars(f, edges, meter, with_similarity=True)
    gogo = climaxes(bars) if ranges is None else [(a - 1, b) for a, b in ranges]
    merged = []
    for a, b in gogo:
        if not 0 <= a < b <= len(bars) or (merged and merged[-1][1] > a):
            raise ValueError("ゴーゴー区間を重複のない小節順で指定してください")
        if merged and merged[-1][1] == a:
            a = merged.pop()[0]
        merged.append((a, b))
    gogo = merged
    targets, typical = plan_levels(bars, meter, levels or {})
    # Even a single exported course gets the same underlying anchors as in all.
    sequence = (*COURSES, "Edit") if course in ("pair", "Edit") or "Edit" in (levels or {}) else COURSES
    if course not in ("all", "pair"):
        sequence = sequence[: sequence.index(course) + 1]
    shared = dict(
        mix=mix,
        weights=preference.load(preferences),
        genre=genre,
        corrections=revisions.model(corrections),
        player=settings.player,
        candidates=candidates,
        library=settings.library,
        feedback=regions.for_audio(settings.regions, path, bars, meter, targets),
    )

    def arrange(grid_bars, replan, contexts=None, planned_calls=None):
        plan = {}
        charts = arrange_all(
            f,
            grid_bars,
            meter,
            gogo,
            targets,
            typical,
            sequence,
            focus,
            style,
            plan,
            edit_style,
            similarities,
            replan=replan,
            planned_calls=planned_calls,
            final_context=contexts,
            **shared,
        )
        return charts, plan

    compare_rhythm = (
        meter == 4
        and getattr(settings.library, "population", None) is not None
        and any(c in ("Edit", "Oni") and targets[c] >= 6 for c in sequence)
    )
    unchanged_bars = copy.deepcopy(bars) if compare_rhythm else None
    original_grid = copy.deepcopy(bars) if compare_rhythm and planning == "phrase" else None
    charts, plan = arrange(bars, True)
    if unchanged_bars is not None:
        contexts = {}
        stable, other = arrange(unchanged_bars, False, contexts)
        verdict = listening.compare(stable, charts)
        if verdict["choice"] == "stable":
            proposal = charts
            trial = None
            if original_grid is not None and contexts:
                # Build an independent slate on the original beat grid. The other
                # two passes may already have promoted individual bars to 48 slots.
                fresh_context = {}
                calls = {
                    c: rhythm.calls(rhythm.events(stable[c][0]), unchanged_bars, similarities)
                    for c in contexts
                }
                fresh, draft = arrange(original_grid, False, fresh_context, calls)
                trial = listening.compare(stable, fresh)
            if rhythm_policy == "auto":
                rhythm.combine(stable, proposal, contexts, unchanged_bars, typical, similarities, verdict)
            charts, plan, bars = stable, other, unchanged_bars
            if trial is not None:
                if rhythm_policy == "auto" and trial["choice"] == "proposed":
                    rhythm.combine(
                        fresh, proposal, fresh_context, original_grid, typical, similarities, trial
                    )
                decision = rhythm.evaluate_plan(
                    stable, fresh, verdict, trial, unchanged_bars, original_grid, similarities
                )
                if decision["selected"]:
                    charts, plan, bars, verdict = fresh, draft, original_grid, trial
                verdict["planning"] = decision
        verdict["policy"] = rhythm_policy
        verdict["planning_mode"] = planning
        plan["rhythm_comparison"] = verdict
    if course == "pair":
        charts = {c: charts[c] for c in ("Oni", "Edit")}
    elif course != "all":
        charts = {course: charts[course]}
    warnings = list(settings.warnings)
    if cache_info["status"] == "unwritable":
        warnings.append("解析キャッシュを保存できなかったため、今回はメモリ内で処理しました")
    if f.vocals and f.vocals["report"]["method"] == "acoustic-fallback":
        warnings.append("音声認識を利用できず、歌声の強弱から区切りを推定しました")
    if separation == "auto" and f.separation != "demucs":
        warnings.append("HDemucs未使用。打楽器・持続音の簡易分離で生成しました")
    if focus == "vocal" and f.separation != "demucs":
        warnings.append("歌声を単独で分離できないため中域を優先しました")
    if path.suffix.lower() == ".mp3":
        warnings.append("FFmpegが見つからないためWAVで保存しました")
    if title != original:
        warnings.append("CP932で表せない曲名の文字を置換しました")
    if len(set(np.round(np.diff(edges), 5))) > 1:
        warnings.append("推定したテンポ変更の前後を試聴してください")
    if meter == 3:
        warnings.append("3拍子と推定しました。小節の頭を確認してください")
    for name, (_, _, stats) in charts.items():
        ref = TABLE[name, stats["level"]]
        low, high = stats["reference_iqr"]
        if ref["sample"] < 20:
            warnings.append(f"{name} ★{stats['level']} の参考標本は20譜面未満です")
        if not low <= stats["density"] <= high:
            warnings.append(f"{name} ★{stats['level']} は比較群の密度の中央50%外です")
        if stats["peak4"] > ref["peak"] * 1.35:
            warnings.append(f"{name} の最密4秒間の負荷を確認してください")
        if stats["bridges"] > 0.20 * stats["notes"]:
            warnings.append(f"{name} は補助打が2割を超えます。フレーズの切れ目を確認してください")
        endurance = plan.get("edit_style") == "endurance" if name == "Edit" else plan["style"] == "drive"
        if stats["continuous"]["seconds"] > 20 and not endurance:
            a, b = stats["continuous"]["bars"]
            warnings.append(f"{name} {a}〜{b}小節の連続打に息継ぎが必要か確認してください")
        if stats["shared_pct"] is not None and stats["shared_pct"] < (80 if name == "Edit" else 90):
            warnings.append(
                f"{name} の下位コースとの共通打点が少なめです。★指定と音の取り方を確認してください"
            )
    if "Oni" in charts and "Edit" in charts:
        if charts["Oni"][0] == charts["Edit"][0]:
            warnings.append("おにと裏の配置が同じです。主役の音や★を再検討してください")
        elif (
            charts["Edit"][2]["same_color_pct"] is not None and charts["Edit"][2]["same_color_pct"] > 90
        ):
            warnings.append("表裏の共通打点の9割超が同色です。合いの手の違いを確認してください")
    info = dict(
        title=title,
        knowledge=settings.report,
        audio_cache=cache_info,
        instrument_cues=list(instruments.NAMES) if f.details is not None else [],
        separation=f.separation,
        vocal_analysis=f.vocals["report"] if f.vocals else {"method": "off"},
        arrangement=plan,
        recovered_onsets=recovered,
        seconds=round(f.duration, 3),
        meter=meter,
        focus=focus,
        bpm=round(meter * 60 / bars[0].length, 6),
        offset=round(-bars[0].start, 6),
        gogo=[gogo[0][0] + 1, gogo[0][1]] if gogo else None,
        gogo_ranges=[[a + 1, b] for a, b in gogo],
        warnings=warnings,
        courses={k: v[2] for k, v in charts.items()},
        bars=[],
    )
    for i, b in enumerate(bars):
        deviations = [abs(f.times[j] - b.time(k)) for k, (_, j) in b.hits.items()]
        error = round(1000 * np.median(deviations), 1) if deviations else None
        # Weak rejected transients can dominate the candidate median in a
        # sparse ending. Check the actual notes once per slot across courses.
        placed = {
            k for rows, _, _ in charts.values() for k, code in enumerate(rows[i]) if code in "1234"
        }
        offsets = [abs(f.times[b.hits[k][1]] - b.time(k)) for k in placed if k in b.hits]
        hit_error = round(1000 * np.median(offsets), 1) if offsets else None
        if hit_error is not None and hit_error > 32:
            warnings.append(f"{i + 1}小節目の打点を確認してください")
        elif b.power > 0.18 and error is None:
            warnings.append(f"{i + 1}小節目の拍位置を確認してください")
        info["bars"].append(
            dict(
                bar=i + 1,
                start=round(b.start, 5),
                bpm=round(meter * 60 / b.length, 5),
                slots=b.division,
                power=round(b.power, 3),
                median_error_ms=error,
                placed_error_ms=hit_error,
                bridge_slots=sorted(placed - b.hits.keys()),
                repeat_of=b.repeat + 1 if b.repeat is not None else None,
            )
        )
    # Include off-grid attacks in the confidence check, not just accepted candidates.
    strong = f.times[f.strength >= 0.6]
    if len(strong):
        aligned = [f.times[j] for b in bars for _, j in b.hits.values()]
        coverage = np.isin(strong, aligned).mean()
        info["strong_onset_coverage"] = round(float(coverage), 3)
        if coverage < 0.7:
            warnings.append("強い発音の3割以上がグリッド外です。BPMと拍の位置を確認してください")
    if bpm is None and typical >= 145:
        info["half_tempo_candidate"] = round(typical / 2, 4)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "song"
        folder.mkdir()
        # Keep the original Ogg Vorbis stream. Normalize other codecs to PCM for playback.
        if vorbis:
            wave = "song.ogg"
            shutil.copyfile(path, folder / wave)
        else:
            wave = "song.wav"
            sf.write(folder / wave, audio, rate, subtype="PCM_16")
        chart = folder / "chart.tja"
        chart.write_bytes(chart_text(title, wave, bars, meter, gogo, charts).encode("cp932"))
        tracks = check(chart, bars, charts, f, gogo)
        info["chart_sha256"] = coach.signature(chart)
        if make_preview and (course == "pair" or review):
            for name, track in tracks.items():
                preview(folder, audio, rate, track, f"preview-{name.lower()}.wav")
        elif make_preview:
            preview(folder, audio, rate, tracks[next(reversed(tracks))])
        (folder / "analysis.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
        )
        if review:
            inspector.write(folder, info, charts, wave, make_preview)
        folder.rename(output)
    return info


def generate_batch(source, dest, **options):
    """One output folder per song. Preflight names before creating anything."""
    source = source.resolve()
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError(f"出力先は新規フォルダにしてください — {dest}")
    extensions = {".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3", ".m4a", ".aac", ".opus", ".wma"}
    inputs = sorted(
        p
        for p in source.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
        and not (
            p.name
            in (
                "preview.wav",
                "preview-oni.wav",
                "preview-edit.wav",
                "preview-easy.wav",
                "preview-normal.wav",
                "preview-hard.wav",
                "song.ogg",
                "song.wav",
            )
            and (p.parent / "chart.tja").is_file()
        )
    )
    if not inputs:
        raise ValueError("対象の音源が見つかりません")
    folders = [p.relative_to(source).with_suffix("") for p in inputs]
    keys = [unicodedata.normalize("NFC", str(p)).casefold() for p in folders]
    names = set(keys)
    if len(keys) != len(names) or any(
        Path(k).parts[0] in ({"summary.csv", "index.html"} if options.get("review") else {"summary.csv"})
        or any(str(a) in names for a in Path(k).parents)
        for k in keys
    ):
        raise ValueError("出力名が重複します。別の曲名か個別の出力先を指定してください")
    options["knowledge"] = reference_source.resolve(
        options.get("knowledge", "auto"),
        options.get("reference_dir"),
        options.get("player", "auto"),
        options.get("collection", "auto"),
    )
    dest.mkdir(parents=True)
    errors = []
    reviewed = []
    with (dest / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "曲フォルダ",
                "コース",
                "★",
                "音符数",
                "BPM",
                "OFFSET",
                "平均打/秒",
                "4秒ピーク",
                "確認事項",
            ]
        )
        for path, folder in zip(inputs, folders):
            try:
                info = generate(path, dest / folder, **options)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                errors.append(path.name)
                writer.writerow(
                    ["./" + folder.as_posix(), "ERROR", "", "", "", "", "", "", "エラー " + str(exc)]
                )
                print(f"{path.name} — {exc}")
            else:
                for name, stats in info["courses"].items():
                    writer.writerow(
                        [
                            "./" + folder.as_posix(),
                            name,
                            stats["level"],
                            stats["notes"],
                            info["bpm"],
                            info["offset"],
                            stats["density"],
                            stats["peak4"],
                            " / ".join(info["warnings"]),
                        ]
                    )
                if options.get("review"):
                    reviewed.append(
                        (folder, {k: info[k] for k in ("title", "bpm", "warnings", "courses")})
                    )
                print(dest / folder / "chart.tja", flush=True)
            stream.flush()
    if reviewed:
        inspector.index(dest, reviewed)
    if errors:
        raise ValueError(
            f"{len(inputs)}曲中{len(errors)}曲が失敗しました。summary.csv を確認してください"
        )


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("audio", type=Path)
    arg.add_argument("-o", "--out-dir", type=Path, help="New folder (default: <audio stem>_tja)")
    arg.add_argument(
        "--course",
        choices=["pair", "all", *LIMITS],
        default=None,
        help="Default: pair (Oni + Edit). Use all for the four standard courses.",
    )
    group = arg.add_mutually_exclusive_group()
    group.add_argument("--level", type=int, help="Target stars for one course (default: Oni in all)")
    group.add_argument("--levels", help="Oni,Edit stars (8,10) or Easy,Normal,Hard,Oni[,Edit]")
    arg.add_argument("--gogo", help="Inclusive bar ranges, e.g. 9-16,33-40, or off")
    arg.add_argument(
        "--ogg", action="store_true", help="Require Ogg Vorbis output (FFmpeg for conversion)"
    )
    arg.add_argument("--focus", choices=["auto", "drums", "lead", "vocal", "bass", "fx"], default="auto")
    arg.add_argument(
        "--separation",
        choices=["auto", "demucs", "hpss", "off"],
        default="auto",
        help="Use local HDemucs when cached, otherwise harmonic/percussive separation",
    )
    arg.add_argument("--style", choices=direction.STYLES, default="auto")
    arg.add_argument("--genre", choices=direction.GENRES, default="auto", help="Rhythmic treatment")
    arg.add_argument(
        "--preferences", default=str(preference.DEFAULT), help="Local coefficient JSON or off"
    )
    arg.add_argument(
        "--lyrics",
        choices=("auto", "off", "acoustic", "whisper"),
        default="auto",
        help="Local vocal phrasing and optional Japanese word timing",
    )
    arg.add_argument(
        "--edit-style",
        choices=direction.EDIT_STYLES,
        default="auto",
        help="Direction of the alternate chart, with Oni unchanged",
    )
    arg.add_argument("--title")
    arg.add_argument(
        "--corrections", default=str(revisions.DEFAULT), help="Local edit model JSON or off"
    )
    arg.add_argument(
        "--player", default="auto", help="Personal profile created with coach.py, auto or off"
    )
    arg.add_argument("--knowledge", default="auto", help="Placement catalogue JSON, auto or off")
    arg.add_argument(
        "--collection",
        choices=song_library.MODES,
        default="auto",
        help="Additional bundled statistics for chart placement",
    )
    arg.add_argument(
        "--reference-dir", help="Build statistics from this TJA folder, or off to skip local updates"
    )
    arg.add_argument("--candidates", type=int, choices=(3, 6), default=6)
    arg.add_argument(
        "--planning", choices=("phrase", "classic"), default="phrase",
        help="Try a hand-aware phrase plan if the first reconstruction is rejected",
    )
    arg.add_argument("--review", action="store_true", help="Write a local interactive chart inspector")
    arg.add_argument(
        "--rhythm-policy",
        choices=("auto", "whole"),
        default="auto",
        help="Rescue supported local differences or choose only a whole-song plan",
    )
    arg.add_argument(
        "--cache", choices=audio_cache.MODES, default="auto", help="Local feature cache policy"
    )
    arg.add_argument("--bpm", type=float, help="Override automatic tempo with a fixed BPM")
    arg.add_argument("--offset", type=float, help="TJA OFFSET in seconds")
    arg.add_argument("--meter", type=int, choices=[3, 4])
    arg.add_argument(
        "--preview", action="store_true", help="Write synthesized note mixes (both courses in pair mode)"
    )
    args = arg.parse_args()
    if args.course is None:
        args.course = "all" if args.levels and args.levels.count(",") in (3, 4) else "pair"
    source = args.audio.resolve()
    dest = args.out_dir or source.with_name((source.name if source.is_dir() else source.stem) + "_tja")
    try:
        levels = {}
        if args.level is not None:
            levels["Oni" if args.course in ("pair", "all") else args.course] = args.level
        if args.levels is not None:
            values = [int(v) for v in args.levels.split(",")]
            if len(values) == 2 and args.course == "pair":
                levels = dict(zip(("Oni", "Edit"), values))
            elif len(values) in (4, 5) and args.course == "all":
                levels = dict(zip((*COURSES, "Edit"), values))
            else:
                arg.error("--levels は 8,10 または 3,4,6,8 の形式で指定してください")
        if any((name, level) not in TABLE for name, level in levels.items()):
            arg.error("★は Easy 1〜5、Normal 1〜7、Hard 1〜8、Oni 1〜10、Edit 6〜10 で指定してください")
        ranges = None
        if args.gogo is not None:
            ranges = (
                []
                if args.gogo == "off"
                else [tuple(map(int, r.split("-"))) for r in args.gogo.split(",")]
            )
            if any(len(pair) != 2 or pair[0] < 1 or pair[0] > pair[1] for pair in ranges):
                arg.error("--gogo は 9-16,25-32 のように指定してください")
        options = dict(
            course=args.course,
            focus=args.focus,
            title=args.title,
            bpm=args.bpm,
            offset=args.offset,
            meter=args.meter,
            make_preview=args.preview,
            levels=levels,
            ogg=args.ogg,
            ranges=ranges,
            separation=args.separation,
            style=args.style,
            edit_style=args.edit_style,
            lyrics=args.lyrics,
            preferences=None if args.preferences == "off" else Path(args.preferences),
            genre=args.genre,
            corrections=None if args.corrections == "off" else Path(args.corrections),
            player=args.player,
            knowledge=args.knowledge,
            reference_dir=args.reference_dir,
            collection=args.collection,
            candidates=args.candidates,
            review=args.review,
            cache=args.cache,
            rhythm_policy=args.rhythm_policy,
            planning=args.planning,
        )
        if args.audio.is_dir():
            if args.title is not None:
                arg.error("複数曲の曲名はファイル名から取得します")
            generate_batch(args.audio, dest, **options)
            return
        info = generate(args.audio, dest, **options)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        arg.error(str(exc))
    print((dest / "chart.tja").resolve())
    print(f"Audio cache {info['audio_cache']['status']}")
    rhythm_info = info["arrangement"].get("rhythm_comparison")
    if rhythm_info:
        print("Rhythm", rhythm_info["choice"], " / ".join(rhythm_info["reasons"]))
        if decision := rhythm_info.get("planning"):
            print("Phrase plan", "selected" if decision["selected"] else " / ".join(decision["reasons"]))
    kb = info["knowledge"]
    if "collection" in kb:
        print("Collection", kb["collection"]["mode"], kb["collection"].get("charts", 0))
    print(f"Knowledge {kb['status']}  Songs {kb.get('songs', 0)}  Player {kb.get('player') or 'off'}")
    print(f"Style {info['arrangement']['style']}  Separation {info['separation']}")
    print(f"Genre {info['arrangement']['genre']}  Vocals {info['vocal_analysis']['method']}")
    if "edit_style" in info["arrangement"]:
        print(f"Edit style {info['arrangement']['edit_style']}")
    print(f"BPM {info['bpm']}  OFFSET {info['offset']}  {info['meter']}/4")
    for name, stats in info["courses"].items():
        estimate = stats["difficulty_estimate"]
        print(
            f"{name}  Lv.{stats['level']}  {stats['notes']} notes  estimated Lv.{estimate['level']}"
            + ("?" if estimate["uncertain"] else "")
        )
    for message in info["warnings"][:8]:
        print(f"Warning: {message}")


if __name__ == "__main__":
    main()
