"""Cache decoded-audio features, before beat choices or any chart-specific mutations."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile
import zlib

import numpy as np

from analysis import Features, extract, grid, pitch_track
import reference_source
import stems
import vocal

MODES = ("auto", "refresh", "require", "off")
ARRAYS = ("times", "strength", "bands", "energy", "parts", "details", "pitch")
VOICE = ("attack", "hold", "breath", "spectrum")


def fingerprint(audio, rate, separation, lyrics, pitch):
    pcm = np.ascontiguousarray(audio)
    source = hashlib.sha256(str((rate, pcm.shape, pcm.dtype.str)).encode())
    source.update(memoryview(pcm).cast("B"))
    method = stems.backend(separation)
    key = source.copy()
    key.update(str((method, separation, lyrics, pitch, sys.version_info[:2])).encode())
    # Changes to the arranger, player preferences and CLI chart options are intentionally independent.
    for name in ("analysis", "audio_cache", "instruments", "stems", "vocal", "word_times"):
        key.update(Path(__file__).with_name(name + ".py").read_bytes().replace(b"\r\n", b"\n"))
    packages = ["numpy", "scipy"]
    if method == "demucs":
        packages.extend(("torch", "torchaudio"))
        paths = [stems.cache_path()]
        if lyrics in ("auto", "whisper"):
            packages.extend(("faster-whisper", "ctranslate2"))
            folder = vocal.model_folder()
            paths.append(Path(os.environ.get("TJA_WHISPER_PYTHON", sys.executable)))
            if folder:
                paths.extend(
                    Path(folder) / n
                    for n in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
                )
        for path in paths:
            key.update(str(path.resolve()).encode())
            if path.is_file():
                stat = path.stat()
                key.update(str((stat.st_size, stat.st_mtime_ns)).encode())
    for package in packages:
        try:
            ver = version(package)
        except PackageNotFoundError:
            ver = "absent"
        key.update((package + ver).encode())
    return source.hexdigest(), key.hexdigest()


def encode(f):
    values = {k: getattr(f, k) for k in ARRAYS if getattr(f, k) is not None}
    if f.vocals is not None:
        values.update({k: f.vocals[k] for k in VOICE})
    return values


def digest(meta, values):
    stamp = hashlib.sha256(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
    for name, arr in sorted(values.items()):
        stamp.update(str((name, arr.shape, arr.dtype.str)).encode())
        stamp.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return stamp.hexdigest()


def save(path, meta, values, stamp):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / "audio.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), stamp=stamp, **values)
        os.replace(tmp, path)


def read(path, key, duration):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        values = {k: z[k] for k in ARRAYS + VOICE if k in z.files}
        stamp = str(z["stamp"])
    if meta["key"] != key or meta["duration"] != duration or stamp != digest(meta, values):
        raise ValueError("stale cache")
    f = Features(
        **{k: values.get(k) for k in ARRAYS},
        duration=duration,
        separation=meta["method"],
        lyrics=meta["lyrics"],
    )
    if meta["vocal"] is not None:
        f.vocals = dict(report=meta["vocal"], **{k: values[k] for k in VOICE})
    if len(f.times) != len(f.strength) or f.bands.shape != (len(f.times), 4):
        raise ValueError("invalid features")
    return f, stamp


def analyze(audio, rate, bpm, meter, offset, separation, lyrics, pitch, mode):
    if mode not in MODES:
        raise ValueError("解析キャッシュのモードが不正です")
    source, key = fingerprint(audio, rate, separation, lyrics, pitch)
    path = reference_source.LOCAL.parent / "audio" / f"{key}.npz"
    status = mode
    f = None
    if mode in ("auto", "require"):
        try:
            f, stamp = read(path, key, len(audio) / rate)
            status = "hit"
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            EOFError,
            zipfile.BadZipFile,
            zlib.error,
        ) as exc:
            if mode == "require":
                raise ValueError(
                    "一致する解析キャッシュがありません。先に --cache auto で解析してください"
                ) from exc
            status = "miss" if not path.exists() else "rebuilt"
    if f is None:
        f = extract(audio, rate)
        f.lyrics = lyrics
        edges, meter = grid(f, bpm, meter, offset)
        stems.attach(f, audio, rate, separation)
        if pitch:
            f.pitch = pitch_track(audio, rate)
        values = encode(f)
        meta = dict(
            key=key,
            method=f.separation,
            lyrics=lyrics,
            duration=f.duration,
            vocal=f.vocals["report"] if f.vocals else None,
        )
        stamp = digest(meta, values)
        if mode != "off":
            if f.separation != stems.backend(separation) or (
                lyrics == "whisper" and (not f.vocals or f.vocals["report"]["method"] != "whisper")
            ):
                status = "fallback"
            else:
                try:
                    save(path, meta, values, stamp)
                except OSError:
                    status = "unwritable"
    else:
        edges, meter = grid(f, bpm, meter, offset)
    return f, edges, meter, dict(status=status, audio=source, key=key, features=stamp)
