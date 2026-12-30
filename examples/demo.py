"""Synthesize a short test track locally, then generate, inspect and audition both charts."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

import numpy as np


def track(path):
    rate = 22050
    rng = np.random.default_rng(232)
    beat = 60 / 150
    audio = np.zeros(round(rate * (1.2 + 64 * beat)))
    for n in range(64):
        start = 0.4 + n * beat
        i = round(rate * start)
        t = np.arange(round(rate * beat)) / rate
        root = (110, 146.83, 130.81, 98)[(n // 4) % 4]
        bass = np.sin(2 * np.pi * root * t) * np.exp(-7 * t)
        kick = np.sin(2 * np.pi * (68 * t + 2 * (1 - np.exp(-50 * t)))) * np.exp(-19 * t)
        audio[i : i + len(t)] += 0.28 * bass + 0.54 * kick
        if n % 2:
            audio[i : i + len(t)] += rng.normal(0, 0.23, len(t)) * np.exp(-45 * t)
        pattern = (0, 2, 3) if n % 4 == 3 else (0, 2)
        for k in pattern:
            j = round(rate * (start + k * beat / 4))
            x = np.arange(round(0.085 * rate)) / rate
            pitch = root * (4, 6, 5, 8)[(n + k) % 4]
            audio[j : j + len(x)] += 0.19 * np.sin(2 * np.pi * pitch * x) * np.exp(-27 * x)
    with wave.open(str(path), "wb") as dst:
        dst.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        dst.writeframes((np.tanh(audio) * 28000).astype("<i2").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("demo-output"))
    args = parser.parse_args()
    script = Path(__file__).resolve().parents[1] / "scripts/generate.py"
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "Pulse Garden.wav"
        track(source)
        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-B",
                str(script),
                str(source),
                "--separation",
                "hpss",
                "--lyrics",
                "off",
                "--player",
                "off",
                "--reference-dir",
                "off",
                "--levels",
                "8,9",
                "--preview",
                "--review",
                "-o",
                str(args.out_dir),
            ],
            check=True,
        )
    print((args.out_dir / "review.html").resolve())


if __name__ == "__main__":
    main()
