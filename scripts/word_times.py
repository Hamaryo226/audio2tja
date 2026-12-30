"""Local, isolated faster-whisper worker. Only timestamps and repetition flags cross stdout."""

import json
import sys
import unicodedata
from collections import Counter

import numpy as np


def align(audio, folder):
    from faster_whisper import WhisperModel

    model = WhisperModel(folder, device="cpu", compute_type="int8", local_files_only=True, cpu_threads=4)
    segments, _ = model.transcribe(
        audio,
        language="ja",
        word_timestamps=True,
        beam_size=2,
        condition_on_previous_text=False,
        vad_filter=False,
    )
    marks = []
    for seg in segments:
        if seg.no_speech_prob > 0.65:
            continue
        for word in seg.words or []:
            key = "".join(c for c in unicodedata.normalize("NFKC", word.word).casefold() if c.isalnum())
            if key and word.probability >= 0.55 and 0.025 <= word.end - word.start <= 2.5:
                marks.append((word.start, key))
    counts = Counter(word for _, word in marks)
    return [(float(t), len(key) >= 2 and counts[key] > 1) for t, key in marks]


if __name__ == "__main__":
    samples = np.frombuffer(sys.stdin.buffer.read(), dtype="<f4")
    print(json.dumps(align(samples, sys.argv[1])))
