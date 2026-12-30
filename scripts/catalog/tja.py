"""Read the TJA subset used by the local reference set. No audio or score data."""

from dataclasses import dataclass
from fractions import Fraction as F
from pathlib import Path
import hashlib
import re
import math

COURSES = ("Easy", "Normal", "Hard", "Oni", "Edit")
NAMES = dict(zip(COURSES, ("かんたん", "ふつう", "むずかしい", "おに", "裏おに")))
ALIASES = {key: c for i, c in enumerate(COURSES) for key in (str(i), c.upper())}
ALIASES.update(URA="Edit", EXTRA="Edit")


@dataclass(frozen=True)
class Note:
    code: str
    sec: float
    beat: F
    bar: int
    phase: F
    bpm: float
    hot: bool
    scroll: float
    epoch: int

    @property
    def color(self):
        return "D" if self.code in "13" else "K"

    @property
    def big(self):
        return self.code in "34"


@dataclass
class Chart:
    title: str
    course: str
    level: int
    route: str
    bpm: float
    offset: float
    measures: list
    events: list
    flags: set

    @property
    def notes(self):
        return [e for e in self.events if e.code in "1234"]

    @property
    def label(self):
        return NAMES[self.course] + ("・" + self.route if self.route else "")

    @property
    def id(self):
        return f"{self.title}｜{self.label}"


def decode(path):
    raw = path.read_bytes()
    encs = ["utf-16"] if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ["utf-8-sig", "cp932"]
    for enc in encs:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            pass
    raise ValueError(f"文字コードを判定できません {path.name}")


def split_routes(lines):
    start = [i for i, line in enumerate(lines) if line.startswith("#BRANCHSTART")]
    if not start:
        return {"": lines}
    if len(start) != 1 or lines.count("#BRANCHEND") != 1:
        raise ValueError("複数の分岐は要個別確認")
    a, b = start[0], lines.index("#BRANCHEND")
    markers = [i for i in range(a + 1, b) if lines[i] in ("#N", "#E", "#M")]
    if not markers or markers[0] != a + 1:
        raise ValueError("分岐開始位置")
    result = {}
    for i, j in zip(markers, markers[1:] + [b]):
        key = lines[i][1]
        if key in result:
            raise ValueError("分岐名の重複")
        result[key] = lines[:a] + lines[i + 1 : j] + lines[b + 1 :]
    return result


def timed(title, course, level, route, bpm, offset, lines):
    base = bpm
    sec = -offset
    beat = F()
    length = F(4)
    buffer = ""
    commands = []
    events = []
    measures = []
    flags = set()
    hot = False
    scroll = 1.0
    epoch = 0
    opened = False
    for line in lines:
        if line.startswith("#"):
            cmd, *args = line.split(maxsplit=1)
            arg = args[0] if args else ""
            if cmd in ("#BARLINEOFF", "#BARLINEON", "#SECTION"):
                continue
            if cmd not in ("#GOGOSTART", "#GOGOEND", "#MEASURE", "#BPMCHANGE", "#SCROLL", "#DELAY"):
                raise ValueError(f"未対応の命令 {line}")
            if buffer and cmd == "#MEASURE":
                raise ValueError("小節内拍子変更")
            if buffer:
                flags.add("inline")
            commands.append((len(buffer), cmd, arg))
            continue
        line = re.sub(r"\s+", "", line)
        if not re.fullmatch("[0-9,]+", line):
            raise ValueError(f"未対応の記号 {line[:12]}")
        for ch in line:
            if ch != ",":
                buffer += ch
                continue
            cells = buffer or "0"
            n = len(cells)
            idx = 0
            local = F()
            for k, code in enumerate(cells):
                while idx < len(commands) and commands[idx][0] == k:
                    _, cmd, arg = commands[idx]
                    idx += 1
                    if cmd == "#BPMCHANGE":
                        bpm = float(arg)
                        flags.add("bpm")
                        if not math.isfinite(bpm) or bpm <= 0:
                            raise ValueError("BPM")
                    elif cmd == "#MEASURE":
                        length = 4 * F(arg)
                        if length <= 0:
                            raise ValueError("拍子")
                        if length != 4:
                            flags.add("meter")
                    elif cmd == "#GOGOSTART":
                        hot = True
                    elif cmd == "#GOGOEND":
                        hot = False
                    elif cmd == "#SCROLL":
                        scroll = float(arg)
                    elif cmd == "#DELAY":
                        sec += float(arg)
                        flags.add("delay")
                        epoch += 1
                if not k:
                    start = sec
                if code != "0":
                    if opened != (code == "8"):
                        raise ValueError(f"連打の不整合 {len(measures) + 1}小節")
                    opened = code in "5679"
                    events.append(
                        Note(code, sec, beat, len(measures) + 1, local, bpm, hot, scroll, epoch)
                    )
                beat += length / n
                local += length / n
                sec += 60 * float(length / n) / bpm
            if idx != len(commands):
                raise ValueError("小節末の命令")
            measures.append((length, start, sec))
            buffer = ""
            commands = []
    if buffer or opened:
        raise ValueError("未終端の小節または連打")
    if any(y.sec < x.sec - 1e-7 for x, y in zip(events, events[1:])):
        flags.add("overlap")
    if not any(e.code in "1234" for e in events):
        raise ValueError("判定音符がありません")
    return Chart(title, course, level, route, base, offset, measures, events, flags)


def parse(path):
    text, encoding = decode(path)
    lines = [line.split("//", 1)[0].strip() for line in text.splitlines()]
    headers = {}
    charts = []
    body = None
    seen = set()
    for s in lines:
        if not s:
            continue
        if body is None:
            if s.upper() == "#START":
                body = []
            elif s.upper().startswith("#START"):
                raise ValueError("複数プレイヤー用譜面は要個別確認")
            elif ":" in s:
                key, _, val = s.partition(":")
                headers[key.strip().upper()] = val.strip()
            continue
        if s.upper() != "#END":
            body.append(s.upper())
            continue
        c = ALIASES[headers["COURSE"].upper()]
        if c in seen:
            raise ValueError(f"{c} の重複")
        seen.add(c)
        for route, lines in split_routes(body).items():
            charts.append(
                timed(
                    headers["TITLE"],
                    c,
                    int(headers["LEVEL"]),
                    route,
                    float(headers["BPM"]),
                    float(headers.get("OFFSET", 0)),
                    lines,
                )
            )
        body = None
        for field in ("COURSE", "LEVEL"):
            headers.pop(field)
    if body is not None or not charts:
        raise ValueError("譜面が空か #END がありません")
    wave = headers.get("WAVE", "")
    meta = dict(
        file=path.name,
        encoding=encoding,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        audio=bool(wave and Path(wave).name == wave and path.with_name(wave).is_file()),
    )
    return charts, meta


def collect(root):
    root = Path(root)
    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".tja"),
        key=lambda p: str(p.relative_to(root)),
    )
    songs = {}
    manifest = {}
    for p in files:
        try:
            charts, info = parse(p)
        except Exception as error:
            raise ValueError(f"{p.name}: {error}") from error
        title = charts[0].title
        if title in songs or any(c.title != title for c in charts):
            raise ValueError(f"曲名の重複または混在 {title}")
        songs[title] = charts
        manifest[title] = info
    if not songs:
        raise ValueError("TJAが見つかりません")
    return songs, manifest
