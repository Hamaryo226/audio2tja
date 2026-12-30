"""Create a portable local review alongside a checked chart."""

import json
from html import escape
from urllib.parse import quote
from pathlib import Path
import coach

TEMPLATE = Path(__file__).resolve().parents[1] / "assets" / "review.html"


def write(folder, info, charts, wave, preview):
    courses = {}
    for name, (rows, _, stats) in charts.items():
        track = f"preview-{name.lower()}.wav" if preview else None
        data = {
            k: stats.get(k)
            for k in (
                "notes",
                "level",
                "density",
                "peak4",
                "connections",
                "visual",
                "arrangements",
                "sticking",
                "corrections",
                "link_review",
                "difficulty_estimate",
                "evidence",
                "sustain_evidence",
                "alignment",
                "timing_edits",
                "phrase_breaths",
            )
        }
        data["phrase_color"] = (stats.get("knowledge") or {}).get("phrase_color")
        rate = None
        if name in coach.COURSES:
            rate = coach.rating(folder / "chart.tja", name, [3] * 7)
            del rate["ratings"]
        courses[name] = dict(rows=rows, track=track, summary=data, rate=rate)
    details = dict(
        title=info["title"],
        seconds=info["seconds"],
        wave=wave,
        questions=coach.DETAIL_QUESTIONS,
        bars=info["bars"],
        meter=info["meter"],
        phrases=info["arrangement"]["phrases"],
        blocks=info["arrangement"].get("blocks", []),
        rhythm=info["arrangement"].get("rhythm_comparison"),
        hot=info["gogo_ranges"],
        courses=courses,
        warnings=info["warnings"],
    )
    payload = json.dumps(details, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    html = TEMPLATE.read_text("utf8").replace("@@DATA@@", payload)
    (folder / "review.html").write_text(html, encoding="utf8")


def index(folder, entries):
    labels = dict(Easy="かんたん", Normal="ふつう", Hard="むずかしい", Oni="おに", Edit="裏おに")
    cards = []
    for sub, info in entries:
        url = quote(sub.as_posix()) + "/review.html"
        courses = "".join(
            f"<span>{labels[name]} ★{v['level']}　{v['notes']}打</span>"
            for name, v in info["courses"].items()
        )
        message = escape("　".join(info["warnings"]))
        cards.append(
            f'<a href="{url}"><small>BPM {info["bpm"]:g}</small><b>{escape(info["title"])}</b>'
            f"<div>{courses}</div><em>{message}</em></a>"
        )
    page = """<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>譜面の試聴一覧</title><style>
body{margin:36px auto;width:min(92%,940px);background:#f4f3ee;color:#203342;font:16px/1.6 'Yu Gothic UI',Meiryo,sans-serif}
h1{font-size:26px;margin:0}p,small{color:#516373}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(355px,100%),1fr));gap:14px}
a{color:inherit;border-radius:16px;display:block;background:white;border:1px solid #d9dfde;padding:20px;text-decoration:none}
a:hover,a:focus-visible{background:#e6f7f1;border-color:#156359}b{display:block;font-size:20px;margin-bottom:16px;overflow-wrap:anywhere}
span{background:#e5f4ef;color:#145b50;padding:5px 10px;border-radius:6px;font-size:14px;display:inline-block;margin:2px}
em{font-style:normal;color:#914622;display:block}</style>
<small>audio2tja　/　譜面の試聴</small><h1>曲を選ぶ</h1>
<p>曲を開くと、難易度や試聴する区間を選べます。左右の表示は交互打ちの一例です。</p><main>"""
    (folder / "index.html").write_text(page + "".join(cards) + "</main></html>", encoding="utf8")
