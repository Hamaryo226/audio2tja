"""Read the reference catalogue once per job; rebuild chart statistics on local additions."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import song_library

from knowledge import Library

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts/catalog/build.py"
DEFAULT = ROOT / "references/knowledge.json"
LOCAL = Path(os.environ.get("AUDIO2TJA_HOME") or Path.home() / ".audio2tja").expanduser() / "local.json"
CACHE = LOCAL.parent / "references"


@dataclass
class Settings:
    library: Library | None
    player: Path | None
    report: dict
    warnings: list
    regions: dict | None = None


def read(path):
    obj = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError(f"JSONの形式を確認してください — {path.name}")
    return obj


def load(path):
    try:
        raw = path.read_bytes()
        library = Library(json.loads(raw.decode("utf-8-sig")))
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"配置辞典が不正です — {path.name}") from exc
    return library, hashlib.sha256(raw).hexdigest()


def snapshot(root):
    if not root.is_dir():
        raise ValueError("参考フォルダが見つかりません")
    hashes = []
    for p in root.rglob("*.tja"):
        if not p.is_file():
            continue
        if not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("参考フォルダ外を指すTJAは使用できません")
        hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
    if not hashes:
        raise ValueError("参考フォルダにTJAがありません")
    if len(hashes) != len(set(hashes)):
        raise ValueError("重複するTJAがあります")
    return frozenset(hashes)


def refresh(folder, base, configured):
    """Never replace the curated catalogue or the source. Reject partial scans and stale caches."""
    files = snapshot(folder)
    if base and files == base[0].hashes:
        return base[0], base[1], "current"
    if configured and base and not base[0].hashes <= files:
        raise ValueError("辞典に登録済みのTJAが変更または削除されています")
    if not BUILDER.is_file():
        raise ValueError("配置辞典の集計スクリプトが見つかりません")
    # Invalidate on compiler changes too. No cache lookup by mtime or song title.
    code = b"".join(BUILDER.with_name(k).read_bytes() for k in ("build.py", "tja.py", "patterns.py"))
    digest = hashlib.sha256(code + "".join(sorted(files)).encode()).hexdigest()
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / (digest + ".json")
    if cache.is_file():
        try:
            library, signature = load(cache)
            if library.hashes == files:
                return library, signature, "cached"
        except (OSError, ValueError):
            pass
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        data = Path(tmp) / "data"
        cmd = [sys.executable, "-X", "utf8", "-B", str(BUILDER), str(folder.resolve()), "-o", str(data)]
        run = subprocess.run(cmd, capture_output=True, encoding="utf8", errors="replace", timeout=300)
        if run.returncode:
            reason = run.stderr.strip().splitlines()
            raise ValueError(
                "配置辞典の再集計に失敗しました — " + (reason[-1][:180] if reason else "TJA")
            )
        path = data / "knowledge.json"
        library, signature = load(path)
        if files != library.hashes or snapshot(folder) != files:
            raise ValueError("集計中に参考フォルダが変更されました")
        os.replace(path, cache)
    return library, signature, "rebuilt"


def resolve(knowledge="auto", reference_dir=None, player="auto", collection="auto"):
    if isinstance(knowledge, Settings):
        return knowledge
    warnings = []
    local = read(LOCAL) if LOCAL.is_file() and (player == "auto" or knowledge == "auto") else {}
    if player == "auto":
        configured = local.get("player")
        player = ROOT / configured if configured else None
        if player is not None and not player.is_file():
            warnings.append("登録した個人設定がないため、個人設定なしで生成しました")
            player = None
    if player in (None, "off"):
        player = None
    else:
        player = Path(player)
    report = dict(status="off", player=player.name if player else None)
    if player:
        report["player_sha256"] = hashlib.sha256(player.read_bytes()).hexdigest()
    if knowledge in (None, "off"):
        if collection not in ("auto", "off"):
            raise ValueError("追加統計には配置辞典が必要です")
        if reference_dir not in (None, "off"):
            raise ValueError("辞典を無効にした状態で参考フォルダは指定できません")
        return Settings(None, player, report, warnings)
    if knowledge != "auto" and reference_dir not in (None, "off"):
        raise ValueError("固定辞典と参考フォルダは同時に指定できません")
    explicit = reference_dir not in (None, "off")
    directory = (
        reference_dir
        if explicit
        else (local.get("reference_dir") if knowledge == "auto" and reference_dir is None else None)
    )
    path = DEFAULT if knowledge == "auto" else Path(knowledge)
    base = None
    if not explicit:
        if knowledge != "auto" or path.is_file():
            base = load(path)
        if not base and not directory:
            if collection not in ("auto", "off"):
                raise ValueError("追加統計の利用には基準の配置辞典が必要です")
            warnings.append("配置辞典が見つからないため従来の採点で生成しました")
            report["status"] = "unavailable"
            return Settings(None, player, report, warnings)
    status = "fixed"
    if directory:
        try:
            library, digest, status = refresh(Path(directory).expanduser().resolve(), base, not explicit)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            if explicit or not base:
                raise ValueError(f"参考フォルダを利用できません — {exc}") from exc
            warnings.append(f"参考フォルダの更新を見送り、保存済みの配置辞典を使用しました — {exc}")
            library, digest = base
            status = "fallback"
    else:
        library, digest = base
    report.update(status=status, sha256=digest, **library.summary)
    if collection == "auto" and (explicit or knowledge != "auto"):
        collection = "off"
    report["collection"] = song_library.attach(library, collection)
    if report["collection"]["mode"] == "unavailable":
        warnings.append("追加の譜面統計がないため、従来の配置辞典を使用しました")
    marks = (
        local.get("regions")
        if player and local.get("player_sha256") == report.get("player_sha256")
        else None
    )
    return Settings(library, player, report, warnings, marks)


def configure(folder, player, archive=None, reviews=()):
    import regions
    import coach
    import nuance

    folder = Path(folder).resolve(strict=True)
    player = Path(player).resolve(strict=True)
    snapshot(folder)
    if not any(c in read(player) for c in coach.COURSES):
        raise ValueError("個人設定を指定してください")
    for course in coach.COURSES:
        coach.bias(player, course)
        nuance.settings(player, course)
    if archive and coach.profile(json.loads(Path(archive).read_text("utf-8-sig"))) != read(player):
        raise ValueError("評価履歴から個人設定を再現できません")
    data = dict(
        reference_dir=str(folder),
        player=str(player),
        player_sha256=coach.signature(player).lower(),
        regions=regions.link(archive, reviews) if archive else {},
    )
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL.parent) as tmp:
        p = Path(tmp) / "local.json"
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
        os.replace(p, LOCAL)
    return len(data["regions"])


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference-dir", required=True, type=Path)
    cli.add_argument("--player", required=True, type=Path)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--reviews", type=Path, nargs="+")
    args = cli.parse_args()
    if bool(args.archive) != bool(args.reviews):
        cli.error("--archive と --reviews を両方指定してください")
    print(
        "Linked reviewed songs:",
        configure(args.reference_dir, args.player, args.archive, args.reviews or []),
    )
