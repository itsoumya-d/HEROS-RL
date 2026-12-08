#!/usr/bin/env python3
"""Daily source watcher for HEROS-RL country compliance rules."""

from __future__ import annotations

import argparse
import difflib
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip > 0:
            self._skip -= 1
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "h4", "tr", "br", "section"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data.strip():
            self._chunks.append(data.strip() + " ")

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def strip_html(raw: str) -> str:
    """Strip HTML tags/scripts and normalize whitespace line by line."""
    parser = _TextExtractor()
    parser.feed(raw or "")
    parser.close()
    return parser.text()


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _infer_country(entry: dict[str, Any]) -> str:
    if entry.get("country"):
        return str(entry["country"]).strip().lower()
    src_id = str(entry.get("id") or "").strip().lower()
    if "-" in src_id:
        return src_id.split("-", 1)[0]
    return "general"


def _fetch_text(url: str, fixture_map: dict[str, str] | None, timeout_s: float) -> str:
    if fixture_map and url in fixture_map:
        return Path(fixture_map[url]).read_text(encoding="utf-8")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "HEROS-RL-SourceWatch/1.0 (+https://github.com/itsoumya-d/HEROS-RL)"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def run_watch(
    base_dir: Path = REPO_ROOT,
    today: str | None = None,
    tz_name: str | None = None,
    fixture_map: dict[str, str] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Check every source_url in sources.lock.json and record changes without editing rules."""
    lock_path = base_dir / "sources.lock.json"
    if not lock_path.is_file():
        return {"checked": 0, "changed": False, "errors": [f"FAILED {lock_path}: missing sources.lock.json"], "dated_files": [], "titles": []}

    tz = ZoneInfo(tz_name) if tz_name else (datetime.now().astimezone().tzinfo or ZoneInfo("UTC"))
    now = datetime.now(tz)
    day_str = today or now.date().isoformat()
    watch_dir = base_dir / "watch"
    latest_path = watch_dir / "latest.json"

    prev_sources: dict[str, Any] = {}
    if latest_path.is_file():
        try:
            prev_sources = json.loads(latest_path.read_text(encoding="utf-8")).get("sources", {})
        except (OSError, json.JSONDecodeError):
            prev_sources = {}

    lock_entries = json.loads(lock_path.read_text(encoding="utf-8")).get("sources", [])
    next_sources: dict[str, Any] = dict(prev_sources)
    changes_by_country: dict[str, list[dict[str, Any]]] = {}
    errors: list[str] = []

    for entry in lock_entries:
        url = str(entry.get("source_url") or "")
        src_id = str(entry.get("id") or url)
        authority = str(entry.get("authority") or "")
        country = _infer_country(entry)
        if not url:
            continue
        try:
            html_raw = _fetch_text(url, fixture_map, timeout_s)
        except Exception as exc:
            errors.append(f"FAILED {url}: {exc}")
            continue

        normalized = strip_html(html_raw)
        new_hash = hash_text(normalized)
        new_lines = normalized.splitlines()
        old_entry = prev_sources.get(url)

        if old_entry and old_entry.get("hash") and old_entry["hash"] != new_hash:
            old_lines = list(old_entry.get("text_lines") or [])
            diff_lines = [
                line for line in difflib.unified_diff(old_lines, new_lines, lineterm="", n=1)
                if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
            ][:50]
            changes_by_country.setdefault(country, []).append(
                {
                    "id": src_id,
                    "url": url,
                    "authority": authority,
                    "old_hash": old_entry["hash"],
                    "new_hash": new_hash,
                    "changed_lines": diff_lines,
                }
            )
            changed_at = now.isoformat()
        else:
            changed_at = old_entry.get("changed_at") if old_entry else None

        next_sources[url] = {
            "id": src_id,
            "country": country,
            "authority": authority,
            "hash": new_hash,
            "changed_at": changed_at,
            "text_lines": new_lines,
            "error": None,
        }

    watch_dir.mkdir(parents=True, exist_ok=True)
    dated_files: list[str] = []
    for country, changes in sorted(changes_by_country.items()):
        out_path = watch_dir / country / f"{day_str}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"country": country, "date": day_str, "changes": changes}, indent=2) + "\n",
            encoding="utf-8",
        )
        dated_files.append(str(out_path))

    latest_payload = {"checked_at": now.isoformat(), "timezone": str(tz), "sources": next_sources}
    if changes_by_country or not latest_path.is_file():
        latest_path.write_text(json.dumps(latest_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "checked": len(lock_entries),
        "changed": bool(changes_by_country),
        "errors": errors,
        "dated_files": dated_files,
        "titles": [f"Source changed: {', '.join(sorted(changes_by_country))} ({day_str})"] if changes_by_country else [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Daily watch for official HEROS-RL compliance sources.")
    parser.add_argument("--base-dir", type=Path, default=REPO_ROOT)
    parser.add_argument("--today", default=None)
    parser.add_argument("--tz", default=None)
    parser.add_argument("--fixture-map", type=Path, default=None)
    parser.add_argument("--summary-file", type=Path, default=None)
    args = parser.parse_args(argv)

    fmap = json.loads(args.fixture_map.read_text(encoding="utf-8")) if args.fixture_map else None
    res = run_watch(base_dir=args.base_dir, today=args.today, tz_name=args.tz, fixture_map=fmap)
    lines = [
        f"WATCH SUMMARY: checked={res['checked']} changed={str(res['changed']).lower()} errors={len(res['errors'])}",
        *res["errors"],
    ]
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    if args.summary_file:
        with args.summary_file.open("a", encoding="utf-8") as fh:
            fh.write(summary)
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"changed={'true' if res['changed'] else 'false'}\n")
            fh.write(f"issue_title={res['titles'][0] if res['titles'] else ''}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
