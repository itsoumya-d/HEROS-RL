"""Runs the original `split_sql` of this repo and writes fixtures/split_sql.json.

The Rust core in rust/split_sql must give the same answer for every case.
"""

import dataclasses
import enum
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from heros_rl.rewards import split_sql  # noqa: E402

# Each case: ("short_name", [first argument, second argument, ...]).
CASES = [
    # 6 normal cases
    ("simple_two_statements", ["SELECT 1; SELECT 2;"]),
    ("single_quoted_semicolon", ["INSERT INTO t VALUES ('a;b'); SELECT 'it''s; ok';"]),
    ("double_quoted_identifier", ['CREATE TABLE "a;b" ("c" TEXT); DROP TABLE "a;b";']),
    ("line_comment_with_semicolon", ["-- skip; this\nSELECT 1; -- trailing; comment"]),
    ("block_comment_with_semicolon", ["/* a; b */ SELECT /* c; d */ 1; SELECT 2"]),
    ("trailing_without_semicolon", ["ALTER TABLE users ADD COLUMN bio TEXT;\nUPDATE users SET bio = 'hi'"]),
    # 6 hard cases
    ("empty_input", [""]),
    ("zero_statements_only_comments", ["-- only a comment;\n/* and block; */  ;; "]),
    ("limit_unterminated_block_comment", ["SELECT 1; SELECT 2 /* unterminated; comment"]),
    ("negative_unterminated_quote", ["SELECT 'abc; def"]),
    ("unicode_identifiers_and_literals", ["SELECT 'café; 東京 🚀';\u00a0UPDATE \"Üb\" SET x = 'Ω';"]),
    ("duplicate_semicolons_and_escaped_quotes", ["SELECT 'a''''b';;;SELECT \"x\"\"y\";;"]),
]


def call(args):
    """Calls the original function with the arguments of one case."""
    return split_sql(*args)


def plain(value):
    """Turns a result into plain JSON data."""
    if dataclasses.is_dataclass(value):
        return plain(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def main():
    cases = []
    for name, args in CASES:
        case = {"name": name, "args": plain(args)}
        try:
            case["expected"] = plain(call(args))
        except Exception as error:
            case["error"] = type(error).__name__
        cases.append(case)
    data = {"unit": "split_sql", "source": "heros_rl/rewards.py:split_sql", "cases": cases}
    out = ROOT / "fixtures" / "split_sql.json"
    out.parent.mkdir(exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"{len(cases)} cases written to fixtures/split_sql.json")


if __name__ == "__main__":
    main()
