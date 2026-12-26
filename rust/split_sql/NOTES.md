# Notes: split_sql

This crate ports `split_sql` from `heros_rl/rewards.py` into safe, standard-library Rust, splitting SQL strings on `;` outside single quotes, double quotes, `--` line comments, and `/* ... */` block comments.

## Design decisions

1. **Unicode scalar scanning (`Vec<char>`)**: Python indexes strings by codepoint, not UTF-8 byte. Collecting `sql.chars()` ensures identical index progression for multi-byte literals, identifiers, and emojis without byte-boundary slicing errors.
2. **Exact comment and quote parity over docstring extras**: Although the Python docstring mentions dollar quotes, the implementation handles only `'`, `"`, `--`, and `/* ... */`, inserts `\n` for terminated line comments, drops nothing between block comment delimiters, and breaks on unterminated comments. The Rust port mirrors those exact rules so every parity fixture matches.
3. **Plain `Vec<String>` return type with `#![forbid(unsafe_code)]`**: Because the Python function accepts any `str` and never raises, returning `Vec<String>` directly avoids synthetic error variants while keeping zero `unwrap`, `expect`, or `panic` calls.

## Interviewer questions

1. Q: Why did you omit PostgreSQL `$$` dollar-quoting?
   A: The original Python implementation in `heros_rl/rewards.py` does not implement dollar-quoting despite mentioning it in the docstring, and parity requires matching the shipped behavior rather than changing semantics.
2. Q: How do you handle escaped quotes inside literals or identifiers?
   A: When the scanner sees the active quote character followed immediately by the same quote character, it appends both and advances past the pair so doubled quotes (`''` or `""`) never close the string early.
3. Q: What happens on an unterminated `/*` block comment or `--` line comment?
   A: Matching the Python code, scanning stops immediately at the comment start and any buffered text before it is trimmed and returned as the final statement if non-empty.
