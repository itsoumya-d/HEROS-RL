//! Splits SQL scripts on semicolons outside quotes and comments. The Rust version of `split_sql` in `heros_rl/rewards.py`.
#![forbid(unsafe_code)]

/// Splits `sql` on `;` outside single/double quotes, `--` line comments, and `/* ... */` block comments.
pub fn split_sql(sql: &str) -> Vec<String> {
    let chars: Vec<char> = sql.chars().collect();
    let length = chars.len();
    let mut statements: Vec<String> = Vec::new();
    let mut buffer = String::new();
    let mut quote: Option<char> = None;
    let mut index: usize = 0;

    while index < length {
        let ch = chars[index];
        if let Some(q) = quote {
            buffer.push(ch);
            if ch == q {
                if index + 1 < length && chars[index + 1] == q {
                    buffer.push(chars[index + 1]);
                    index += 1;
                } else {
                    quote = None;
                }
            }
            index += 1;
            continue;
        }

        if ch == '\'' || ch == '"' {
            quote = Some(ch);
            buffer.push(ch);
            index += 1;
            continue;
        }

        if ch == '-' && index + 1 < length && chars[index + 1] == '-' {
            let mut newline = None;
            let mut scan = index;
            while scan < length {
                if chars[scan] == '\n' {
                    newline = Some(scan);
                    break;
                }
                scan += 1;
            }
            match newline {
                None => break,
                Some(nl) => {
                    index = nl + 1;
                    buffer.push('\n');
                    continue;
                }
            }
        }

        if ch == '/' && index + 1 < length && chars[index + 1] == '*' {
            let mut end = None;
            if index + 2 < length {
                let mut scan = index + 2;
                while scan + 1 < length {
                    if chars[scan] == '*' && chars[scan + 1] == '/' {
                        end = Some(scan);
                        break;
                    }
                    scan += 1;
                }
            }
            match end {
                None => break,
                Some(pos) => {
                    index = pos + 2;
                    continue;
                }
            }
        }

        if ch == ';' {
            let statement = buffer.trim();
            if !statement.is_empty() {
                statements.push(statement.to_string());
            }
            buffer.clear();
            index += 1;
            continue;
        }

        buffer.push(ch);
        index += 1;
    }

    let trailing = buffer.trim();
    if !trailing.is_empty() {
        statements.push(trailing.to_string());
    }
    statements
}
