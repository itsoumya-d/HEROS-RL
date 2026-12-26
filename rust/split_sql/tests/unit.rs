use split_sql::*;

#[test]
fn preserves_order_across_multiple_statements() {
    assert_eq!(
        split_sql("SELECT 1; SELECT 2; SELECT 3"),
        vec!["SELECT 1", "SELECT 2", "SELECT 3"]
    );
}

#[test]
fn empty_input_returns_no_statements() {
    assert!(split_sql("").is_empty());
}

#[test]
fn zero_statements_when_only_comments_and_semicolons() {
    assert!(split_sql("-- skip;\n/* block; */ ;;").is_empty());
}

#[test]
fn duplicate_semicolons_and_escaped_quotes_are_preserved() {
    assert_eq!(
        split_sql("SELECT 'it''s; ok';;;SELECT \"a\"\"b\";;"),
        vec!["SELECT 'it''s; ok'", "SELECT \"a\"\"b\""]
    );
}

#[test]
fn unicode_literals_and_identifiers_keep_exact_text() {
    assert_eq!(
        split_sql("SELECT 'café; 東京 🚀';\u{00a0}UPDATE \"Üb\" SET x = 'Ω';"),
        vec!["SELECT 'café; 東京 🚀'", "UPDATE \"Üb\" SET x = 'Ω'"]
    );
}

#[test]
fn limit_unterminated_block_comment_stops_at_comment_start() {
    assert_eq!(
        split_sql("SELECT 1; SELECT 2 /* unterminated;"),
        vec!["SELECT 1", "SELECT 2"]
    );
}

#[test]
fn line_comment_inserts_newline_and_preserves_trailing_statement() {
    assert_eq!(
        split_sql("SELECT/*c*/1 -- ignore;\n+ 2;"),
        vec!["SELECT1 \n+ 2"]
    );
}
