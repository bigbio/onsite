//! Workspace structure checks enforcing contributor conventions from `AGENTS.md` and `docs/dev/`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_FILE_LINES: usize = 1500;
const MAX_FN_LINES: usize = 250;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn collect_files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, "target" | ".git" | "__pycache__" | ".pytest_cache") {
                continue;
            }
            collect_files(&path, ext, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

fn live_src_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let crates_dir = root.join("crates");
    let Ok(entries) = fs::read_dir(&crates_dir) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for crate_dir in dirs {
        let src = crate_dir.join("src");
        if src.is_dir() {
            collect_files(&src, "rs", &mut out);
        }
    }
    out
}

fn all_crates_rs_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_files(&root.join("crates"), "rs", &mut out);
    out
}

fn root_markdown_files(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("md"))
        .collect();
    out.sort();
    out
}

fn all_text_scan_files(root: &Path) -> Vec<PathBuf> {
    let mut files = all_crates_rs_files(root);
    collect_files(&root.join("docs"), "md", &mut files);
    files.extend(root_markdown_files(root));
    files
}

fn scan_code_braces(line: &str) -> (isize, bool, bool) {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut delta = 0isize;
    let mut saw_open = false;
    let mut saw_semi_at_zero = false;
    let mut in_str = false;
    let mut in_char = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            break;
        }
        if b == b'"' {
            in_str = true;
            i += 1;
            continue;
        }
        if b == b'\'' && i + 2 < bytes.len() {
            let next_is_char_end = (bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'')
                || (bytes[i + 1] == b'\\' && i + 3 < bytes.len() && bytes[i + 3] == b'\'');
            if next_is_char_end {
                in_char = true;
                i += 1;
                continue;
            }
        }
        match b {
            b'{' => {
                delta += 1;
                saw_open = true;
            }
            b'}' => delta -= 1,
            b';' if delta == 0 && !saw_open => saw_semi_at_zero = true,
            _ => {}
        }
        i += 1;
    }
    (delta, saw_open, saw_semi_at_zero)
}

fn live_lines_excluding_cfg_tests(content: &str) -> Vec<(usize, &str)> {
    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if trimmed.starts_with("#[cfg(test)]") {
            i += 1;
            while i < lines.len() {
                let t = lines[i].trim_start();
                if t.is_empty() || t.starts_with("#[") || t.starts_with("//") {
                    i += 1;
                } else {
                    break;
                }
            }
            let mut depth = 0isize;
            let mut opened = false;
            while i < lines.len() {
                let (delta, saw_open, saw_semi) = scan_code_braces(lines[i]);
                if saw_open {
                    opened = true;
                }
                depth += delta;
                i += 1;
                if (opened && depth <= 0) || (!opened && saw_semi) {
                    break;
                }
            }
            continue;
        }
        out.push((i + 1, lines[i]));
        i += 1;
    }
    out
}

fn extract_fn_name(trimmed: &str) -> Option<&str> {
    let mut s = trimmed;
    if let Some(rest) = s.strip_prefix("pub") {
        if let Some(after_paren) = rest.strip_prefix('(') {
            let close = after_paren.find(')')?;
            s = after_paren[close + 1..].trim_start();
        } else if rest.starts_with(char::is_whitespace) {
            s = rest.trim_start();
        }
    }
    loop {
        if let Some(rest) = s
            .strip_prefix("default ")
            .or_else(|| s.strip_prefix("const "))
            .or_else(|| s.strip_prefix("async "))
            .or_else(|| s.strip_prefix("unsafe "))
        {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("extern") {
            if rest.starts_with(char::is_whitespace) || rest.starts_with('"') {
                let r = rest.trim_start();
                if let Some(quoted) = r.strip_prefix('"') {
                    let end_q = quoted.find('"')?;
                    s = quoted[end_q + 1..].trim_start();
                } else {
                    s = r;
                }
            } else {
                break;
            }
        } else {
            break;
        }
    }
    let rest = s.strip_prefix("fn ")?;
    let name = rest.split(['(', '<', ' ']).next().unwrap_or("unknown");
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

fn rel(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn agents_md_lists_every_docs_dev_page() {
    let root = repo_root();
    let agents = fs::read_to_string(root.join("AGENTS.md")).expect("read AGENTS.md");
    let mut pages = Vec::new();
    collect_files(&root.join("docs/dev"), "md", &mut pages);
    assert!(!pages.is_empty(), "docs/dev must contain rule pages");
    for page in pages {
        let r = rel(&root, &page);
        assert!(
            agents.contains(&r),
            "AGENTS.md does not list docs/dev page `{r}`"
        );
    }
}

#[test]
fn contributing_points_to_the_rules() {
    let root = repo_root();
    let text = fs::read_to_string(root.join("CONTRIBUTING.md")).expect("read CONTRIBUTING.md");
    assert!(
        text.contains("AGENTS.md"),
        "CONTRIBUTING.md must link AGENTS.md"
    );
    assert!(
        text.contains("docs/dev/"),
        "CONTRIBUTING.md must link docs/dev/"
    );
    assert!(
        text.contains("ARCHITECTURE.md"),
        "CONTRIBUTING.md must link ARCHITECTURE.md"
    );
}

#[test]
fn architecture_names_every_crate() {
    let root = repo_root();
    let arch = fs::read_to_string(root.join("ARCHITECTURE.md")).expect("read ARCHITECTURE.md");
    for entry in fs::read_dir(root.join("crates")).expect("read crates/") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            let name = path.file_name().expect("dir name").to_string_lossy();
            let marker = format!("`crates/{name}`");
            assert!(
                arch.contains(&marker),
                "ARCHITECTURE.md must mention {marker}"
            );
        }
    }
}

#[test]
fn no_mod_rs_files() {
    let root = repo_root();
    let bad: Vec<String> = live_src_files(&root)
        .into_iter()
        .filter(|p| p.file_name().and_then(|s| s.to_str()) == Some("mod.rs"))
        .map(|p| rel(&root, &p))
        .collect();
    assert!(bad.is_empty(), "mod.rs files are forbidden: {bad:?}");
}

#[test]
fn no_source_file_over_the_budget() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        let n_lines = text.lines().count();
        if n_lines > MAX_FILE_LINES {
            violations.push(format!(
                "{}: {n_lines} lines (> {MAX_FILE_LINES})",
                rel(&root, &path)
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "source files over {MAX_FILE_LINES}-line budget:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_function_over_the_budget() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        let lines = live_lines_excluding_cfg_tests(&text);
        let mut i = 0;
        while i < lines.len() {
            let trimmed = lines[i].1.trim_start();
            if let Some(name) = extract_fn_name(trimmed) {
                let start_idx = i;
                let start_line = lines[i].0;
                let mut depth = 0isize;
                let mut opened = false;
                let mut j = i;
                while j < lines.len() {
                    let (delta, saw_open, saw_semi) = scan_code_braces(lines[j].1);
                    if saw_open {
                        opened = true;
                    }
                    depth += delta;
                    if !opened && saw_semi {
                        i = j;
                        break;
                    }
                    if opened && depth == 0 {
                        let len = j - start_idx + 1;
                        if len > MAX_FN_LINES {
                            violations.push(format!(
                                "{}::{name} (L{start_line}-L{}): {len} lines (> {MAX_FN_LINES})",
                                rel(&root, &path),
                                lines[j].0
                            ));
                        }
                        i = j;
                        break;
                    }
                    j += 1;
                }
            }
            i += 1;
        }
    }
    assert!(
        violations.is_empty(),
        "functions over {MAX_FN_LINES}-line budget:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_unwrap_or_expect_in_live_code() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        for (line_no, line) in live_lines_excluding_cfg_tests(&text) {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if line.contains(".unwrap()") || line.contains(".expect(") {
                violations.push(format!("{}:{line_no}: {trimmed}", rel(&root, &path)));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "unwrap()/expect() found in live code:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_print_macros_in_live_code() {
    let root = repo_root();
    let mut violations = Vec::new();
    let forbidden = ["println!(", "eprintln!(", "print!(", "eprint!(", "dbg!("];
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        for (line_no, line) in live_lines_excluding_cfg_tests(&text) {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if forbidden.iter().any(|tok| line.contains(tok)) {
                violations.push(format!("{}:{line_no}: {trimmed}", rel(&root, &path)));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "print macros found in live code:\n{}",
        violations.join("\n")
    );
}

#[test]
fn every_module_has_a_doc() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        let first_doc = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .find(|l| !l.starts_with("#!["));
        if !first_doc.is_some_and(|l| l.starts_with("//!")) {
            violations.push(rel(&root, &path));
        }
    }
    assert!(
        violations.is_empty(),
        "source files missing leading `//!` module doc:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_single_line_slash_comments_in_live_code() {
    let root = repo_root();
    let mut violations = Vec::new();
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        for (line_no, line) in live_lines_excluding_cfg_tests(&text) {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("//") {
                if !rest.starts_with('/') && !rest.starts_with('!') {
                    violations.push(format!("{}:{line_no}: {trimmed}", rel(&root, &path)));
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "single-line `//` comments found in live code:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_env_var_reads_in_live_code() {
    let root = repo_root();
    let mut violations = Vec::new();
    let forbidden = ["env::var(", "env::var_os(", "env::vars(", "env::vars_os("];
    for path in live_src_files(&root) {
        let text = fs::read_to_string(&path).expect("read source file");
        for (line_no, line) in live_lines_excluding_cfg_tests(&text) {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if forbidden.iter().any(|tok| line.contains(tok)) {
                violations.push(format!("{}:{line_no}: {trimmed}", rel(&root, &path)));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "environment variable reads found in live code:\n{}",
        violations.join("\n")
    );
}

struct CitationEntry {
    key: String,
    authors: String,
    title: String,
    year: Option<u32>,
    doi_or_url: String,
}

fn apply_yaml_field(entry: &mut CitationEntry, kv: &str) {
    let kv = kv.trim();
    if let Some(v) = kv.strip_prefix("key:") {
        entry.key = v.trim().trim_matches(['\'', '"']).to_string();
    } else if let Some(v) = kv.strip_prefix("authors:") {
        entry.authors = v.trim().trim_matches(['\'', '"']).to_string();
    } else if let Some(v) = kv.strip_prefix("title:") {
        entry.title = v.trim().trim_matches(['\'', '"']).to_string();
    } else if let Some(v) = kv.strip_prefix("year:") {
        entry.year = v.trim().parse::<u32>().ok();
    } else if let Some(v) = kv.strip_prefix("doi:").or_else(|| kv.strip_prefix("url:")) {
        entry.doi_or_url = v.trim().trim_matches(['\'', '"']).to_string();
    }
}

fn parse_citations_yaml(path: &Path) -> Vec<CitationEntry> {
    let text = fs::read_to_string(path).expect("read docs/citations.yaml");
    let mut entries = Vec::new();
    let mut cur: Option<CitationEntry> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !raw.starts_with(' ') && !raw.starts_with('\t') {
            if let Some(rest) = line
                .strip_prefix("- ")
                .or_else(|| (line == "-").then_some(""))
            {
                if let Some(prev) = cur.take() {
                    entries.push(prev);
                }
                let mut entry = CitationEntry {
                    key: String::new(),
                    authors: String::new(),
                    title: String::new(),
                    year: None,
                    doi_or_url: String::new(),
                };
                if !rest.is_empty() {
                    apply_yaml_field(&mut entry, rest);
                }
                cur = Some(entry);
                continue;
            }
        }
        if let Some(entry) = cur.as_mut() {
            apply_yaml_field(entry, line);
        }
    }
    if let Some(prev) = cur {
        entries.push(prev);
    }
    entries
}

#[test]
fn registry_entries_are_complete_and_unique() {
    let root = repo_root();
    let entries = parse_citations_yaml(&root.join("docs/citations.yaml"));
    assert!(!entries.is_empty(), "docs/citations.yaml must not be empty");
    let mut seen = HashSet::new();
    for e in &entries {
        assert!(
            !e.key.is_empty()
                && e.key
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "invalid citation key: {:?}",
            e.key
        );
        assert!(
            seen.insert(e.key.clone()),
            "duplicate citation key: {}",
            e.key
        );
        assert!(!e.authors.is_empty(), "missing authors for {}", e.key);
        assert!(!e.title.is_empty(), "missing title for {}", e.key);
        assert!(
            e.year.is_some_and(|y| (1900..=2100).contains(&y)),
            "invalid year for {}",
            e.key
        );
        assert!(!e.doi_or_url.is_empty(), "missing doi or url for {}", e.key);
    }
}

#[test]
fn every_cited_key_is_in_the_registry() {
    let root = repo_root();
    let keys: HashSet<String> = parse_citations_yaml(&root.join("docs/citations.yaml"))
        .into_iter()
        .map(|e| e.key)
        .collect();

    let files = all_text_scan_files(&root);
    let cite_prefix = concat!("[ci", "te:");

    let mut violations = Vec::new();
    for path in files {
        let text = fs::read_to_string(&path).expect("read file");
        let mut rest = text.as_str();
        while let Some(pos) = rest.find(cite_prefix) {
            let after = &rest[pos + cite_prefix.len()..];
            if after.starts_with(char::is_whitespace) || after.starts_with("key]") {
                rest = after;
                continue;
            }
            match after.find(']') {
                Some(end) if end > 0 && end <= 64 => {
                    let key = &after[..end];
                    if !keys.contains(key) {
                        violations.push(format!(
                            "{}: unknown citation key `{key}`",
                            rel(&root, &path)
                        ));
                    }
                    rest = &after[end + 1..];
                }
                _ => {
                    violations.push(format!("{}: malformed citation marker", rel(&root, &path)));
                    rest = after;
                }
            }
        }
    }
    assert!(
        violations.is_empty(),
        "invalid citation markers:\n{}",
        violations.join("\n")
    );
}

#[test]
fn no_site_identifiers_in_committed_text() {
    let root = repo_root();
    let files = all_text_scan_files(&root);
    let bad_prefixes = [
        concat!("/User", "s/"),
        concat!("/hom", "e/"),
        concat!("/Dat", "a/"),
    ];
    let mut violations = Vec::new();
    for path in files {
        let text = fs::read_to_string(&path).expect("read file");
        for (idx, line) in text.lines().enumerate() {
            if bad_prefixes.iter().any(|p| line.contains(p)) {
                violations.push(format!(
                    "{}:{}: {}",
                    rel(&root, &path),
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "site identifiers found in committed files:\n{}",
        violations.join("\n")
    );
}
