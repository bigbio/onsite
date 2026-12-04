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

fn live_code_before_tests(content: &str) -> &str {
    content.split("#[cfg(test)]").next().unwrap_or(content)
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
        let lines: Vec<&str> = live_code_before_tests(&text).lines().collect();
        let mut i = 0;
        while i < lines.len() {
            let trimmed = lines[i].trim_start();
            let is_fn = trimmed.starts_with("fn ")
                || trimmed.starts_with("pub fn ")
                || trimmed.starts_with("pub(crate) fn ")
                || trimmed.starts_with("pub(super) fn ")
                || trimmed.starts_with("async fn ")
                || trimmed.starts_with("pub async fn ");
            if is_fn {
                let name = trimmed
                    .split("fn ")
                    .nth(1)
                    .and_then(|s| s.split(['(', '<']).next())
                    .unwrap_or("unknown");
                let start = i;
                let mut depth = 0isize;
                let mut opened = false;
                let mut j = i;
                while j < lines.len() {
                    let line = lines[j];
                    let code = line.split("//").next().unwrap_or(line);
                    for ch in code.chars() {
                        if ch == '{' {
                            depth += 1;
                            opened = true;
                        } else if ch == '}' {
                            depth -= 1;
                        }
                    }
                    if opened && depth == 0 {
                        let len = j - start + 1;
                        if len > MAX_FN_LINES {
                            violations.push(format!(
                                "{}::{name} (L{}-L{}): {len} lines (> {MAX_FN_LINES})",
                                rel(&root, &path),
                                start + 1,
                                j + 1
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
        for (idx, line) in live_code_before_tests(&text).lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if line.contains(".unwrap()") || line.contains(".expect(") {
                violations.push(format!("{}:{}: {}", rel(&root, &path), idx + 1, trimmed));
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
        for (idx, line) in live_code_before_tests(&text).lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if forbidden.iter().any(|tok| line.contains(tok)) {
                violations.push(format!("{}:{}: {}", rel(&root, &path), idx + 1, trimmed));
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
        for (idx, line) in live_code_before_tests(&text).lines().enumerate() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("//") {
                if !rest.starts_with('/') && !rest.starts_with('!') {
                    violations.push(format!("{}:{}: {}", rel(&root, &path), idx + 1, trimmed));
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
        for (idx, line) in live_code_before_tests(&text).lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if forbidden.iter().any(|tok| line.contains(tok)) {
                violations.push(format!("{}:{}: {}", rel(&root, &path), idx + 1, trimmed));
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

fn parse_citations_yaml(path: &Path) -> Vec<CitationEntry> {
    let text = fs::read_to_string(path).expect("read docs/citations.yaml");
    let mut entries = Vec::new();
    let mut cur: Option<CitationEntry> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("- key:") {
            if let Some(prev) = cur.take() {
                entries.push(prev);
            }
            cur = Some(CitationEntry {
                key: rest.trim().trim_matches(['\'', '"']).to_string(),
                authors: String::new(),
                title: String::new(),
                year: None,
                doi_or_url: String::new(),
            });
        } else if let Some(entry) = cur.as_mut() {
            if let Some(v) = line.strip_prefix("authors:") {
                entry.authors = v.trim().trim_matches(['\'', '"']).to_string();
            } else if let Some(v) = line.strip_prefix("title:") {
                entry.title = v.trim().trim_matches(['\'', '"']).to_string();
            } else if let Some(v) = line.strip_prefix("year:") {
                entry.year = v.trim().parse::<u32>().ok();
            } else if let Some(v) = line
                .strip_prefix("doi:")
                .or_else(|| line.strip_prefix("url:"))
            {
                entry.doi_or_url = v.trim().trim_matches(['\'', '"']).to_string();
            }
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

    let mut files = live_src_files(&root);
    collect_files(&root.join("docs/dev"), "md", &mut files);
    for doc in ["AGENTS.md", "ARCHITECTURE.md", "CONTRIBUTING.md"] {
        let p = root.join(doc);
        if p.exists() {
            files.push(p);
        }
    }

    let mut violations = Vec::new();
    for path in files {
        let text = fs::read_to_string(&path).expect("read file");
        let mut rest = text.as_str();
        while let Some(pos) = rest.find("[cite:") {
            let after = &rest[pos + 6..];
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
                    violations.push(format!("{}: malformed `[cite:` marker", rel(&root, &path)));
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
    let mut files = live_src_files(&root);
    collect_files(&root.join("docs/dev"), "md", &mut files);
    for name in ["AGENTS.md", "ARCHITECTURE.md", "CONTRIBUTING.md"] {
        let p = root.join(name);
        if p.exists() {
            files.push(p);
        }
    }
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
