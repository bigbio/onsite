# Structure checks

`crates/onsite-cli/tests/structure.rs` turns the contributor rules into tests. Run them with:

```bash
cargo test -p onsite-cli --release --test structure
```

| Test | Rule |
|---|---|
| `agents_md_lists_every_docs_dev_page` | `AGENTS.md` mentions every page under `docs/dev/`. |
| `contributing_points_to_the_rules` | `CONTRIBUTING.md` links `docs/dev/`, `AGENTS.md`, and `ARCHITECTURE.md`. |
| `architecture_names_every_crate` | `ARCHITECTURE.md` names every directory under `crates/` as `` `crates/<name>` ``. |
| `no_mod_rs_files` | A module with children is `name.rs` + `name/`, never `name/mod.rs`. |
| `no_source_file_over_the_budget` | Every live file under `crates/*/src` has at most 1,500 lines. |
| `no_function_over_the_budget` | Every live function under `crates/*/src` has at most 250 lines (excluding `#[cfg(test)]`). |
| `no_unwrap_or_expect_in_live_code` | Zero `.unwrap()` or `.expect(` in live code under `crates/*/src`. |
| `no_print_macros_in_live_code` | Zero `println!`, `eprintln!`, `print!`, `eprint!`, or `dbg!` in live code under `crates/*/src`. |
| `every_module_has_a_doc` | Every source file under `crates/*/src` starts with a `//!` module doc. |
| `no_single_line_slash_comments_in_live_code` | No short single-line `//` comments in live code under `crates/*/src` (`///` and `//!` doc comments are allowed). |
| `no_env_var_reads_in_live_code` | Live code never reads environment variables (`std::env::var`, `var_os`, `vars`). |
| `every_cited_key_is_in_the_registry` | Every `[cite:key]` marker in `crates/`, `docs/`, and root markdown docs resolves to `docs/citations.yaml`. |
| `registry_entries_are_complete_and_unique` | Every entry in `docs/citations.yaml` has a unique key, authors, title, year in 1900..=2100, and a DOI or URL. |
| `no_site_identifiers_in_committed_text` | No local home-directory or shared-volume path prefixes (macOS, Linux, or lab data roots) in `crates/` Rust files, `docs/`, or root markdown docs (does not check arbitrary hostnames). |
