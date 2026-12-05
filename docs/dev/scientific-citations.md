# Citing papers and ideas, not datasets

Credit the **paper** that introduced a method and summarize the **idea** in plain words. Do not
cite a dataset accession as the source of an algorithm or design choice.

## Registry and markers

`docs/citations.yaml` lists every primary work the codebase rests on as a YAML sequence of
`{key, authors, title, year, journal, doi | url}` entries. Keys are lowercase ASCII letters,
digits, and underscores (for example `beausoleil2006_ascore`). Verify every reference against
PubMed or the publisher before adding it.

Doc comments (`///` or `//!`) and pages under `docs/` credit an entry using `[cite:key]`.
`crates/onsite-cli/tests/structure.rs` fails the build if a marker names an unregistered key,
or if any registry entry is incomplete or duplicated.
