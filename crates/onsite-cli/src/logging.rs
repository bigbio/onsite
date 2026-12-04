//! The single stderr log format of onsite.
//!
//! Every line is `[   12.3s] LEVEL stage: message`: the elapsed seconds since the run
//! started, the log level (`ERROR`, `WARN`, `INFO`, `DEBUG`), the stage target, and the
//! message. Library crates log through the `log` facade and never write to stderr directly.
//! Each record is formatted once and written in a single `write_all` on locked stderr so
//! lines from parallel rayon workers never interleave.

use std::fmt::Write as _;
use std::io::Write as _;
use std::sync::OnceLock;
use std::time::Instant;

use log::{Level, LevelFilter, Log, Metadata, Record};

/// Workspace crates by module-path prefix; external crates only surface warnings and errors.
const OWN_CRATES: &[&str] = &["onsite", "onsite_cli", "onsite_core", "onsite_io"];

static START: OnceLock<Instant> = OnceLock::new();
static LOGGER: StderrLogger = StderrLogger;

struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata())
            || (record.level() > Level::Warn && !from_own_crate(record.module_path()))
        {
            return;
        }
        let secs = START.get().map_or(0.0, |t| t.elapsed().as_secs_f64());
        let text = render(
            secs,
            record.level(),
            stage_of(record.target()),
            record.args(),
        );
        let _ = std::io::stderr().lock().write_all(text.as_bytes());
    }

    fn flush(&self) {}
}

/// Return true if the record originates from a crate in this workspace.
fn from_own_crate(module_path: Option<&str>) -> bool {
    module_path.is_none_or(|m| OWN_CRATES.contains(&m.split("::").next().unwrap_or(m)))
}

/// Extract the stage label from a log target (`onsite_core::lucxor` -> `lucxor`).
fn stage_of(target: &str) -> &str {
    target.rsplit("::").next().unwrap_or(target)
}

fn level_word(level: Level) -> &'static str {
    match level {
        Level::Error => "ERROR",
        Level::Warn => "WARN",
        Level::Info => "INFO",
        Level::Debug => "DEBUG",
        Level::Trace => "TRACE",
    }
}

/// Format a log record with the standard prefix repeated on each line of multi-line messages.
fn render(secs: f64, level: Level, stage: &str, args: &std::fmt::Arguments) -> String {
    let message = match args.as_str() {
        Some(s) => std::borrow::Cow::Borrowed(s),
        None => std::borrow::Cow::Owned(args.to_string()),
    };
    let message = message.trim_end_matches('\n');
    let mut out = String::with_capacity(message.len() + 32);
    for line in message.split('\n') {
        let _ = writeln!(
            out,
            "[{secs:>7.1}s] {:<5} {stage}: {line}",
            level_word(level)
        );
    }
    out
}

/// Map `--quiet` and `--verbose` CLI flags to a log level (`--quiet` wins when both are set).
pub(crate) fn level_from_flags(quiet: bool, verbose: bool) -> LevelFilter {
    if quiet {
        LevelFilter::Warn
    } else if verbose {
        LevelFilter::Debug
    } else {
        LevelFilter::Info
    }
}

/// Install the stderr logger and start the run clock.
pub(crate) fn init(level: LevelFilter) {
    START.get_or_init(Instant::now);
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(level);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_carries_time_level_and_stage() {
        let text = render(12.34, Level::Warn, "model", &format_args!("too few PSMs"));
        assert_eq!(text, "[   12.3s] WARN  model: too few PSMs\n");
    }

    #[test]
    fn every_line_of_a_multi_line_message_gets_the_prefix() {
        let text = render(0.0, Level::Info, "summary", &format_args!("a\nb\n"));
        assert_eq!(
            text,
            "[    0.0s] INFO  summary: a\n[    0.0s] INFO  summary: b\n"
        );
    }

    #[test]
    fn a_module_path_target_is_named_by_its_last_segment() {
        assert_eq!(stage_of("onsite_core::lucxor"), "lucxor");
        assert_eq!(stage_of("input"), "input");
    }

    #[test]
    fn only_warnings_and_errors_of_other_crates_are_logged() {
        assert!(from_own_crate(Some("onsite_core::ascore")));
        assert!(from_own_crate(Some("onsite")));
        assert!(from_own_crate(None));
        assert!(!from_own_crate(Some("parquet::arrow::reader")));
    }

    #[test]
    fn quiet_wins_over_verbose() {
        assert_eq!(level_from_flags(true, true), LevelFilter::Warn);
        assert_eq!(level_from_flags(false, true), LevelFilter::Debug);
        assert_eq!(level_from_flags(false, false), LevelFilter::Info);
    }
}
