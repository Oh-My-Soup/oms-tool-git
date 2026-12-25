//! Secret scrubbing and `CS-37` byte capping for model-facing [`super::GitTool`] `details_json`
//! payloads (`CS-54`, `CS-55`, `CS-37`, `R19`).

mod plan;

use serde_json::Value;

pub(super) use self::plan::{
    sanitize_agent_plan, sanitize_commit_result, sanitize_lint_report,
    sanitize_multi_commit_result, sanitize_multi_commit_split, sanitize_stage_hunks_result,
};
use crate::{
    changelog::ChangelogApplyReport,
    diff::{DiffHunk, FileDiff, HunkLine, ParsedDiff},
    error::{scrub_secrets, truncate_utf8_bytes},
    safety::SafeRepoPath,
    vcs::{BranchInfo, BranchResult, DiffResult, LogEntry, StatusEntry, StatusReport},
};

const FILE_DIFF_JSON_OVERHEAD: usize = 168;
const DIFF_HUNK_JSON_OVERHEAD: usize = 148;
const HUNK_LINE_JSON_OVERHEAD: usize = 32;
const STATUS_ENTRY_JSON_OVERHEAD: usize = 72;
const LOG_ENTRY_JSON_OVERHEAD: usize = 112;
const BRANCH_INFO_JSON_OVERHEAD: usize = 64;
const PATH_LIST_ENTRY_OVERHEAD: usize = 6;

fn scrub_and_cap(text: &str, max_bytes: usize) -> (String, bool) {
    let scrubbed = scrub_secrets(text);
    if scrubbed.len() <= max_bytes {
        return (scrubbed, false);
    }
    let truncated = truncate_utf8_bytes(&scrubbed, max_bytes);
    (
        format!("{truncated}\n[output truncated at {max_bytes} bytes]"),
        true,
    )
}

fn take_budget(scrubbed: &str, budget: &mut usize, truncated: &mut bool, inline: bool) -> String {
    if scrubbed.is_empty() {
        return String::new();
    }
    if scrubbed.len() <= *budget {
        *budget = budget.saturating_sub(scrubbed.len());
        return scrubbed.to_owned();
    }
    *truncated = true;
    let kept = truncate_utf8_bytes(scrubbed, *budget);
    *budget = 0;
    if kept.is_empty() {
        "[truncated]".to_owned()
    } else if inline {
        format!("{kept}[truncated]")
    } else {
        format!("{kept}\n[truncated]")
    }
}

fn take_scrubbed_budget(text: &str, budget: &mut usize, truncated: &mut bool) -> String {
    if text.is_empty() {
        return String::new();
    }
    let scrubbed = scrub_secrets(text);
    take_budget(&scrubbed, budget, truncated, false)
}

fn cap_string_list(items: Vec<String>, budget: &mut usize, truncated: &mut bool) -> Vec<String> {
    let mut kept = Vec::new();
    for item in items {
        if *budget == 0 {
            *truncated = true;
            break;
        }
        let scrubbed = scrub_secrets(&item);
        let cost = scrubbed.len().saturating_add(PATH_LIST_ENTRY_OVERHEAD);
        if cost <= *budget {
            *budget = budget.saturating_sub(cost);
            kept.push(scrubbed);
        } else if kept.is_empty() {
            let allowance = budget.saturating_sub(PATH_LIST_ENTRY_OVERHEAD);
            let piece = truncate_utf8_bytes(&scrubbed, allowance);
            *budget = 0;
            *truncated = true;
            if !piece.is_empty() {
                kept.push(format!("{piece}[truncated]"));
            }
            break;
        } else {
            *budget = 0;
            *truncated = true;
            break;
        }
    }
    kept
}

fn cap_safe_path_list(
    items: Vec<SafeRepoPath>,
    budget: &mut usize,
    truncated: &mut bool,
) -> Vec<SafeRepoPath> {
    let mut kept = Vec::new();
    for item in items {
        if *budget == 0 {
            *truncated = true;
            break;
        }
        let cost = item.as_str().len().saturating_add(PATH_LIST_ENTRY_OVERHEAD);
        if cost <= *budget {
            *budget = budget.saturating_sub(cost);
            kept.push(item);
        } else {
            *budget = 0;
            *truncated = true;
            break;
        }
    }
    kept
}

/// Defense-in-depth recursive secret scrubbing for every string value inside a JSON payload.
pub(super) fn scrub_json_strings(value: &mut Value) {
    match value {
        Value::String(text) => {
            let scrubbed = scrub_secrets(text);
            if scrubbed != *text {
                *text = scrubbed;
            }
        }
        Value::Array(elements) => {
            for element in elements {
                scrub_json_strings(element);
            }
        }
        Value::Object(entries) => {
            for val in entries.values_mut() {
                scrub_json_strings(val);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

struct DiffSanitizeBudgets {
    file_meta_budget: usize,
    lines_json_budget: usize,
    body_budget: usize,
    raw_budget: usize,
    any_truncated: bool,
}

/// Scrub secrets and enforce `max_bytes` across both `raw_diff` and `parsed` fields of a
/// [`DiffResult`] before embedding it in `ToolOutput::details_json`.
///
/// Allocates independent budgets to file/hunk metadata, structured `hunks[*].lines`, `hunk.body`,
/// and `file.raw` so `file.raw` never starves structured hunk lines on diffs within `max_bytes`,
/// and stops emitting remaining `HunkLine` / `DiffHunk` / `FileDiff` entries (including
/// header-only binary, mode-only, rename, or empty-file diffs) once their applicable budgets are
/// exhausted so large diffs never bloat `details_json` beyond `O(max_bytes)`.
pub(super) fn sanitize_diff_result(diff: DiffResult, max_bytes: usize) -> DiffResult {
    let (raw_diff, raw_was_capped) = scrub_and_cap(&diff.raw_diff, max_bytes);
    let mut budgets = DiffSanitizeBudgets {
        file_meta_budget: if raw_was_capped {
            max_bytes
        } else {
            max_bytes.saturating_mul(4)
        },
        lines_json_budget: if raw_was_capped {
            max_bytes
        } else {
            max_bytes.saturating_mul(4)
        },
        body_budget: if raw_was_capped {
            (max_bytes / 2).max(128).min(max_bytes)
        } else {
            max_bytes
        },
        raw_budget: if raw_was_capped {
            (max_bytes / 2).max(128).min(max_bytes)
        } else {
            max_bytes.saturating_mul(2)
        },
        any_truncated: false,
    };

    let parsed = diff.parsed.map(|parsed_diff| {
        let mut sanitized_files = Vec::new();
        for file in parsed_diff.files {
            let content_exhausted = budgets.lines_json_budget == 0
                && budgets.body_budget == 0
                && budgets.raw_budget == 0;
            let header_only_exhausted = file.hunks.is_empty() && budgets.raw_budget == 0;
            if budgets.file_meta_budget == 0 || content_exhausted || header_only_exhausted {
                budgets.any_truncated = true;
                break;
            }
            let Some(sanitized) =
                sanitize_file_diff(file, &mut budgets, sanitized_files.is_empty())
            else {
                budgets.any_truncated = true;
                break;
            };
            sanitized_files.push(sanitized);
        }
        ParsedDiff {
            files: sanitized_files,
        }
    });

    DiffResult {
        raw_diff,
        truncated: diff.truncated || raw_was_capped || budgets.any_truncated,
        parsed,
    }
}

fn sanitize_file_diff(
    file: FileDiff,
    budgets: &mut DiffSanitizeBudgets,
    is_first_file: bool,
) -> Option<FileDiff> {
    let scrubbed_path = scrub_secrets(&file.path);
    let scrubbed_old = file.old_path.as_deref().map(scrub_secrets);
    let scrubbed_new = file.new_path.as_deref().map(scrub_secrets);
    let meta_cost = FILE_DIFF_JSON_OVERHEAD
        .saturating_add(scrubbed_path.len())
        .saturating_add(scrubbed_old.as_deref().map_or(0, str::len))
        .saturating_add(scrubbed_new.as_deref().map_or(0, str::len));

    let (old_path, new_path, path) = if meta_cost <= budgets.file_meta_budget {
        budgets.file_meta_budget = budgets.file_meta_budget.saturating_sub(meta_cost);
        (scrubbed_old, scrubbed_new, scrubbed_path)
    } else if is_first_file {
        let mut path_budget = budgets
            .file_meta_budget
            .saturating_sub(FILE_DIFF_JSON_OVERHEAD);
        budgets.file_meta_budget = 0;
        budgets.any_truncated = true;
        let capped_path = take_budget(
            &scrubbed_path,
            &mut path_budget,
            &mut budgets.any_truncated,
            true,
        );
        let capped_old = scrubbed_old
            .map(|val| take_budget(&val, &mut path_budget, &mut budgets.any_truncated, true));
        let capped_new = scrubbed_new
            .map(|val| take_budget(&val, &mut path_budget, &mut budgets.any_truncated, true));
        (capped_old, capped_new, capped_path)
    } else {
        budgets.file_meta_budget = 0;
        return None;
    };

    let mut hunks = Vec::new();
    for hunk in file.hunks {
        if budgets.file_meta_budget == 0
            || (budgets.lines_json_budget == 0 && budgets.body_budget == 0)
        {
            budgets.any_truncated = true;
            break;
        }
        let Some(sanitized_hunk) = sanitize_diff_hunk(hunk, budgets, hunks.is_empty()) else {
            budgets.any_truncated = true;
            break;
        };
        hunks.push(sanitized_hunk);
    }

    let header = take_scrubbed_budget(
        &file.header,
        &mut budgets.raw_budget,
        &mut budgets.any_truncated,
    );
    let raw = take_scrubbed_budget(
        &file.raw,
        &mut budgets.raw_budget,
        &mut budgets.any_truncated,
    );

    Some(FileDiff {
        old_path,
        new_path,
        path,
        is_new_file: file.is_new_file,
        is_deleted_file: file.is_deleted_file,
        is_binary: file.is_binary,
        header,
        hunks,
        additions: file.additions,
        deletions: file.deletions,
        raw,
    })
}

fn sanitize_diff_hunk(
    hunk: DiffHunk,
    budgets: &mut DiffSanitizeBudgets,
    is_first_hunk: bool,
) -> Option<DiffHunk> {
    let scrubbed_header = scrub_secrets(&hunk.header);
    let scrubbed_section = scrub_secrets(&hunk.section_heading);
    let hunk_meta_cost = DIFF_HUNK_JSON_OVERHEAD
        .saturating_add(scrubbed_header.len())
        .saturating_add(scrubbed_section.len());

    let (header, section_heading) = if hunk_meta_cost <= budgets.file_meta_budget {
        budgets.file_meta_budget = budgets.file_meta_budget.saturating_sub(hunk_meta_cost);
        (scrubbed_header, scrubbed_section)
    } else if is_first_hunk {
        let mut hunk_budget = budgets
            .file_meta_budget
            .saturating_sub(DIFF_HUNK_JSON_OVERHEAD);
        budgets.file_meta_budget = 0;
        budgets.any_truncated = true;
        let capped_header = take_budget(
            &scrubbed_header,
            &mut hunk_budget,
            &mut budgets.any_truncated,
            true,
        );
        let capped_section = take_budget(
            &scrubbed_section,
            &mut hunk_budget,
            &mut budgets.any_truncated,
            true,
        );
        (capped_header, capped_section)
    } else {
        budgets.file_meta_budget = 0;
        return None;
    };

    let mut lines = Vec::new();
    for line in hunk.lines {
        if budgets.lines_json_budget == 0 {
            budgets.any_truncated = true;
            break;
        }
        let scrubbed = scrub_secrets(&line.text);
        let cost = scrubbed.len().saturating_add(HUNK_LINE_JSON_OVERHEAD);
        if cost <= budgets.lines_json_budget {
            budgets.lines_json_budget = budgets.lines_json_budget.saturating_sub(cost);
            lines.push(HunkLine {
                kind: line.kind,
                text: scrubbed,
            });
        } else {
            let text_allowance = budgets
                .lines_json_budget
                .saturating_sub(HUNK_LINE_JSON_OVERHEAD);
            let kept = truncate_utf8_bytes(&scrubbed, text_allowance);
            let text = if kept.is_empty() {
                "[truncated]".to_owned()
            } else {
                format!("{kept}\n[truncated]")
            };
            lines.push(HunkLine {
                kind: line.kind,
                text,
            });
            budgets.lines_json_budget = 0;
            budgets.any_truncated = true;
            break;
        }
    }

    let body = take_scrubbed_budget(
        &hunk.body,
        &mut budgets.body_budget,
        &mut budgets.any_truncated,
    );

    Some(DiffHunk {
        index: hunk.index,
        header,
        section_heading,
        old_start: hunk.old_start,
        old_count: hunk.old_count,
        new_start: hunk.new_start,
        new_count: hunk.new_count,
        lines,
        additions: hunk.additions,
        deletions: hunk.deletions,
        body,
    })
}

/// Scrub secrets and enforce `max_bytes` across [`StatusReport`] (`branch`, `upstream`, `entries`).
pub(super) fn sanitize_status_report(report: StatusReport, max_bytes: usize) -> StatusReport {
    let mut meta_budget = max_bytes;
    let mut meta_truncated = false;
    let branch = report
        .branch
        .map(|name| take_scrubbed_budget(&name, &mut meta_budget, &mut meta_truncated));
    let upstream = report
        .upstream
        .map(|name| take_scrubbed_budget(&name, &mut meta_budget, &mut meta_truncated));
    let _ = meta_truncated;

    let mut entries_budget = max_bytes;
    let mut entries = Vec::new();
    for entry in report.entries {
        if entries_budget == 0 {
            break;
        }
        let path = scrub_secrets(&entry.path);
        let original_path = entry.original_path.map(|orig| scrub_secrets(&orig));
        let cost = path
            .len()
            .saturating_add(original_path.as_deref().map_or(0, str::len))
            .saturating_add(STATUS_ENTRY_JSON_OVERHEAD);
        if cost <= entries_budget {
            entries_budget = entries_budget.saturating_sub(cost);
            entries.push(StatusEntry {
                path,
                original_path,
                index_status: entry.index_status,
                worktree_status: entry.worktree_status,
                conflicted: entry.conflicted,
            });
        } else if entries.is_empty() {
            let allowance = entries_budget.saturating_sub(STATUS_ENTRY_JSON_OVERHEAD);
            let kept = truncate_utf8_bytes(&path, allowance);
            let capped_path = if kept.is_empty() {
                "[truncated]".to_owned()
            } else {
                format!("{kept}[truncated]")
            };
            entries.push(StatusEntry {
                path: capped_path,
                original_path: None,
                index_status: entry.index_status,
                worktree_status: entry.worktree_status,
                conflicted: entry.conflicted,
            });
            break;
        } else {
            break;
        }
    }

    StatusReport {
        backend: report.backend,
        colocated: report.colocated,
        branch,
        head_oid: report.head_oid,
        upstream,
        summary: report.summary,
        entries,
    }
}

/// Scrub secrets and cap [`LogEntry`] rows for `ToolOutput::details_json`.
pub(super) fn sanitize_log_entries(entries: Vec<LogEntry>, max_bytes: usize) -> Vec<LogEntry> {
    let mut budget = max_bytes;
    let mut kept = Vec::new();
    for entry in entries {
        if budget == 0 {
            break;
        }
        let author_name = scrub_secrets(&entry.author_name);
        let subject = scrub_secrets(&entry.subject);
        let cost = author_name
            .len()
            .saturating_add(subject.len())
            .saturating_add(entry.oid.as_str().len())
            .saturating_add(LOG_ENTRY_JSON_OVERHEAD);
        if cost <= budget {
            budget = budget.saturating_sub(cost);
            kept.push(LogEntry {
                oid: entry.oid,
                short_oid: entry.short_oid,
                author_name,
                date: entry.date,
                subject,
            });
        } else if kept.is_empty() {
            let allowance = budget.saturating_sub(LOG_ENTRY_JSON_OVERHEAD);
            let capped_subject = truncate_utf8_bytes(&subject, allowance);
            kept.push(LogEntry {
                oid: entry.oid,
                short_oid: entry.short_oid,
                author_name: truncate_utf8_bytes(&author_name, allowance),
                date: entry.date,
                subject: capped_subject,
            });
            break;
        } else {
            break;
        }
    }
    kept
}

/// Scrub secrets and cap [`BranchResult`] for `ToolOutput::details_json`.
pub(super) fn sanitize_branch_result(result: BranchResult, max_bytes: usize) -> BranchResult {
    let branch = result.branch.map(|name| scrub_and_cap(&name, max_bytes).0);
    let mut budget = max_bytes;
    let mut branches = Vec::new();
    for info in result.branches {
        if budget == 0 {
            break;
        }
        let name = scrub_secrets(&info.name);
        let upstream = info.upstream.map(|val| scrub_secrets(&val));
        let cost = name
            .len()
            .saturating_add(upstream.as_deref().map_or(0, str::len))
            .saturating_add(BRANCH_INFO_JSON_OVERHEAD);
        if cost <= budget {
            budget = budget.saturating_sub(cost);
            branches.push(BranchInfo {
                name,
                current: info.current,
                target_oid: info.target_oid,
                upstream,
            });
        } else {
            break;
        }
    }
    BranchResult {
        backend: result.backend,
        action: result.action,
        branches,
        branch,
    }
}

/// Scrub secrets and cap `rendered` in [`ChangelogApplyReport`] for `ToolOutput::details_json`.
pub(super) fn sanitize_changelog_report(
    mut report: ChangelogApplyReport,
    max_bytes: usize,
) -> ChangelogApplyReport {
    let (capped_rendered, _) = scrub_and_cap(&report.rendered, max_bytes);
    report.rendered = capped_rendered;
    report
}
