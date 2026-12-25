//! Secret scrubbing and `CS-37` byte capping for model-facing [`super::GitTool`] `details_json`
//! payloads (`CS-54`, `CS-55`, `CS-37`, `R19`).

use serde_json::Value;

use crate::{
    changelog::ChangelogApplyReport,
    conventional::{CommitLintIssue, CommitLintReport, ConventionalMessage, MultiCommitResult},
    diff::{DiffHunk, FileDiff, HunkLine, ParsedDiff},
    error::{scrub_secrets, truncate_utf8_bytes},
    journal::{AgentSelectivePlan, AttributedHunk, AttributedOp, FileAttribution},
    vcs::{
        BranchInfo, BranchResult, CommitResult, DiffResult, LogEntry, StageHunksResult,
        StatusEntry, StatusReport,
    },
};

const HUNK_LINE_JSON_OVERHEAD: usize = 32;
const ATTRIBUTED_OP_JSON_OVERHEAD: usize = 72;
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

fn take_scrubbed_budget(text: &str, budget: &mut usize, truncated: &mut bool) -> String {
    let scrubbed = scrub_secrets(text);
    if scrubbed.len() <= *budget {
        *budget = budget.saturating_sub(scrubbed.len());
        return scrubbed;
    }
    *truncated = true;
    let kept = truncate_utf8_bytes(&scrubbed, *budget);
    *budget = 0;
    if kept.is_empty() {
        "[truncated]".to_owned()
    } else {
        format!("{kept}\n[truncated]")
    }
}

fn cap_string_list(items: Vec<String>, budget: &mut usize) -> Vec<String> {
    let mut kept = Vec::new();
    for item in items {
        if *budget == 0 {
            break;
        }
        let scrubbed = scrub_secrets(&item);
        let cost = scrubbed.len().saturating_add(PATH_LIST_ENTRY_OVERHEAD);
        if cost <= *budget {
            *budget = budget.saturating_sub(cost);
            kept.push(scrubbed);
        } else if kept.is_empty() {
            let allowance = budget.saturating_sub(PATH_LIST_ENTRY_OVERHEAD);
            let truncated = truncate_utf8_bytes(&scrubbed, allowance);
            *budget = 0;
            if !truncated.is_empty() {
                kept.push(format!("{truncated}[truncated]"));
            }
            break;
        } else {
            *budget = 0;
            break;
        }
    }
    kept
}

fn cap_safe_path_list(
    items: Vec<crate::safety::SafeRepoPath>,
    budget: &mut usize,
) -> Vec<crate::safety::SafeRepoPath> {
    let mut kept = Vec::new();
    for item in items {
        if *budget == 0 {
            break;
        }
        let cost = item.as_str().len().saturating_add(PATH_LIST_ENTRY_OVERHEAD);
        if cost <= *budget {
            *budget = budget.saturating_sub(cost);
            kept.push(item);
        } else {
            *budget = 0;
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
    lines_json_budget: usize,
    body_budget: usize,
    raw_budget: usize,
    any_truncated: bool,
}

/// Scrub secrets and enforce `max_bytes` across both `raw_diff` and `parsed` fields of a
/// [`DiffResult`] before embedding it in `ToolOutput::details_json`.
///
/// Allocates independent budgets to structured `hunks[*].lines`, `hunk.body`, and `file.raw` so
/// `file.raw` never starves structured hunk lines on diffs within `max_bytes`, and stops emitting
/// remaining `HunkLine` / `DiffHunk` / `FileDiff` entries once budgets are exhausted so large
/// diffs never bloat `details_json` beyond `O(max_bytes)`.
pub(super) fn sanitize_diff_result(diff: DiffResult, max_bytes: usize) -> DiffResult {
    let (raw_diff, raw_was_capped) = scrub_and_cap(&diff.raw_diff, max_bytes);
    let mut budgets = DiffSanitizeBudgets {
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
            max_bytes
        },
        any_truncated: false,
    };

    let parsed = diff.parsed.map(|parsed_diff| {
        let mut sanitized_files = Vec::new();
        for file in parsed_diff.files {
            if budgets.lines_json_budget == 0 && budgets.body_budget == 0 && budgets.raw_budget == 0
            {
                budgets.any_truncated = true;
                break;
            }
            sanitized_files.push(sanitize_file_diff(file, &mut budgets));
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

fn sanitize_file_diff(file: FileDiff, budgets: &mut DiffSanitizeBudgets) -> FileDiff {
    let old_path = file.old_path.map(|path| scrub_secrets(&path));
    let new_path = file.new_path.map(|path| scrub_secrets(&path));
    let path = scrub_secrets(&file.path);

    let mut hunks = Vec::new();
    for hunk in file.hunks {
        if budgets.lines_json_budget == 0 && budgets.body_budget == 0 {
            budgets.any_truncated = true;
            break;
        }
        hunks.push(sanitize_diff_hunk(hunk, budgets));
    }

    let header = if budgets.raw_budget == 0 {
        budgets.any_truncated = true;
        "[truncated]".to_owned()
    } else {
        take_scrubbed_budget(
            &file.header,
            &mut budgets.raw_budget,
            &mut budgets.any_truncated,
        )
    };
    let raw = if budgets.raw_budget == 0 {
        budgets.any_truncated = true;
        "[truncated]".to_owned()
    } else {
        take_scrubbed_budget(
            &file.raw,
            &mut budgets.raw_budget,
            &mut budgets.any_truncated,
        )
    };

    FileDiff {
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
    }
}

fn sanitize_diff_hunk(hunk: DiffHunk, budgets: &mut DiffSanitizeBudgets) -> DiffHunk {
    let header = scrub_secrets(&hunk.header);
    let section_heading = scrub_secrets(&hunk.section_heading);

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

    let body = if budgets.body_budget == 0 {
        budgets.any_truncated = true;
        "[truncated]".to_owned()
    } else {
        take_scrubbed_budget(
            &hunk.body,
            &mut budgets.body_budget,
            &mut budgets.any_truncated,
        )
    };

    DiffHunk {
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
    }
}

/// Scrub secrets and cap patch/op/path fields of [`AgentSelectivePlan`] before returning it in
/// `ToolOutput::details_json` (`CS-55`, `CS-37`).
pub(super) fn sanitize_agent_plan(
    plan: AgentSelectivePlan,
    max_bytes: usize,
) -> AgentSelectivePlan {
    let (combined_patch, combined_capped) = scrub_and_cap(&plan.combined_patch, max_bytes);
    let mut ops_budget = if combined_capped {
        max_bytes
    } else {
        max_bytes.saturating_mul(2)
    };
    let mut patch_budget = if combined_capped {
        (max_bytes / 2).max(128).min(max_bytes)
    } else {
        max_bytes
    };
    let mut any_truncated = false;

    let mut files = Vec::new();
    for file in plan.files {
        if ops_budget == 0 && patch_budget == 0 {
            break;
        }
        files.push(sanitize_file_attribution(
            file,
            &mut ops_budget,
            &mut patch_budget,
            &mut any_truncated,
        ));
    }

    let mut path_budget = max_bytes;
    let staged_paths = cap_safe_path_list(plan.staged_paths, &mut path_budget);
    let untouched_other_paths = cap_safe_path_list(plan.untouched_other_paths, &mut path_budget);
    let entangled_paths = cap_safe_path_list(plan.entangled_paths, &mut path_budget);

    AgentSelectivePlan {
        agent_scope: plan.agent_scope,
        files,
        staged_paths,
        untouched_other_paths,
        entangled_paths,
        combined_patch,
    }
}

fn sanitize_file_attribution(
    file: FileAttribution,
    ops_budget: &mut usize,
    patch_budget: &mut usize,
    any_truncated: &mut bool,
) -> FileAttribution {
    let mut hunks = Vec::new();
    for hunk in file.hunks {
        if *ops_budget == 0 {
            *any_truncated = true;
            break;
        }
        let mut ops = Vec::new();
        for op in hunk.ops {
            if *ops_budget == 0 {
                *any_truncated = true;
                break;
            }
            let scrubbed_text = scrub_secrets(&op.text);
            let scrubbed_actor = scrub_secrets(&op.actor);
            let cost = scrubbed_text
                .len()
                .saturating_add(scrubbed_actor.len())
                .saturating_add(ATTRIBUTED_OP_JSON_OVERHEAD);
            if cost <= *ops_budget {
                *ops_budget = ops_budget.saturating_sub(cost);
                ops.push(AttributedOp {
                    id: op.id,
                    kind: op.kind,
                    text: scrubbed_text,
                    actor: scrubbed_actor,
                    ownership: op.ownership,
                });
            } else {
                let allowance = ops_budget
                    .saturating_sub(scrubbed_actor.len())
                    .saturating_sub(ATTRIBUTED_OP_JSON_OVERHEAD);
                let kept = truncate_utf8_bytes(&scrubbed_text, allowance);
                let text = if kept.is_empty() {
                    "[truncated]".to_owned()
                } else {
                    format!("{kept}\n[truncated]")
                };
                ops.push(AttributedOp {
                    id: op.id,
                    kind: op.kind,
                    text,
                    actor: scrubbed_actor,
                    ownership: op.ownership,
                });
                *ops_budget = 0;
                *any_truncated = true;
                break;
            }
        }
        hunks.push(AttributedHunk {
            index: hunk.index,
            head_start: hunk.head_start,
            head_count: hunk.head_count,
            work_start: hunk.work_start,
            work_count: hunk.work_count,
            ownership: hunk.ownership,
            ops,
        });
    }

    let selective_patch = if *patch_budget == 0 {
        *any_truncated = true;
        "[truncated]".to_owned()
    } else {
        take_scrubbed_budget(&file.selective_patch, patch_budget, any_truncated)
    };

    FileAttribution {
        path: file.path,
        hunks,
        own_hunk_count: file.own_hunk_count,
        other_hunk_count: file.other_hunk_count,
        entangled_hunk_count: file.entangled_hunk_count,
        selected_content: None,
        selective_patch,
    }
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

/// Scrub secrets and cap [`CommitResult`] fields for `ToolOutput::details_json`.
pub(super) fn sanitize_commit_result(result: CommitResult, max_bytes: usize) -> CommitResult {
    let (subject, _) = scrub_and_cap(&result.subject, max_bytes);
    let mut files_budget = max_bytes;
    let files = cap_string_list(result.files, &mut files_budget);
    CommitResult {
        backend: result.backend,
        oid: result.oid,
        subject,
        files,
    }
}

/// Scrub secrets and cap [`CommitLintReport`] fields for `ToolOutput::details_json`.
pub(super) fn sanitize_lint_report(report: CommitLintReport, max_bytes: usize) -> CommitLintReport {
    let mut budget = max_bytes;
    let mut truncated = false;
    let parsed = report.parsed.map(|msg| {
        let scope = msg
            .scope
            .map(|text| take_scrubbed_budget(&text, &mut budget, &mut truncated));
        let summary = take_scrubbed_budget(&msg.summary, &mut budget, &mut truncated);
        let body = cap_string_list(msg.body, &mut budget);
        let footers = cap_string_list(msg.footers, &mut budget);
        ConventionalMessage {
            commit_type: msg.commit_type,
            scope,
            summary,
            body,
            footers,
        }
    });

    let mut issue_budget = max_bytes;
    let mut issues = Vec::new();
    for issue in report.issues {
        if issue_budget == 0 {
            break;
        }
        let message = scrub_secrets(&issue.message);
        let cost = message
            .len()
            .saturating_add(issue.code.len())
            .saturating_add(48);
        if cost <= issue_budget {
            issue_budget = issue_budget.saturating_sub(cost);
            issues.push(CommitLintIssue {
                severity: issue.severity,
                code: issue.code,
                message,
            });
        } else {
            let allowance = issue_budget
                .saturating_sub(issue.code.len())
                .saturating_sub(48);
            let kept = truncate_utf8_bytes(&message, allowance);
            issues.push(CommitLintIssue {
                severity: issue.severity,
                code: issue.code,
                message: if kept.is_empty() {
                    "[truncated]".to_owned()
                } else {
                    format!("{kept}\n[truncated]")
                },
            });
            break;
        }
    }

    CommitLintReport {
        valid: report.valid,
        parsed,
        issues,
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

/// Scrub secrets and cap [`StageHunksResult`] for `ToolOutput::details_json`.
pub(super) fn sanitize_stage_hunks_result(
    result: StageHunksResult,
    max_bytes: usize,
) -> StageHunksResult {
    let mut budget = max_bytes;
    StageHunksResult {
        staged_files: cap_string_list(result.staged_files, &mut budget),
        staged_hunk_count: result.staged_hunk_count,
        patch_bytes: result.patch_bytes,
    }
}

/// Scrub secrets and cap [`MultiCommitResult`] for `ToolOutput::details_json`.
pub(super) fn sanitize_multi_commit_result(
    result: MultiCommitResult,
    max_bytes: usize,
) -> MultiCommitResult {
    let per_commit_cap = (max_bytes / result.commits.len().max(1))
        .max(256)
        .min(max_bytes);
    let commits = result
        .commits
        .into_iter()
        .map(|commit| sanitize_commit_result(commit, per_commit_cap))
        .collect();
    let mut changelog_budget = max_bytes;
    let updated_changelogs = cap_string_list(result.updated_changelogs, &mut changelog_budget);
    MultiCommitResult {
        execution_order: result.execution_order,
        commits,
        updated_changelogs,
    }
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
