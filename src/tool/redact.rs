//! Secret scrubbing and `CS-37` byte capping for model-facing [`super::GitTool`] `details_json`
//! payloads (`CS-54`, `CS-55`, `CS-37`, `R19`).

use crate::{
    changelog::ChangelogApplyReport,
    diff::{DiffHunk, FileDiff, HunkLine, ParsedDiff},
    error::{scrub_secrets, truncate_utf8_bytes},
    journal::{AgentSelectivePlan, AttributedHunk, AttributedOp, FileAttribution},
    vcs::DiffResult,
};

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

/// Scrub secrets and enforce `max_bytes` across both `raw_diff` and `parsed` fields of a
/// [`DiffResult`] before embedding it in `ToolOutput::details_json`.
pub(super) fn sanitize_diff_result(diff: DiffResult, max_bytes: usize) -> DiffResult {
    let (raw_diff, raw_was_capped) = scrub_and_cap(&diff.raw_diff, max_bytes);
    let mut budget = max_bytes;
    let parsed = diff.parsed.map(|parsed_diff| {
        let mut sanitized_files = Vec::with_capacity(parsed_diff.files.len());
        for file in parsed_diff.files {
            sanitized_files.push(sanitize_file_diff(file, &mut budget));
        }
        ParsedDiff {
            files: sanitized_files,
        }
    });

    DiffResult {
        raw_diff,
        truncated: diff.truncated || raw_was_capped,
        parsed,
    }
}

fn take_scrubbed_budget(text: &str, budget: &mut usize) -> String {
    let scrubbed = scrub_secrets(text);
    if scrubbed.len() <= *budget {
        *budget = budget.saturating_sub(scrubbed.len());
        return scrubbed;
    }
    let kept = truncate_utf8_bytes(&scrubbed, *budget);
    *budget = 0;
    if kept.is_empty() {
        "[truncated]".to_owned()
    } else {
        format!("{kept}\n[truncated]")
    }
}

fn sanitize_file_diff(file: FileDiff, budget: &mut usize) -> FileDiff {
    let header = take_scrubbed_budget(&file.header, budget);
    let raw = take_scrubbed_budget(&file.raw, budget);
    let mut hunks = Vec::with_capacity(file.hunks.len());
    for hunk in file.hunks {
        hunks.push(sanitize_diff_hunk(hunk, budget));
    }
    FileDiff {
        old_path: file.old_path,
        new_path: file.new_path,
        path: file.path,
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

fn sanitize_diff_hunk(hunk: DiffHunk, budget: &mut usize) -> DiffHunk {
    let header = scrub_secrets(&hunk.header);
    let section_heading = scrub_secrets(&hunk.section_heading);
    let body = take_scrubbed_budget(&hunk.body, budget);
    let lines = hunk
        .lines
        .into_iter()
        .map(|line| HunkLine {
            kind: line.kind,
            text: take_scrubbed_budget(&line.text, budget),
        })
        .collect();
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

/// Scrub secrets and cap patch/line fields of [`AgentSelectivePlan`] before returning it in
/// `ToolOutput::details_json` (`CS-55`, `CS-37`).
pub(super) fn sanitize_agent_plan(
    plan: AgentSelectivePlan,
    max_bytes: usize,
) -> AgentSelectivePlan {
    let (combined_patch, _) = scrub_and_cap(&plan.combined_patch, max_bytes);
    let mut budget = max_bytes;
    let files = plan
        .files
        .into_iter()
        .map(|file| sanitize_file_attribution(file, &mut budget))
        .collect();

    AgentSelectivePlan {
        agent_scope: plan.agent_scope,
        files,
        staged_paths: plan.staged_paths,
        untouched_other_paths: plan.untouched_other_paths,
        entangled_paths: plan.entangled_paths,
        combined_patch,
    }
}

fn sanitize_file_attribution(file: FileAttribution, budget: &mut usize) -> FileAttribution {
    let selective_patch = take_scrubbed_budget(&file.selective_patch, budget);
    let hunks = file
        .hunks
        .into_iter()
        .map(|hunk| AttributedHunk {
            index: hunk.index,
            head_start: hunk.head_start,
            head_count: hunk.head_count,
            work_start: hunk.work_start,
            work_count: hunk.work_count,
            ownership: hunk.ownership,
            ops: hunk
                .ops
                .into_iter()
                .map(|op| AttributedOp {
                    id: op.id,
                    kind: op.kind,
                    text: take_scrubbed_budget(&op.text, budget),
                    actor: op.actor,
                    ownership: op.ownership,
                })
                .collect(),
        })
        .collect();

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

/// Scrub secrets and cap `rendered` in [`ChangelogApplyReport`] for `ToolOutput::details_json`.
pub(super) fn sanitize_changelog_report(
    mut report: ChangelogApplyReport,
    max_bytes: usize,
) -> ChangelogApplyReport {
    let (capped_rendered, _) = scrub_and_cap(&report.rendered, max_bytes);
    report.rendered = capped_rendered;
    report
}
