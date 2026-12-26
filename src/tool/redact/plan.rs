//! Secret scrubbing and `CS-37` byte capping for agent plans, commit payloads, lint reports,
//! and multi-commit plans/results embedded in `ToolOutput::details_json` (`CS-54`, `CS-55`).

use std::collections::BTreeMap;

use super::{
    PATH_LIST_ENTRY_OVERHEAD, cap_safe_path_list, cap_string_list, scrub_and_cap,
    take_scrubbed_budget,
};
use crate::{
    changelog::{ChangelogCategory, ChangelogUpdate},
    conventional::{
        CommitLintIssue, CommitLintReport, CommitPlan, ConventionalMessage, MultiCommitResult,
        MultiCommitSplit, PlannedChangelogUpdate,
    },
    diff::{HunkSelection, HunkSpec},
    error::{scrub_secrets, truncate_utf8_bytes},
    journal::{AgentSelectivePlan, AttributedHunk, AttributedOp, FileAttribution},
    safety::AgentId,
    vcs::{CommitResult, StageHunksResult},
};

const FILE_ATTRIBUTION_JSON_OVERHEAD: usize = 112;
const ATTRIBUTED_HUNK_JSON_OVERHEAD: usize = 104;
const ATTRIBUTED_OP_JSON_OVERHEAD: usize = 72;
const COMMIT_RESULT_JSON_OVERHEAD: usize = 96;
const COMMIT_PLAN_JSON_OVERHEAD: usize = 80;
const HUNK_SELECTION_JSON_OVERHEAD: usize = 48;
const HUNK_SPEC_EXTRA_JSON_OVERHEAD: usize = 24;
const HUNK_INDEX_JSON_OVERHEAD: usize = 6;
const DEPENDENCY_INDEX_JSON_OVERHEAD: usize = 4;
const PLANNED_CHANGELOG_JSON_OVERHEAD: usize = 64;
const CHANGELOG_CATEGORY_JSON_OVERHEAD: usize = 24;

fn cap_agent_id_list(
    items: Vec<AgentId>,
    budget: &mut usize,
    truncated: &mut bool,
) -> Vec<AgentId> {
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

fn cap_usize_list(
    items: Vec<usize>,
    entry_cost: usize,
    budget: &mut usize,
    truncated: &mut bool,
) -> Vec<usize> {
    let mut kept = Vec::new();
    for item in items {
        if entry_cost > *budget {
            *budget = 0;
            *truncated = true;
            break;
        }
        *budget = budget.saturating_sub(entry_cost);
        kept.push(item);
    }
    kept
}

struct AgentPlanBudgets {
    max_bytes: usize,
    file_meta_budget: usize,
    ops_budget: usize,
    patch_budget: usize,
}

/// Scrub secrets and cap patch/op/path/metadata fields of [`AgentSelectivePlan`] before returning
/// it in `ToolOutput::details_json` (`CS-55`, `CS-37`).
pub(in crate::tool) fn sanitize_agent_plan(
    plan: AgentSelectivePlan,
    max_bytes: usize,
) -> AgentSelectivePlan {
    let (combined_patch, combined_capped) = scrub_and_cap(&plan.combined_patch, max_bytes);
    let mut budgets = AgentPlanBudgets {
        max_bytes,
        file_meta_budget: if combined_capped {
            max_bytes
        } else {
            max_bytes.saturating_mul(2)
        },
        ops_budget: if combined_capped {
            max_bytes
        } else {
            max_bytes.saturating_mul(2)
        },
        patch_budget: if combined_capped {
            (max_bytes / 2).max(128).min(max_bytes)
        } else {
            max_bytes
        },
    };

    let mut files = Vec::new();
    for file in plan.files {
        let all_content_exhausted = budgets.ops_budget == 0 && budgets.patch_budget == 0;
        let ops_only_exhausted = budgets.ops_budget == 0 && file.selective_patch.is_empty();
        let patch_only_exhausted = budgets.patch_budget == 0 && file.hunks.is_empty();
        if budgets.file_meta_budget == 0
            || all_content_exhausted
            || ops_only_exhausted
            || patch_only_exhausted
        {
            break;
        }
        let Some(sanitized) = sanitize_file_attribution(file, &mut budgets, files.is_empty())
        else {
            break;
        };
        files.push(sanitized);
    }

    let mut scope_budget = max_bytes;
    let mut scope_truncated = false;
    let agent_scope = cap_agent_id_list(plan.agent_scope, &mut scope_budget, &mut scope_truncated);
    let _ = scope_truncated;

    let mut path_budget = max_bytes;
    let mut paths_truncated = false;
    let staged_paths =
        cap_safe_path_list(plan.staged_paths, &mut path_budget, &mut paths_truncated);
    let untouched_other_paths = cap_safe_path_list(
        plan.untouched_other_paths,
        &mut path_budget,
        &mut paths_truncated,
    );
    let entangled_paths =
        cap_safe_path_list(plan.entangled_paths, &mut path_budget, &mut paths_truncated);
    let _ = paths_truncated;

    AgentSelectivePlan {
        agent_scope,
        files,
        staged_paths,
        untouched_other_paths,
        entangled_paths,
        combined_patch,
    }
}

fn sanitize_file_attribution(
    file: FileAttribution,
    budgets: &mut AgentPlanBudgets,
    is_first_file: bool,
) -> Option<FileAttribution> {
    let file_meta_cost = FILE_ATTRIBUTION_JSON_OVERHEAD.saturating_add(file.path.as_str().len());
    if file_meta_cost <= budgets.file_meta_budget {
        budgets.file_meta_budget = budgets.file_meta_budget.saturating_sub(file_meta_cost);
    } else if is_first_file && file.path.as_str().len() <= budgets.max_bytes {
        budgets.file_meta_budget = 0;
    } else {
        budgets.file_meta_budget = 0;
        return None;
    }

    let mut hunks = Vec::new();
    for hunk in file.hunks {
        if budgets.ops_budget == 0 || budgets.file_meta_budget == 0 {
            break;
        }
        if ATTRIBUTED_HUNK_JSON_OVERHEAD <= budgets.file_meta_budget {
            budgets.file_meta_budget = budgets
                .file_meta_budget
                .saturating_sub(ATTRIBUTED_HUNK_JSON_OVERHEAD);
        } else if hunks.is_empty() {
            budgets.file_meta_budget = 0;
        } else {
            budgets.file_meta_budget = 0;
            break;
        }
        let mut ops = Vec::new();
        for op in hunk.ops {
            if budgets.ops_budget == 0 {
                break;
            }
            let scrubbed_text = scrub_secrets(&op.text);
            let scrubbed_actor = scrub_secrets(&op.actor);
            let cost = scrubbed_text
                .len()
                .saturating_add(scrubbed_actor.len())
                .saturating_add(ATTRIBUTED_OP_JSON_OVERHEAD);
            if cost <= budgets.ops_budget {
                budgets.ops_budget = budgets.ops_budget.saturating_sub(cost);
                ops.push(AttributedOp {
                    id: op.id,
                    kind: op.kind,
                    text: scrubbed_text,
                    actor: scrubbed_actor,
                    ownership: op.ownership,
                });
            } else {
                let allowance = budgets
                    .ops_budget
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
                budgets.ops_budget = 0;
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

    // Preserve empty `selective_patch` (`""`) on `Other`-only / `Entangled` entries even when
    // `patch_budget == 0`; only non-empty patches are truncated.
    let mut patch_truncated = false;
    let selective_patch = take_scrubbed_budget(
        &file.selective_patch,
        &mut budgets.patch_budget,
        &mut patch_truncated,
    );
    let _ = patch_truncated;

    Some(FileAttribution {
        path: file.path,
        hunks,
        own_hunk_count: file.own_hunk_count,
        other_hunk_count: file.other_hunk_count,
        entangled_hunk_count: file.entangled_hunk_count,
        selected_content: None,
        selective_patch,
    })
}

/// Scrub secrets and cap [`CommitResult`] fields for `ToolOutput::details_json`.
pub(in crate::tool) fn sanitize_commit_result(
    result: CommitResult,
    max_bytes: usize,
) -> CommitResult {
    let (subject, _) = scrub_and_cap(&result.subject, max_bytes);
    let mut files_budget = max_bytes;
    let mut files_truncated = false;
    let files = cap_string_list(result.files, &mut files_budget, &mut files_truncated);
    let _ = files_truncated;
    CommitResult {
        backend: result.backend,
        oid: result.oid,
        subject,
        files,
        skipped: result.skipped,
    }
}

fn sanitize_conventional_message(
    msg: ConventionalMessage,
    budget: &mut usize,
    truncated: &mut bool,
) -> ConventionalMessage {
    let scope = msg
        .scope
        .map(|text| take_scrubbed_budget(&text, budget, truncated));
    let summary = take_scrubbed_budget(&msg.summary, budget, truncated);
    let body = cap_string_list(msg.body, budget, truncated);
    let footers = cap_string_list(msg.footers, budget, truncated);
    ConventionalMessage {
        commit_type: msg.commit_type,
        scope,
        summary,
        body,
        footers,
    }
}

/// Scrub secrets and cap [`CommitLintReport`] fields for `ToolOutput::details_json`.
pub(in crate::tool) fn sanitize_lint_report(
    report: CommitLintReport,
    max_bytes: usize,
) -> CommitLintReport {
    let mut budget = max_bytes;
    let mut truncated = false;
    let parsed = report
        .parsed
        .map(|msg| sanitize_conventional_message(msg, &mut budget, &mut truncated));
    let _ = truncated;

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

/// Scrub secrets and cap [`StageHunksResult`] for `ToolOutput::details_json`.
pub(in crate::tool) fn sanitize_stage_hunks_result(
    result: StageHunksResult,
    max_bytes: usize,
) -> StageHunksResult {
    let mut budget = max_bytes;
    let mut truncated = false;
    let staged_files = cap_string_list(result.staged_files, &mut budget, &mut truncated);
    let _ = truncated;
    StageHunksResult {
        staged_files,
        staged_hunk_count: result.staged_hunk_count,
        patch_bytes: result.patch_bytes,
    }
}

/// Scrub secrets and cap [`MultiCommitSplit`] fields for `dry_run` `ToolOutput::details_json`
/// (`CS-37`, `CS-55`).
pub(in crate::tool) fn sanitize_multi_commit_split(
    split: MultiCommitSplit,
    max_bytes: usize,
) -> (MultiCommitSplit, bool) {
    let mut budget = max_bytes;
    let mut truncated = false;
    let mut commits = Vec::new();

    for commit in split.commits {
        if budget == 0 {
            truncated = true;
            break;
        }
        if COMMIT_PLAN_JSON_OVERHEAD <= budget {
            budget = budget.saturating_sub(COMMIT_PLAN_JSON_OVERHEAD);
        } else if !commits.is_empty() {
            truncated = true;
            break;
        } else {
            budget = 0;
            truncated = true;
        }

        let message = sanitize_conventional_message(commit.message, &mut budget, &mut truncated);
        let selections = sanitize_hunk_selections(commit.selections, &mut budget, &mut truncated);
        let dependencies = cap_usize_list(
            commit.dependencies,
            DEPENDENCY_INDEX_JSON_OVERHEAD,
            &mut budget,
            &mut truncated,
        );
        let changelog = commit
            .changelog
            .and_then(|planned| sanitize_planned_changelog(planned, &mut budget, &mut truncated));

        commits.push(CommitPlan {
            message,
            selections,
            dependencies,
            changelog,
        });
    }

    (MultiCommitSplit { commits }, truncated)
}

fn sanitize_hunk_selections(
    selections: Vec<HunkSelection>,
    budget: &mut usize,
    truncated: &mut bool,
) -> Vec<HunkSelection> {
    let mut kept = Vec::new();
    for selection in selections {
        let extra_overhead = match &selection.hunks {
            HunkSpec::All => 0,
            HunkSpec::LineRange { .. } => HUNK_SPEC_EXTRA_JSON_OVERHEAD,
            HunkSpec::Indices { indices } => {
                HUNK_SPEC_EXTRA_JSON_OVERHEAD.saturating_add(if indices.is_empty() {
                    0
                } else {
                    HUNK_INDEX_JSON_OVERHEAD
                })
            }
        };
        let base_cost = HUNK_SELECTION_JSON_OVERHEAD
            .saturating_add(selection.path.as_str().len())
            .saturating_add(extra_overhead);
        if base_cost > *budget {
            *budget = 0;
            *truncated = true;
            break;
        }
        *budget = budget.saturating_sub(base_cost);

        let hunks = match selection.hunks {
            HunkSpec::All => HunkSpec::All,
            HunkSpec::LineRange { start, end } => HunkSpec::LineRange { start, end },
            HunkSpec::Indices { indices } => {
                let mut kept_indices = Vec::new();
                for (pos, idx) in indices.into_iter().enumerate() {
                    if pos == 0 {
                        kept_indices.push(idx);
                        continue;
                    }
                    if HUNK_INDEX_JSON_OVERHEAD > *budget {
                        *budget = 0;
                        *truncated = true;
                        break;
                    }
                    *budget = budget.saturating_sub(HUNK_INDEX_JSON_OVERHEAD);
                    kept_indices.push(idx);
                }
                HunkSpec::Indices {
                    indices: kept_indices,
                }
            }
        };

        kept.push(HunkSelection {
            path: selection.path,
            hunks,
        });
    }
    kept
}

fn sanitize_planned_changelog(
    planned: PlannedChangelogUpdate,
    budget: &mut usize,
    truncated: &mut bool,
) -> Option<PlannedChangelogUpdate> {
    let base_cost = PLANNED_CHANGELOG_JSON_OVERHEAD
        .saturating_add(planned.path.as_ref().map_or(0, |path| path.as_str().len()));
    if base_cost > *budget {
        *budget = 0;
        *truncated = true;
        return None;
    }
    *budget = budget.saturating_sub(base_cost);

    let additions = cap_changelog_map(planned.update.additions, budget, truncated);
    let deletions = cap_changelog_map(planned.update.deletions, budget, truncated);
    Some(PlannedChangelogUpdate {
        path: planned.path,
        update: ChangelogUpdate {
            additions,
            deletions,
        },
    })
}

fn cap_changelog_map(
    map: BTreeMap<ChangelogCategory, Vec<String>>,
    budget: &mut usize,
    truncated: &mut bool,
) -> BTreeMap<ChangelogCategory, Vec<String>> {
    let mut kept = BTreeMap::new();
    for (category, items) in map {
        if items.is_empty() {
            continue;
        }
        if CHANGELOG_CATEGORY_JSON_OVERHEAD > *budget {
            *budget = 0;
            *truncated = true;
            break;
        }
        *budget = budget.saturating_sub(CHANGELOG_CATEGORY_JSON_OVERHEAD);
        let capped_items = cap_string_list(items, budget, truncated);
        if !capped_items.is_empty() {
            kept.insert(category, capped_items);
        }
    }
    kept
}

/// Scrub secrets and cap [`MultiCommitResult`] for `ToolOutput::details_json`.
pub(in crate::tool) fn sanitize_multi_commit_result(
    result: MultiCommitResult,
    max_bytes: usize,
) -> MultiCommitResult {
    let mut commit_budget = max_bytes;
    let mut commits = Vec::new();
    for commit in result.commits {
        if commit_budget == 0 {
            break;
        }
        if COMMIT_RESULT_JSON_OVERHEAD <= commit_budget {
            commit_budget = commit_budget.saturating_sub(COMMIT_RESULT_JSON_OVERHEAD);
        } else if !commits.is_empty() {
            break;
        } else {
            commit_budget = 0;
        }
        let mut truncated = false;
        let subject = take_scrubbed_budget(&commit.subject, &mut commit_budget, &mut truncated);
        let files = cap_string_list(commit.files, &mut commit_budget, &mut truncated);
        let _ = truncated;
        commits.push(CommitResult {
            backend: commit.backend,
            oid: commit.oid,
            subject,
            files,
            skipped: commit.skipped,
        });
    }
    let mut changelog_budget = max_bytes;
    let mut changelog_truncated = false;
    let updated_changelogs = cap_string_list(
        result.updated_changelogs,
        &mut changelog_budget,
        &mut changelog_truncated,
    );
    let _ = changelog_truncated;
    MultiCommitResult {
        execution_order: result.execution_order,
        commits,
        updated_changelogs,
    }
}
