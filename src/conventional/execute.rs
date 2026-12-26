//! Transactional preflight and sequential execution for [`super::MultiCommitSplit`].

use std::collections::{BTreeMap, BTreeSet};

use oms_platform_fs_safe::EntryKind;
use oms_sdk::CancelSignal;

use super::{
    CommitLintPolicy, CommitPlan, MultiCommitResult, MultiCommitSplit, PlannedChangelogUpdate,
};
use crate::{
    changelog::{
        CHANGELOG_FILENAME, MAX_CHANGELOG_BYTES, apply_changelog_update,
        detect_changelog_boundaries,
    },
    diff::{
        FileDiff, HunkSpec, MAX_PARSED_DIFF_BYTES, ParsedDiff, build_selective_patch_with_applied,
        format_text_patch, join_patches, parse_unified_diff,
    },
    error::GitToolError,
    safety::{
        AuthorIdentity, SafeRepoPath, read_confined_bytes, read_confined_utf8, stat_confined_entry,
        write_confined_atomic,
    },
    vcs::{CommitRequest, DiffRequest, StatusRequest, VcsBackend, VcsFeature, VcsKind},
};

/// Build the preflight [`ParsedDiff`] covering all tracked unstaged diffs plus any truly
/// untracked files referenced in `split` (on Git), so both `dry_run` and `execute_multi_commit`
/// validate tracked and untracked selections identically without TOCTOU or unbounded reads.
pub(crate) async fn build_multi_commit_preflight_diff(
    backend: &VcsBackend,
    split: &MultiCommitSplit,
    cancel: CancelSignal,
) -> Result<ParsedDiff, GitToolError> {
    let preflight_diff = backend
        .diff(&DiffRequest::default(), true, cancel.clone())
        .await?;
    if preflight_diff.truncated {
        return Err(GitToolError::LimitExceeded {
            resource: "diff_bytes",
            actual: preflight_diff.raw_diff.len(),
            limit: MAX_PARSED_DIFF_BYTES,
        });
    }
    let mut parsed = preflight_diff.parsed.unwrap_or_default();

    if backend.kind() != VcsKind::Git {
        return Ok(parsed);
    }

    let mut missing_paths: BTreeSet<SafeRepoPath> = BTreeSet::new();
    for commit in &split.commits {
        for selection in &commit.selections {
            if parsed.file(selection.path.as_str()).is_none() {
                missing_paths.insert(selection.path.clone());
            }
        }
    }
    if missing_paths.is_empty() {
        return Ok(parsed);
    }

    let status = backend
        .status(
            &StatusRequest {
                include_untracked: true,
                paths: missing_paths.iter().cloned().collect(),
            },
            cancel,
        )
        .await?;
    let untracked_set: BTreeSet<String> = status
        .entries
        .into_iter()
        .filter(|entry| entry.index_status == '?' && entry.worktree_status == '?')
        .map(|entry| entry.path)
        .collect();

    for path in missing_paths {
        if !untracked_set.contains(path.as_str()) {
            continue;
        }
        let Some(entry) = stat_confined_entry(backend.boundary().as_path(), &path)? else {
            continue;
        };
        if entry.kind == EntryKind::Symlink {
            return Err(GitToolError::workspace_escape(format!(
                "symlink blocked in multi-commit preflight for `{path}`"
            )));
        }
        if entry.kind != EntryKind::File {
            continue;
        }
        let bytes = read_confined_bytes(
            backend.boundary().as_path(),
            &path,
            MAX_PARSED_DIFF_BYTES,
            "untracked_file_bytes",
        )?;
        match String::from_utf8(bytes) {
            Ok(text) => {
                let synthetic_patch = format_text_patch(&path, None, Some(&text));
                let mut synthetic_parsed = parse_unified_diff(&synthetic_patch)?;
                parsed.files.append(&mut synthetic_parsed.files);
            }
            Err(_non_utf8) => {
                let path_str = path.as_str().to_owned();
                let header = format!(
                    "diff --git a/{path_str} b/{path_str}\nnew file mode 100644\nBinary files /dev/null and b/{path_str} differ\n"
                );
                parsed.files.push(FileDiff {
                    old_path: None,
                    new_path: Some(path_str.clone()),
                    path: path_str,
                    is_new_file: true,
                    is_deleted_file: false,
                    is_binary: true,
                    header: header.clone(),
                    hunks: Vec::new(),
                    additions: 0,
                    deletions: 0,
                    raw: header,
                });
            }
        }
    }

    Ok(parsed)
}

fn resolve_target_changelog(
    backend: &VcsBackend,
    plan: &CommitPlan,
    changelog_plan: &PlannedChangelogUpdate,
) -> Result<SafeRepoPath, GitToolError> {
    if let Some(explicit) = &changelog_plan.path {
        return Ok(explicit.clone());
    }
    let selected_paths: Vec<SafeRepoPath> =
        plan.selections.iter().map(|sel| sel.path.clone()).collect();
    let detected = detect_changelog_boundaries(backend.boundary(), &selected_paths)?;
    if let Some(boundary_entry) = detected.first() {
        Ok(boundary_entry.changelog_path.clone())
    } else {
        SafeRepoPath::parse(CHANGELOG_FILENAME)
    }
}

/// Validated preflight state shared between `dry_run` and [`execute_multi_commit`].
pub(crate) struct MultiCommitPreflight {
    pub(crate) preflight_diff: ParsedDiff,
    pub(crate) execution_order: Vec<usize>,
    pub(crate) planned_changelog_targets: BTreeMap<usize, SafeRepoPath>,
}

/// Perform full transactional preflight validation for a [`MultiCommitSplit`] without mutating
/// the repository: validates `CS-60` messages, DAG order, hunk selections (including untracked
/// files), cross-commit `selections` vs `changelog` collisions, changelog cleanliness (refusing
/// any pre-existing staged, unstaged, untracked, or conflicted edits on `target_changelog`), and
/// Git index compatibility on selected paths.
pub(crate) async fn preflight_multi_commit_split(
    backend: &VcsBackend,
    split: &MultiCommitSplit,
    policy: CommitLintPolicy,
    cancel: CancelSignal,
) -> Result<MultiCommitPreflight, GitToolError> {
    let preflight_diff = build_multi_commit_preflight_diff(backend, split, cancel.clone()).await?;
    let execution_order = split.validate_and_order(policy, Some(&preflight_diff))?;

    if !backend.supports(VcsFeature::HunkStaging) {
        for &step_idx in &execution_order {
            if let Some(plan) = split.commits.get(step_idx) {
                for selection in &plan.selections {
                    if !matches!(selection.hunks, HunkSpec::All) {
                        return Err(GitToolError::UnsupportedOperation {
                            operation: "sub_file_hunk_multi_commit",
                            backend: backend.kind().as_str(),
                        });
                    }
                }
            }
        }
    }

    // Collect every path selected across ALL commits in the split first so cross-commit
    // collisions between `selections` and `changelog` are rejected before any mutation.
    let mut selected_path_owners: BTreeMap<SafeRepoPath, usize> = BTreeMap::new();
    let mut split_paths: BTreeSet<SafeRepoPath> = BTreeSet::new();
    for &step_idx in &execution_order {
        if let Some(plan) = split.commits.get(step_idx) {
            for selection in &plan.selections {
                selected_path_owners
                    .entry(selection.path.clone())
                    .or_insert(step_idx);
                split_paths.insert(selection.path.clone());
            }
        }
    }

    // Preflight all planned changelog updates and reject both same-commit and cross-commit
    // collisions against `selections`.
    let mut planned_changelog_targets: BTreeMap<usize, SafeRepoPath> = BTreeMap::new();
    let mut simulated_changelogs: BTreeMap<SafeRepoPath, String> = BTreeMap::new();
    let mut changelog_targets: BTreeSet<SafeRepoPath> = BTreeSet::new();

    for &step_idx in &execution_order {
        let Some(plan) = split.commits.get(step_idx) else {
            continue;
        };
        if let Some(changelog_plan) = &plan.changelog {
            let target_changelog = resolve_target_changelog(backend, plan, changelog_plan)?;
            if let Some(&selected_step_idx) = selected_path_owners.get(&target_changelog) {
                let message = if selected_step_idx == step_idx {
                    format!(
                        "commit {step_idx} specifies `{target_changelog}` in both `selections` and `changelog`"
                    )
                } else {
                    format!(
                        "changelog target `{target_changelog}` in commit {step_idx} collides with selection in commit {selected_step_idx}"
                    )
                };
                return Err(GitToolError::InvalidCommitPlan { message });
            }
            let current = if let Some(cached) = simulated_changelogs.get(&target_changelog) {
                cached.clone()
            } else {
                read_confined_utf8(
                    backend.boundary().as_path(),
                    &target_changelog,
                    MAX_CHANGELOG_BYTES,
                    "changelog_bytes",
                )?
            };
            let simulated =
                apply_changelog_update(&current, &target_changelog, &changelog_plan.update)?;
            simulated_changelogs.insert(target_changelog.clone(), simulated.rendered);
            changelog_targets.insert(target_changelog.clone());
            split_paths.insert(target_changelog.clone());
            planned_changelog_targets.insert(step_idx, target_changelog);
        }
    }

    // Fail closed BEFORE mutating any file or commit if:
    // 1. Any target changelog already has pre-existing uncommitted (staged, unstaged, untracked,
    //    or conflicted) edits that would otherwise be swept into the changelog commit; OR
    // 2. On Git, any file claimed by the split already has pre-existing staged edits in `.git/index`
    //    (unrelated staged files remain completely untouched!).
    let check_paths: Vec<SafeRepoPath> = if backend.supports(VcsFeature::HunkStaging) {
        split_paths.iter().cloned().collect()
    } else {
        changelog_targets.iter().cloned().collect()
    };
    if !check_paths.is_empty() {
        let status = backend
            .status(
                &StatusRequest {
                    include_untracked: true,
                    paths: check_paths,
                },
                cancel,
            )
            .await?;
        for entry in &status.entries {
            let is_changelog_target = changelog_targets.iter().any(|target| {
                target.as_str() == entry.path
                    || entry.original_path.as_deref() == Some(target.as_str())
            });
            if is_changelog_target {
                return Err(GitToolError::StagingConflict {
                    message: format!(
                        "changelog target `{}` has pre-existing uncommitted edits; commit or stash them before running multi-commit changelog updates",
                        entry.path
                    ),
                });
            }
            if backend.supports(VcsFeature::HunkStaging) {
                let is_staged = entry.index_status != ' '
                    && entry.index_status != '?'
                    && entry.index_status != '!';
                if is_staged {
                    return Err(GitToolError::StagingConflict {
                        message: format!(
                            "file `{}` selected by multi-commit split already has pre-existing staged changes in the Git index",
                            entry.path
                        ),
                    });
                }
            }
        }
    }

    Ok(MultiCommitPreflight {
        preflight_diff,
        execution_order,
        planned_changelog_targets,
    })
}

/// Execute a validated [`MultiCommitSplit`] sequentially in topological dependency order.
///
/// Validates EVERY commit's `CS-60` message, DAG order, hunk selections (including untracked
/// files), changelog updates, and index compatibility BEFORE performing any repository mutation.
/// On Git, commits execute via isolated temporary indexes (`commit_isolated_patch`) with exact
/// cumulative hunk-offset tracking, preserving both multi-hunk same-file splits AND any
/// unrelated pre-existing staged developer changes in `.git/index`.
pub async fn execute_multi_commit(
    backend: &VcsBackend,
    split: &MultiCommitSplit,
    policy: CommitLintPolicy,
    author: Option<&AuthorIdentity>,
    no_verify: bool,
    cancel: CancelSignal,
) -> Result<MultiCommitResult, GitToolError> {
    if let Some(auth) = author {
        auth.validate()?;
    }

    let MultiCommitPreflight {
        preflight_diff,
        execution_order,
        planned_changelog_targets,
    } = preflight_multi_commit_split(backend, split, policy, cancel.clone()).await?;

    let mut created_commits = Vec::with_capacity(execution_order.len());
    let mut updated_changelogs = Vec::new();
    let mut already_committed_hunks: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();

    for &step_idx in &execution_order {
        if cancel.is_cancelled() {
            return Err(GitToolError::Cancelled);
        }
        let Some(plan) = split.commits.get(step_idx) else {
            continue;
        };

        let mut changelog_patch_opt: Option<String> = None;
        let mut changelog_paths_to_commit = Vec::new();
        if let Some(changelog_plan) = &plan.changelog {
            let target_changelog = planned_changelog_targets
                .get(&step_idx)
                .cloned()
                .ok_or_else(|| GitToolError::ChangelogError {
                    message: "missing preflighted changelog target".to_owned(),
                })?;
            let current_content = read_confined_utf8(
                backend.boundary().as_path(),
                &target_changelog,
                MAX_CHANGELOG_BYTES,
                "changelog_bytes",
            )?;
            let applied = apply_changelog_update(
                &current_content,
                &target_changelog,
                &changelog_plan.update,
            )?;
            if applied.changed {
                let head_changelog = if backend.supports(VcsFeature::HunkStaging) {
                    backend
                        .read_head_file(&target_changelog, cancel.clone())
                        .await?
                } else {
                    None
                };
                write_confined_atomic(
                    backend.boundary().as_path(),
                    &target_changelog,
                    applied.rendered.as_bytes(),
                    false,
                )?;
                if backend.supports(VcsFeature::HunkStaging) {
                    let patch = format_text_patch(
                        &target_changelog,
                        head_changelog.as_deref(),
                        Some(&applied.rendered),
                    );
                    if !patch.is_empty() {
                        changelog_patch_opt = Some(patch);
                    }
                }
                updated_changelogs.push(target_changelog.as_str().to_owned());
                changelog_paths_to_commit.push(target_changelog);
            }
        }

        let commit_res = if backend.supports(VcsFeature::HunkStaging) {
            let patch_plan = build_selective_patch_with_applied(
                &preflight_diff,
                &plan.selections,
                &already_committed_hunks,
                true,
            )?;
            let full_patch = match changelog_patch_opt {
                Some(cl_patch) => join_patches(&[patch_plan.patch, cl_patch]),
                None => patch_plan.patch,
            };
            let result = backend
                .commit_isolated_patch_with_paths(
                    &full_patch,
                    &patch_plan.binary_whole_paths,
                    &CommitRequest {
                        message: plan.message.format(),
                        author: author.cloned(),
                        allow_empty: false,
                        amend: false,
                        no_verify,
                        paths: Vec::new(),
                    },
                    cancel.clone(),
                )
                .await?;
            for (file_path, indices) in patch_plan.selected_indices_by_file {
                already_committed_hunks
                    .entry(file_path)
                    .or_default()
                    .extend(indices);
            }
            result
        } else {
            let mut commit_paths = Vec::with_capacity(
                plan.selections
                    .len()
                    .saturating_add(changelog_paths_to_commit.len()),
            );
            for selection in &plan.selections {
                commit_paths.push(selection.path.clone());
            }
            commit_paths.extend(changelog_paths_to_commit);
            backend
                .commit(
                    &CommitRequest {
                        message: plan.message.format(),
                        author: author.cloned(),
                        allow_empty: false,
                        amend: false,
                        no_verify,
                        paths: commit_paths,
                    },
                    cancel.clone(),
                )
                .await?
        };

        created_commits.push(commit_res);
    }

    Ok(MultiCommitResult {
        execution_order,
        commits: created_commits,
        updated_changelogs,
    })
}
