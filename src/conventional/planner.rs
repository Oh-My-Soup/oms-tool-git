//! [`CommitPlan`], topologically sorted [`MultiCommitSplit`], automatic diff-to-split
//! grouping, and transactional preflight multi-commit execution.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::Path,
};

use serde::{Deserialize, Serialize};

use super::{
    CommitLintPolicy, CommitLintReport, ConventionalMessage, ConventionalType, MAX_SUBJECT_CHARS,
    lint_commit_message_with_policy,
};
use crate::{
    changelog::ChangelogUpdate,
    diff::{HunkSelection, HunkSpec, ParsedDiff, select_file_hunks, validate_hunk_selections},
    error::GitToolError,
    safety::SafeRepoPath,
    vcs::CommitResult,
};

/// Maximum commits allowed inside a single [`MultiCommitSplit`] plan (`CS-37`).
pub const MAX_SPLIT_COMMITS: usize = 64;

/// Maximum characters allocated to an inferred or hinted scope during auto-splitting so the
/// synthesized `CS-60` subject always fits within [`MAX_SUBJECT_CHARS`] (`72`).
const MAX_AUTO_SPLIT_SCOPE_CHARS: usize = 32;

/// Optional `CHANGELOG.md` update attached to a [`CommitPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedChangelogUpdate {
    /// Target `CHANGELOG.md` path (`None` auto-detects nearest governing changelog).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<SafeRepoPath>,
    /// Entries to add or delete inside `## [Unreleased]`.
    pub update: ChangelogUpdate,
}

/// Plan for one atomic Conventional Commit covering specific files and/or unified diff hunks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitPlan {
    /// Conventional Commit message (linted against `CS-60`).
    pub message: ConventionalMessage,
    /// Specific files and/or hunks included in this commit.
    pub selections: Vec<HunkSelection>,
    /// Optional 0-based indices of prerequisite commits inside a [`MultiCommitSplit`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dependencies: Vec<usize>,
    /// Optional Keep-a-Changelog update applied and staged alongside this commit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changelog: Option<PlannedChangelogUpdate>,
}

impl CommitPlan {
    /// Validate this single commit plan against `CS-60` and an optional parsed diff.
    pub fn validate(
        &self,
        policy: CommitLintPolicy,
        diff: Option<&ParsedDiff>,
    ) -> Result<CommitLintReport, GitToolError> {
        if self.selections.is_empty() {
            return Err(GitToolError::InvalidCommitPlan {
                message: "commit plan must include at least one file or hunk selection".to_owned(),
            });
        }
        let file_paths: Vec<String> = self
            .selections
            .iter()
            .map(|sel| sel.path.as_str().to_owned())
            .collect();
        let rendered = self.message.format();
        let report =
            lint_commit_message_with_policy(&rendered, policy, &file_paths).into_result()?;

        if let Some(parsed_diff) = diff {
            let selection_errors = validate_hunk_selections(parsed_diff, &self.selections);
            if !selection_errors.is_empty() {
                let details = selection_errors
                    .iter()
                    .map(|err| format!("{}: {}", err.path, err.reason))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(GitToolError::InvalidCommitPlan { message: details });
            }
        }
        if let Some(changelog) = &self.changelog {
            changelog.update.validate()?;
        }
        Ok(report)
    }
}

/// Ordered multi-commit split plan separating unrelated changes into atomic `CS-60` commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiCommitSplit {
    /// Individual commit plans with optional dependency indices.
    pub commits: Vec<CommitPlan>,
}

/// Execution summary for a completed [`MultiCommitSplit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiCommitResult {
    /// Topological execution indices into [`MultiCommitSplit::commits`].
    pub execution_order: Vec<usize>,
    /// Created commits in execution order.
    pub commits: Vec<CommitResult>,
    /// Updated changelog files (if any).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub updated_changelogs: Vec<String>,
}

impl MultiCommitSplit {
    /// Validate all commits (`CS-60` lint, DAG acyclicity, hunk disjointness) and return the
    /// deterministic topological execution order.
    pub fn validate_and_order(
        &self,
        policy: CommitLintPolicy,
        diff: Option<&ParsedDiff>,
    ) -> Result<Vec<usize>, GitToolError> {
        if self.commits.is_empty() {
            return Err(GitToolError::InvalidCommitPlan {
                message: "multi-commit split plan must contain at least one commit".to_owned(),
            });
        }
        if self.commits.len() > MAX_SPLIT_COMMITS {
            return Err(GitToolError::LimitExceeded {
                resource: "split_commits",
                actual: self.commits.len(),
                limit: MAX_SPLIT_COMMITS,
            });
        }

        for commit in &self.commits {
            let _report = commit.validate(policy, diff)?;
        }

        validate_disjoint_selections(&self.commits, diff)?;
        compute_dependency_order(&self.commits)
    }

    /// Deterministically partition a [`ParsedDiff`] into logical `CS-60` commit groups
    /// (`build`, `ci`, `docs`, `test`, and code modules) with subjects guaranteed to fit within
    /// [`MAX_SUBJECT_CHARS`] (`72` chars).
    pub fn plan_from_diff(
        diff: &ParsedDiff,
        scope_hint: Option<&str>,
    ) -> Result<Self, GitToolError> {
        if diff.files.is_empty() {
            return Err(GitToolError::InvalidCommitPlan {
                message: "cannot build commit split plan from an empty diff".to_owned(),
            });
        }

        let sanitized_hint = scope_hint.and_then(sanitize_auto_scope);

        let mut buckets: BTreeMap<(u8, ConventionalType, Option<String>), Vec<SafeRepoPath>> =
            BTreeMap::new();
        for file in &diff.files {
            let safe_path = SafeRepoPath::parse(&file.path)?;
            let (priority, commit_type, inferred_scope) = classify_path_for_split(&file.path);
            let final_scope = sanitized_hint.clone().or(inferred_scope);
            buckets
                .entry((priority, commit_type, final_scope))
                .or_default()
                .push(safe_path);
        }

        let mut commits = Vec::with_capacity(buckets.len());
        let mut code_commit_indices = Vec::new();
        for ((_priority, commit_type, scope), paths) in buckets {
            if commits.len() >= MAX_SPLIT_COMMITS {
                return Err(GitToolError::LimitExceeded {
                    resource: "split_commits",
                    actual: commits.len().saturating_add(1),
                    limit: MAX_SPLIT_COMMITS,
                });
            }
            let summary = synthesize_bounded_split_summary(commit_type, scope.as_deref(), &paths);
            let selections = paths
                .into_iter()
                .map(|path| HunkSelection {
                    path,
                    hunks: HunkSpec::All,
                })
                .collect();
            let dependencies =
                if matches!(commit_type, ConventionalType::Test | ConventionalType::Docs) {
                    code_commit_indices.clone()
                } else {
                    Vec::new()
                };
            let current_idx = commits.len();
            if matches!(
                commit_type,
                ConventionalType::Feat | ConventionalType::Fix | ConventionalType::Build
            ) {
                code_commit_indices.push(current_idx);
            }
            commits.push(CommitPlan {
                message: ConventionalMessage::new(commit_type, scope, summary),
                selections,
                dependencies,
                changelog: None,
            });
        }

        Ok(Self { commits })
    }
}

/// Compute topological execution order for `commits` using Kahn's algorithm, rejecting cycles
/// and out-of-range dependency indices (`CS-34`).
pub fn compute_dependency_order(commits: &[CommitPlan]) -> Result<Vec<usize>, GitToolError> {
    let total = commits.len();
    let mut in_degree = vec![0usize; total];
    let mut dependents: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); total];

    for (commit_idx, plan) in commits.iter().enumerate() {
        for &dep_idx in &plan.dependencies {
            if dep_idx >= total {
                return Err(GitToolError::InvalidCommitPlan {
                    message: format!(
                        "commit {commit_idx} references out-of-range dependency index {dep_idx}"
                    ),
                });
            }
            if dep_idx == commit_idx {
                return Err(GitToolError::InvalidCommitPlan {
                    message: format!("commit {commit_idx} cannot depend on itself"),
                });
            }
            if let Some(edges) = dependents.get_mut(dep_idx) {
                if edges.insert(commit_idx) {
                    if let Some(deg) = in_degree.get_mut(commit_idx) {
                        *deg = deg.saturating_add(1);
                    }
                }
            }
        }
    }

    let mut ready = VecDeque::new();
    for (idx, &degree) in in_degree.iter().enumerate() {
        if degree == 0 {
            ready.push_back(idx);
        }
    }

    let mut order = Vec::with_capacity(total);
    while let Some(current) = ready.pop_front() {
        order.push(current);
        if let Some(next_nodes) = dependents.get(current) {
            for &next in next_nodes {
                if let Some(deg) = in_degree.get_mut(next) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.push_back(next);
                    }
                }
            }
        }
    }

    if order.len() != total {
        return Err(GitToolError::InvalidCommitPlan {
            message: "circular dependency detected in multi-commit split plan".to_owned(),
        });
    }
    Ok(order)
}

fn validate_disjoint_selections(
    commits: &[CommitPlan],
    diff: Option<&ParsedDiff>,
) -> Result<(), GitToolError> {
    if let Some(parsed) = diff {
        return validate_disjoint_against_diff(commits, parsed);
    }

    let mut whole_file_owners: BTreeMap<&str, usize> = BTreeMap::new();
    let mut hunk_index_owners: BTreeMap<(&str, usize), usize> = BTreeMap::new();
    let mut line_range_owners: BTreeMap<&str, Vec<(usize, usize, usize)>> = BTreeMap::new();

    for (commit_idx, plan) in commits.iter().enumerate() {
        for selection in &plan.selections {
            let path = selection.path.as_str();
            if let Some(&prior_owner) = whole_file_owners.get(path) {
                if prior_owner != commit_idx {
                    return Err(GitToolError::InvalidCommitPlan {
                        message: format!(
                            "file `{path}` is claimed by both commit {prior_owner} and commit {commit_idx}"
                        ),
                    });
                }
            }
            match &selection.hunks {
                HunkSpec::All => {
                    if hunk_index_owners
                        .iter()
                        .any(|((owned_path, _), &owner)| *owned_path == path && owner != commit_idx)
                        || line_range_owners.get(path).is_some_and(|ranges| {
                            ranges.iter().any(|&(_, _, owner)| owner != commit_idx)
                        })
                    {
                        return Err(GitToolError::InvalidCommitPlan {
                            message: format!(
                                "file `{path}` is claimed whole in commit {commit_idx} while another commit selects specific hunks or line ranges"
                            ),
                        });
                    }
                    whole_file_owners.insert(path, commit_idx);
                }
                HunkSpec::Indices { indices } => {
                    if indices.is_empty() {
                        return Err(GitToolError::InvalidCommitPlan {
                            message: format!(
                                "commit {commit_idx} has an empty hunk index selection for `{path}`"
                            ),
                        });
                    }
                    if line_range_owners.get(path).is_some_and(|ranges| {
                        ranges.iter().any(|&(_, _, owner)| owner != commit_idx)
                    }) {
                        return Err(GitToolError::InvalidCommitPlan {
                            message: format!(
                                "file `{path}` mixes hunk indices and line ranges across commits without a parsed diff to prove disjointness"
                            ),
                        });
                    }
                    for &hunk_idx in indices {
                        if hunk_idx == 0 {
                            return Err(GitToolError::InvalidCommitPlan {
                                message: format!(
                                    "commit {commit_idx} references invalid 0-based hunk index for `{path}`"
                                ),
                            });
                        }
                        if let Some(&prior_owner) = hunk_index_owners.get(&(path, hunk_idx)) {
                            if prior_owner != commit_idx {
                                return Err(GitToolError::InvalidCommitPlan {
                                    message: format!(
                                        "hunk {hunk_idx} of `{path}` is claimed by both commit {prior_owner} and commit {commit_idx}"
                                    ),
                                });
                            }
                        }
                        hunk_index_owners.insert((path, hunk_idx), commit_idx);
                    }
                }
                HunkSpec::LineRange { start, end } => {
                    if *start == 0 || *end < *start {
                        return Err(GitToolError::InvalidCommitPlan {
                            message: format!(
                                "invalid line range {start}..={end} for `{path}` in commit {commit_idx}"
                            ),
                        });
                    }
                    if hunk_index_owners
                        .iter()
                        .any(|((owned_path, _), &owner)| *owned_path == path && owner != commit_idx)
                    {
                        return Err(GitToolError::InvalidCommitPlan {
                            message: format!(
                                "file `{path}` mixes line ranges and hunk indices across commits without a parsed diff to prove disjointness"
                            ),
                        });
                    }
                    let existing = line_range_owners.entry(path).or_default();
                    for &(other_start, other_end, prior_owner) in existing.iter() {
                        if prior_owner != commit_idx && *start <= other_end && other_start <= *end {
                            return Err(GitToolError::InvalidCommitPlan {
                                message: format!(
                                    "line range {start}..={end} of `{path}` in commit {commit_idx} overlaps {other_start}..={other_end} in commit {prior_owner}"
                                ),
                            });
                        }
                    }
                    existing.push((*start, *end, commit_idx));
                }
            }
        }
    }
    Ok(())
}

fn validate_disjoint_against_diff(
    commits: &[CommitPlan],
    parsed: &ParsedDiff,
) -> Result<(), GitToolError> {
    let mut whole_file_owners: BTreeMap<&str, usize> = BTreeMap::new();
    let mut hunk_owners: BTreeMap<(&str, usize), usize> = BTreeMap::new();

    for (commit_idx, plan) in commits.iter().enumerate() {
        for selection in &plan.selections {
            let file = parsed.file(selection.path.as_str()).ok_or_else(|| {
                GitToolError::InvalidCommitPlan {
                    message: format!("file `{}` has no uncommitted diff", selection.path),
                }
            })?;
            let path = file.path.as_str();
            if let Some(&prior_owner) = whole_file_owners.get(path) {
                if prior_owner != commit_idx {
                    return Err(GitToolError::InvalidCommitPlan {
                        message: format!(
                            "file `{path}` is claimed by both commit {prior_owner} and commit {commit_idx}"
                        ),
                    });
                }
            }

            if matches!(selection.hunks, HunkSpec::All) || file.hunks.is_empty() {
                if hunk_owners
                    .iter()
                    .any(|((owned_path, _), &owner)| *owned_path == path && owner != commit_idx)
                {
                    return Err(GitToolError::InvalidCommitPlan {
                        message: format!(
                            "file `{path}` is claimed whole in commit {commit_idx} while another commit selects specific hunks"
                        ),
                    });
                }
                whole_file_owners.insert(path, commit_idx);
            } else {
                let chosen = select_file_hunks(file, &selection.hunks)?;
                for hunk in chosen {
                    if let Some(&prior_owner) = hunk_owners.get(&(path, hunk.index)) {
                        if prior_owner != commit_idx {
                            return Err(GitToolError::InvalidCommitPlan {
                                message: format!(
                                    "hunk {} of `{path}` is claimed by both commit {prior_owner} and commit {commit_idx}",
                                    hunk.index
                                ),
                            });
                        }
                    }
                    hunk_owners.insert((path, hunk.index), commit_idx);
                }
            }
        }
    }
    Ok(())
}

fn classify_path_for_split(path: &str) -> (u8, ConventionalType, Option<String>) {
    let lower = path.to_ascii_lowercase();
    if lower.starts_with(".github/workflows/") || lower.starts_with(".gitlab-ci") {
        return (1, ConventionalType::Ci, Some("ci".to_owned()));
    }
    if lower.ends_with("cargo.toml")
        || lower.ends_with("cargo.lock")
        || lower.ends_with("package.json")
        || lower.ends_with("makefile")
        || lower.ends_with("build.rs")
    {
        return (0, ConventionalType::Build, Some("build".to_owned()));
    }
    if lower.starts_with("tests/")
        || lower.contains("/tests/")
        || lower.contains("_test.")
        || lower.contains(".test.")
        || lower.contains(".spec.")
    {
        return (3, ConventionalType::Test, infer_module_scope(path));
    }
    let has_doc_ext = Path::new(path).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("md")
            || ext.eq_ignore_ascii_case("mdx")
            || ext.eq_ignore_ascii_case("rst")
            || ext.eq_ignore_ascii_case("adoc")
    });
    if has_doc_ext || lower.starts_with("docs/") {
        return (4, ConventionalType::Docs, None);
    }
    (2, ConventionalType::Feat, infer_module_scope(path))
}

fn infer_module_scope(path: &str) -> Option<String> {
    let mut parts = path.split('/');
    let first = parts.next()?;
    let candidate = if matches!(first, "src" | "crates" | "packages" | "tests") {
        parts
            .next()
            .and_then(|seg| seg.strip_suffix(".rs").or(Some(seg)))
            .unwrap_or(first)
    } else {
        first.strip_suffix(".rs").unwrap_or(first)
    };
    sanitize_auto_scope(candidate)
}

fn sanitize_auto_scope(raw: &str) -> Option<String> {
    let sanitized: String = raw
        .trim()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
        .take(MAX_AUTO_SPLIT_SCOPE_CHARS)
        .collect();
    if sanitized.is_empty() {
        None
    } else {
        Some(sanitized)
    }
}

fn synthesize_bounded_split_summary(
    commit_type: ConventionalType,
    scope: Option<&str>,
    paths: &[SafeRepoPath],
) -> String {
    let verb = match commit_type {
        ConventionalType::Feat => "add",
        ConventionalType::Fix => "fix",
        ConventionalType::Perf => "optimize",
        ConventionalType::Refactor => "refactor",
        ConventionalType::Style => "format",
        ConventionalType::Test => "add tests for",
        ConventionalType::Docs
        | ConventionalType::Ci
        | ConventionalType::Build
        | ConventionalType::Chore => "update",
    };

    let prefix_chars = match scope.map(str::trim).filter(|val| !val.is_empty()) {
        Some(scope_str) => commit_type
            .as_str()
            .chars()
            .count()
            .saturating_add(scope_str.chars().count())
            .saturating_add(4), // `(` + `)` + `: `
        None => commit_type.as_str().chars().count().saturating_add(2), // `: `
    };
    let budget = MAX_SUBJECT_CHARS.saturating_sub(prefix_chars).max(1);

    if paths.len() == 1 {
        if let Some(single) = paths.first() {
            let full_candidate = format!("{verb} {}", single.as_str());
            if full_candidate.chars().count() <= budget {
                return full_candidate;
            }
            let basename = single
                .as_str()
                .rsplit('/')
                .next()
                .unwrap_or(single.as_str());
            let base_candidate = format!("{verb} {basename}");
            if base_candidate.chars().count() <= budget {
                return base_candidate;
            }
            let short_candidate = format!("{verb} 1 file");
            if short_candidate.chars().count() <= budget {
                return short_candidate;
            }
            return truncate_chars_clean(&short_candidate, budget);
        }
    }

    let multi_candidate = format!("{verb} {} files", paths.len());
    if multi_candidate.chars().count() <= budget {
        multi_candidate
    } else {
        truncate_chars_clean(&multi_candidate, budget)
    }
}

fn truncate_chars_clean(text: &str, max_chars: usize) -> String {
    let truncated: String = text.chars().take(max_chars).collect();
    let trimmed = truncated.trim_end_matches([' ', '.', '-', '_', '/']);
    if trimmed.is_empty() {
        truncated.trim().to_owned()
    } else {
        trimmed.to_owned()
    }
}
