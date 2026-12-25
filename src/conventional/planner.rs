//! [`CommitPlan`], topologically sorted [`MultiCommitSplit`], automatic diff-to-split
//! grouping, and transactional preflight multi-commit execution.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fs,
    path::Path,
};

use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};

use super::{
    CommitLintPolicy, CommitLintReport, ConventionalMessage, ConventionalType,
    lint_commit_message_with_policy,
};
use crate::{
    changelog::{
        CHANGELOG_FILENAME, ChangelogUpdate, apply_changelog_update, detect_changelog_boundaries,
    },
    diff::{HunkSelection, HunkSpec, ParsedDiff, validate_hunk_selections},
    error::GitToolError,
    safety::{AuthorIdentity, SafeRepoPath},
    vcs::{CommitRequest, CommitResult, DiffRequest, VcsBackend, VcsFeature},
};

/// Maximum commits allowed inside a single [`MultiCommitSplit`] plan (`CS-37`).
pub const MAX_SPLIT_COMMITS: usize = 64;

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

        validate_disjoint_selections(&self.commits)?;
        compute_dependency_order(&self.commits)
    }

    /// Deterministically partition a [`ParsedDiff`] into logical `CS-60` commit groups
    /// (`build`, `ci`, `docs`, `test`, and code modules).
    pub fn plan_from_diff(
        diff: &ParsedDiff,
        scope_hint: Option<&str>,
    ) -> Result<Self, GitToolError> {
        if diff.files.is_empty() {
            return Err(GitToolError::InvalidCommitPlan {
                message: "cannot build commit split plan from an empty diff".to_owned(),
            });
        }

        let mut buckets: BTreeMap<(u8, ConventionalType, Option<String>), Vec<SafeRepoPath>> =
            BTreeMap::new();
        for file in &diff.files {
            let safe_path = SafeRepoPath::parse(&file.path)?;
            let (priority, commit_type, inferred_scope) = classify_path_for_split(&file.path);
            let final_scope = scope_hint
                .map(str::trim)
                .filter(|val| !val.is_empty())
                .map(ToOwned::to_owned)
                .or(inferred_scope);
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
            let summary = synthesize_split_summary(commit_type, &paths);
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

fn validate_disjoint_selections(commits: &[CommitPlan]) -> Result<(), GitToolError> {
    let mut whole_file_owners: BTreeMap<&str, usize> = BTreeMap::new();
    let mut hunk_index_owners: BTreeMap<(&str, usize), usize> = BTreeMap::new();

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
                        .keys()
                        .any(|(owned_path, _)| *owned_path == path)
                    {
                        return Err(GitToolError::InvalidCommitPlan {
                            message: format!(
                                "file `{path}` is claimed whole in commit {commit_idx} while another commit selects specific hunks"
                            ),
                        });
                    }
                    whole_file_owners.insert(path, commit_idx);
                }
                HunkSpec::Indices { indices } => {
                    for &hunk_idx in indices {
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
                HunkSpec::LineRange { .. } => {}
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
    let sanitized: String = candidate
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
        .take(32)
        .collect();
    if sanitized.is_empty() {
        None
    } else {
        Some(sanitized)
    }
}

fn synthesize_split_summary(commit_type: ConventionalType, paths: &[SafeRepoPath]) -> String {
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
    if paths.len() == 1 {
        if let Some(single) = paths.first() {
            return format!("{verb} {}", single.as_str());
        }
    }
    format!("{verb} {} files", paths.len())
}

/// Execute a validated [`MultiCommitSplit`] sequentially in topological dependency order.
///
/// Validates EVERY commit's `CS-60` message, DAG order, and hunk selections BEFORE performing
/// any repository mutation.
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

    let preflight_diff = backend
        .diff(&DiffRequest::default(), true, cancel.clone())
        .await?;
    let execution_order = split.validate_and_order(policy, preflight_diff.parsed.as_ref())?;

    let mut created_commits = Vec::with_capacity(execution_order.len());
    let mut updated_changelogs = Vec::new();

    for &step_idx in &execution_order {
        if cancel.is_cancelled() {
            return Err(GitToolError::Cancelled);
        }
        let Some(plan) = split.commits.get(step_idx) else {
            continue;
        };

        let mut changelog_paths_to_commit = Vec::new();
        if let Some(changelog_plan) = &plan.changelog {
            let target_changelog = if let Some(explicit) = &changelog_plan.path {
                explicit.clone()
            } else {
                let selected_paths: Vec<SafeRepoPath> =
                    plan.selections.iter().map(|sel| sel.path.clone()).collect();
                let detected = detect_changelog_boundaries(backend.boundary(), &selected_paths)?;
                if let Some(boundary_entry) = detected.first() {
                    boundary_entry.changelog_path.clone()
                } else {
                    SafeRepoPath::parse(CHANGELOG_FILENAME)?
                }
            };
            let contained = backend
                .boundary()
                .resolve(Path::new(target_changelog.as_str()))?;
            let current_content = fs::read_to_string(&contained.absolute)
                .map_err(|error| GitToolError::io("reading changelog", &error))?;
            let applied = apply_changelog_update(
                &current_content,
                &target_changelog,
                &changelog_plan.update,
            )?;
            if applied.changed {
                fs::write(&contained.absolute, &applied.rendered)
                    .map_err(|error| GitToolError::io("writing changelog", &error))?;
                updated_changelogs.push(target_changelog.as_str().to_owned());
                changelog_paths_to_commit.push(target_changelog);
            }
        }

        let commit_res = if backend.supports(VcsFeature::HunkStaging) {
            let _stage_res = backend
                .stage_hunks(&plan.selections, cancel.clone())
                .await?;
            if !changelog_paths_to_commit.is_empty() {
                backend
                    .stage_paths(&changelog_paths_to_commit, cancel.clone())
                    .await?;
            }
            backend
                .commit(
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
                .await?
        } else {
            let mut commit_paths = Vec::with_capacity(
                plan.selections
                    .len()
                    .saturating_add(changelog_paths_to_commit.len()),
            );
            for selection in &plan.selections {
                if !matches!(selection.hunks, HunkSpec::All) {
                    return Err(GitToolError::UnsupportedOperation {
                        operation: "sub_file_hunk_multi_commit",
                        backend: backend.kind().as_str(),
                    });
                }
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
