//! Unified [`VcsBackend`] supporting both Git and Jujutsu (`jj`) repositories.
//!
//! Auto-detects `.jj` and `.git` strictly inside the configured [`WorkspaceBoundary`] (`R13`),
//! preferring the deepest nested repository root. Every operation validates paths, revisions,
//! branch names, and author identities fail-closed before dispatching to [`GitBackend`] or
//! [`JjBackend`].

pub mod git;
pub mod jj;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use oms_platform_fs_safe::WorkspaceBoundary;
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};

pub use self::{
    git::{GitBackend, parse_git_branches, parse_git_log, parse_git_status_porcelain_z},
    jj::{
        JjBackend, JjBookmarkAction, build_jj_bookmark_args, build_jj_commit_args,
        build_jj_diff_args, build_jj_log_args, build_jj_status_args, parse_jj_bookmarks,
        parse_jj_log, parse_jj_status,
    },
};
use crate::{
    diff::{HunkSelection, ParsedDiff, parse_unified_diff},
    error::GitToolError,
    process::{
        CommandRunner, DEFAULT_COMMAND_TIMEOUT, DEFAULT_MAX_CAPTURE_BYTES, TokioCommandRunner,
    },
    safety::{AuthorIdentity, BranchName, CommitOid, RevisionSpec, SafeRepoPath},
};

/// Maximum number of log entries returned in one query (`CS-37`).
pub const MAX_LOG_LIMIT: usize = 200;

/// Default number of log entries returned when unspecified.
pub const DEFAULT_LOG_LIMIT: usize = 20;

/// Maximum unified context lines allowed on diff queries (`CS-37`).
pub const MAX_DIFF_CONTEXT_LINES: u32 = 50;

/// Maximum number of paths in a single status/diff/stage request (`CS-37`).
pub const MAX_PATHS_PER_REQUEST: usize = 512;

/// Backing VCS implementation detected for a workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VcsKind {
    /// Git repository (`.git` directory or linked-worktree pointer file).
    Git,
    /// Jujutsu workspace (`.jj` directory).
    Jj,
}

impl VcsKind {
    /// Stable lowercase identifier for diagnostics and JSON payloads.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Git => "git",
            Self::Jj => "jj",
        }
    }
}

/// Optional backend selection preference for colocated `.jj` + `.git` workspaces.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VcsPreference {
    /// Auto-detect: deepest root wins, but a `.jj` below a `.git` root is ignored; colocated `.jj` + `.git` at the same root defaults to Git
    /// so index/hunk-staging workflows work out of the box.
    #[default]
    Auto,
    /// Prefer Git when both `.git` and `.jj` exist at the same root.
    PreferGit,
    /// Prefer Jujutsu when both `.jj` and `.git` exist at the same root.
    PreferJj,
}

/// Capability points where Git and Jujutsu diverge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VcsFeature {
    /// Separate staging index diffs (`git diff --cached`). Git only.
    StagedDiff,
    /// Sub-file hunk staging into an index (`git apply --cached`). Git only.
    HunkStaging,
    /// Two-revision diffs (`base..head`). Supported by both Git and Jujutsu.
    RevDiff,
    /// Named branches / Jujutsu bookmarks. Supported by both.
    Branches,
}

/// Discovery metadata produced by [`detect_vcs_in_boundary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VcsDiscovery {
    /// Selected VCS backend kind.
    pub kind: VcsKind,
    /// Canonical/contained repository root directory inside the workspace boundary.
    pub repo_root: PathBuf,
    /// `true` when both `.jj` and `.git` coexist at `repo_root`.
    pub colocated: bool,
}

/// High-level change counts returned in [`StatusReport`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusSummary {
    /// Paths with staged changes in the index (always `0` on pure `jj`).
    pub staged: usize,
    /// Paths with unstaged modifications or working-copy edits.
    pub unstaged: usize,
    /// Untracked files (always `0` on `jj`, which auto-snapshots non-ignored files).
    pub untracked: usize,
    /// Paths with unresolved merge/rebase conflicts.
    pub conflicted: usize,
}

/// Single file entry in a repository status report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusEntry {
    /// Repository-relative path (new path for renames).
    pub path: String,
    /// Original path when renamed or copied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_path: Option<String>,
    /// Index / staged status code (`' '` if clean, `'?'` if untracked).
    pub index_status: char,
    /// Worktree status code (`' '` if clean, `'?'` if untracked).
    pub worktree_status: char,
    /// `true` when this path has unresolved conflicts.
    pub conflicted: bool,
}

/// Full structured status response from [`VcsBackend::status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusReport {
    /// Backing VCS (`git` or `jj`).
    pub backend: VcsKind,
    /// `true` when `.jj` and `.git` are colocated at this root.
    pub colocated: bool,
    /// Active branch name (Git) or bookmark/change label (Jujutsu).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// Current HEAD commit OID / working-copy commit ID (`None` on unborn branch).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_oid: Option<CommitOid>,
    /// Upstream tracking branch when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
    /// Aggregate status counts.
    pub summary: StatusSummary,
    /// Per-file change entries.
    pub entries: Vec<StatusEntry>,
}

/// Parameters for [`VcsBackend::status`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusRequest {
    /// Include untracked files (Git only; defaults to `true`).
    pub include_untracked: bool,
    /// Optional validated path filter.
    pub paths: Vec<SafeRepoPath>,
}

impl Default for StatusRequest {
    fn default() -> Self {
        Self {
            include_untracked: true,
            paths: Vec::new(),
        }
    }
}

/// Parameters for [`VcsBackend::diff`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiffRequest {
    /// Diff staged index vs HEAD (`git diff --cached`). Unsupported on pure `jj`.
    pub staged: bool,
    /// Optional base revision.
    pub base: Option<RevisionSpec>,
    /// Optional head revision (requires `base`).
    pub head: Option<RevisionSpec>,
    /// Optional validated repository-relative path filter.
    pub paths: Vec<SafeRepoPath>,
    /// Unified context lines (`None` uses VCS default of 3).
    pub context_lines: Option<u32>,
    /// Optional response byte cap (`CS-37`).
    pub max_bytes: Option<usize>,
}

/// Result of [`VcsBackend::diff`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffResult {
    /// Raw unified diff text from the VCS backend (exact for patch slicing; model-facing tool
    /// boundaries scrub secrets and apply output caps).
    pub raw_diff: String,
    /// `true` when raw output was truncated at the capture byte cap.
    pub truncated: bool,
    /// Parsed structured files and hunks when parsing succeeded or diff was non-truncated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parsed: Option<ParsedDiff>,
}

/// Parameters for [`VcsBackend::log`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogRequest {
    /// Maximum commits to return (clamped to [`MAX_LOG_LIMIT`]).
    pub limit: usize,
    /// Starting revision (`HEAD` / `@` when `None`).
    pub rev: Option<RevisionSpec>,
    /// Exclusive base revision (`base..rev`).
    pub base: Option<RevisionSpec>,
    /// Optional single file/directory path filter.
    pub path: Option<SafeRepoPath>,
}

impl Default for LogRequest {
    fn default() -> Self {
        Self {
            limit: DEFAULT_LOG_LIMIT,
            rev: None,
            base: None,
            path: None,
        }
    }
}

/// One commit history row returned by [`VcsBackend::log`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    /// Full commit identifier.
    pub oid: CommitOid,
    /// Abbreviated commit or Jujutsu change identifier.
    pub short_oid: String,
    /// Author display name.
    pub author_name: String,
    /// Commit author timestamp (ISO-8601 / RFC-3339).
    pub date: String,
    /// First-line commit subject.
    pub subject: String,
}

/// Branch (Git) or bookmark (Jujutsu) metadata row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchInfo {
    /// Branch or bookmark name.
    pub name: String,
    /// `true` when this is the currently checked-out branch / active working-copy bookmark.
    pub current: bool,
    /// Abbreviated target commit OID when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_oid: Option<String>,
    /// Upstream tracking ref when configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<String>,
}

/// Branch / bookmark operation dispatched via [`VcsBackend::branch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BranchAction {
    /// List local branches / bookmarks.
    List,
    /// Create a new branch / bookmark at `start_point` (or current HEAD/`@`).
    Create {
        /// New branch/bookmark name.
        name: BranchName,
        /// Optional starting revision.
        start_point: Option<RevisionSpec>,
    },
    /// Switch working copy to an existing branch / bookmark.
    Switch {
        /// Target branch/bookmark name.
        name: BranchName,
    },
    /// Delete a branch / bookmark.
    Delete {
        /// Branch/bookmark name to delete.
        name: BranchName,
        /// Force-delete unmerged branch (`-D`); refused unless explicitly enabled.
        force: bool,
    },
}

/// Result of [`VcsBackend::branch`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchResult {
    /// Backing VCS kind.
    pub backend: VcsKind,
    /// Action performed (`"list"`, `"create"`, `"switch"`, `"delete"`).
    pub action: String,
    /// Listed branches (populated for `list`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<BranchInfo>,
    /// Affected branch name (populated for `create`/`switch`/`delete`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
}

/// Parameters for [`VcsBackend::commit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitRequest {
    /// Full validated commit message (header + optional body/footers).
    pub message: String,
    /// Optional author override.
    pub author: Option<AuthorIdentity>,
    /// Allow creating a commit with an empty diff.
    pub allow_empty: bool,
    /// Amend the previous commit instead of creating a new one.
    pub amend: bool,
    /// Skip pre-commit and commit-msg hooks (`--no-verify`).
    pub no_verify: bool,
    /// Optional pathspec restriction (for path-scoped commits, e.g. on `jj` or explicit paths).
    pub paths: Vec<SafeRepoPath>,
}

/// Result of creating a commit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitResult {
    /// Backing VCS kind.
    pub backend: VcsKind,
    /// Resulting commit identifier (when reported by VCS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub oid: Option<CommitOid>,
    /// First-line commit subject.
    pub subject: String,
    /// Files included in this commit (when known).
    #[serde(default)]
    pub files: Vec<String>,
    /// Steps of the user's own `git commit` that were left out, such as hooks and signing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<String>,
}

/// Result of selective hunk staging.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageHunksResult {
    /// Files staged (fully or partially).
    pub staged_files: Vec<String>,
    /// Number of hunks staged across all selected files.
    pub staged_hunk_count: usize,
    /// Size in bytes of the unified patch applied to the index (0 if only whole untracked files).
    pub patch_bytes: usize,
}

/// Shared execution configuration for a [`VcsBackend`].
#[derive(Debug, Clone)]
pub struct VcsExecutionConfig {
    /// Per-command execution timeout (`CS-37`).
    pub timeout: Duration,
    /// Maximum bytes captured per stream (`CS-37`).
    pub max_capture_bytes: usize,
    /// Whether destructive force branch deletion (`git branch -D`) is permitted.
    pub allow_force_branch_delete: bool,
}

impl Default for VcsExecutionConfig {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_COMMAND_TIMEOUT,
            max_capture_bytes: DEFAULT_MAX_CAPTURE_BYTES,
            allow_force_branch_delete: false,
        }
    }
}

/// Detect `.jj` and/or `.git` strictly inside `boundary`, walking upward from `start_dir`
/// without ever inspecting any directory outside `boundary` (`R13`).
///
/// The deepest nested VCS root wins, except that a `.jj` below a `.git` root counts only with
/// [`VcsPreference::PreferJj`]: a normal clone can contain such a directory as plain files, and `jj`
/// would load the config in it. When both `.jj` and `.git` exist at the exact same root
/// (colocated workspace), `preference` selects the active backend (`Auto` and `PreferGit` pick
/// [`VcsKind::Git`]; `PreferJj` picks [`VcsKind::Jj`]).
pub fn detect_vcs_in_boundary(
    boundary: &WorkspaceBoundary,
    start_dir: &Path,
    preference: VcsPreference,
) -> Result<Option<VcsDiscovery>, GitToolError> {
    let contained_start = boundary.resolve(start_dir)?;
    let root_path = boundary.as_path();

    let mut current = contained_start.absolute;
    if current.is_file() {
        if let Some(parent) = current.parent() {
            current = parent.to_path_buf();
        }
    }

    let mut found_git: Option<PathBuf> = None;
    let mut found_jj: Option<PathBuf> = None;

    loop {
        if found_git.is_none() && has_git_marker(&current) {
            found_git = Some(current.clone());
        }
        if found_jj.is_none() && has_jj_marker(&current) {
            found_jj = Some(current.clone());
        }
        if current == root_path {
            break;
        }
        let Some(parent) = current.parent() else {
            break;
        };
        if !parent.starts_with(root_path) {
            break;
        }
        current = parent.to_path_buf();
    }

    match (found_git, found_jj) {
        (None, None) => Ok(None),
        (Some(git_root), None) => Ok(Some(VcsDiscovery {
            kind: VcsKind::Git,
            repo_root: git_root,
            colocated: false,
        })),
        (None, Some(jj_root)) => Ok(Some(VcsDiscovery {
            kind: VcsKind::Jj,
            repo_root: jj_root,
            colocated: false,
        })),
        (Some(git_root), Some(jj_root)) => {
            if git_root == jj_root {
                let kind = match preference {
                    VcsPreference::Auto | VcsPreference::PreferGit => VcsKind::Git,
                    VcsPreference::PreferJj => VcsKind::Jj,
                };
                Ok(Some(VcsDiscovery {
                    kind,
                    repo_root: git_root,
                    colocated: true,
                }))
            } else if preference == VcsPreference::PreferJj
                && is_strict_descendant(&jj_root, &git_root)
            {
                Ok(Some(VcsDiscovery {
                    kind: VcsKind::Jj,
                    repo_root: jj_root,
                    colocated: false,
                }))
            } else {
                Ok(Some(VcsDiscovery {
                    kind: VcsKind::Git,
                    repo_root: git_root,
                    colocated: false,
                }))
            }
        }
    }
}

fn has_git_marker(dir: &Path) -> bool {
    let marker = dir.join(".git");
    marker.is_dir() || marker.is_file()
}

fn has_jj_marker(dir: &Path) -> bool {
    let marker = dir.join(".jj");
    marker.is_dir()
}

fn is_strict_descendant(child: &Path, ancestor: &Path) -> bool {
    child != ancestor && child.starts_with(ancestor)
}

/// Unified Git + Jujutsu VCS backend adapter.
#[derive(Debug, Clone)]
pub enum VcsBackend {
    /// Native Git adapter.
    Git(GitBackend),
    /// Native Jujutsu (`jj`) adapter.
    Jj(JjBackend),
}

impl VcsBackend {
    /// Auto-detect and open the repository inside `workspace_root` using the production
    /// [`TokioCommandRunner`].
    pub fn detect(workspace_root: &Path, preference: VcsPreference) -> Result<Self, GitToolError> {
        Self::detect_with_runner(
            workspace_root,
            workspace_root,
            preference,
            Arc::new(TokioCommandRunner),
            VcsExecutionConfig::default(),
        )
    }

    /// Auto-detect and open a repository inside `workspace_root` starting at `start_dir`,
    /// using an injectable [`CommandRunner`] and explicit [`VcsExecutionConfig`].
    pub fn detect_with_runner(
        workspace_root: &Path,
        start_dir: &Path,
        preference: VcsPreference,
        runner: Arc<dyn CommandRunner>,
        config: VcsExecutionConfig,
    ) -> Result<Self, GitToolError> {
        let workspace_boundary = WorkspaceBoundary::new(workspace_root)?;
        let discovery = detect_vcs_in_boundary(&workspace_boundary, start_dir, preference)?
            .ok_or(GitToolError::NotARepository)?;
        let repo_boundary = WorkspaceBoundary::new(&discovery.repo_root)?;
        match discovery.kind {
            VcsKind::Git => Ok(Self::Git(GitBackend::new(
                repo_boundary,
                discovery.colocated,
                runner,
                config,
            ))),
            VcsKind::Jj => Ok(Self::Jj(JjBackend::new(
                repo_boundary,
                discovery.colocated,
                runner,
                config,
            ))),
        }
    }

    /// Explicitly open a [`GitBackend`] confined to `repo_root`.
    pub fn open_git(
        repo_root: &Path,
        runner: Arc<dyn CommandRunner>,
        config: VcsExecutionConfig,
    ) -> Result<Self, GitToolError> {
        let boundary = WorkspaceBoundary::new(repo_root)?;
        let colocated = has_jj_marker(boundary.as_path());
        Ok(Self::Git(GitBackend::new(
            boundary, colocated, runner, config,
        )))
    }

    /// Explicitly open a [`JjBackend`] confined to `repo_root`.
    pub fn open_jj(
        repo_root: &Path,
        runner: Arc<dyn CommandRunner>,
        config: VcsExecutionConfig,
    ) -> Result<Self, GitToolError> {
        let boundary = WorkspaceBoundary::new(repo_root)?;
        let colocated = has_git_marker(boundary.as_path());
        Ok(Self::Jj(JjBackend::new(
            boundary, colocated, runner, config,
        )))
    }

    /// Return which VCS kind backs this handle.
    pub const fn kind(&self) -> VcsKind {
        match self {
            Self::Git(_) => VcsKind::Git,
            Self::Jj(_) => VcsKind::Jj,
        }
    }

    /// Return `true` when `.jj` and `.git` coexist at this root.
    pub const fn is_colocated(&self) -> bool {
        match self {
            Self::Git(backend) => backend.is_colocated(),
            Self::Jj(backend) => backend.is_colocated(),
        }
    }

    /// Return the workspace boundary enforced on every path operation.
    pub fn boundary(&self) -> &WorkspaceBoundary {
        match self {
            Self::Git(backend) => backend.boundary(),
            Self::Jj(backend) => backend.boundary(),
        }
    }

    /// Return `true` when `feature` is supported by this backend.
    pub const fn supports(&self, feature: VcsFeature) -> bool {
        match self {
            Self::Git(_) => true,
            Self::Jj(_) => matches!(feature, VcsFeature::RevDiff | VcsFeature::Branches),
        }
    }

    /// Query structured repository status.
    pub async fn status(
        &self,
        request: &StatusRequest,
        cancel: CancelSignal,
    ) -> Result<StatusReport, GitToolError> {
        validate_path_count(&request.paths)?;
        match self {
            Self::Git(backend) => backend.status(request, cancel).await,
            Self::Jj(backend) => backend.status(request, cancel).await,
        }
    }

    /// Query unified diff text and optionally parse hunks.
    pub async fn diff(
        &self,
        request: &DiffRequest,
        parse_hunks: bool,
        cancel: CancelSignal,
    ) -> Result<DiffResult, GitToolError> {
        validate_path_count(&request.paths)?;
        if let Some(ctx_lines) = request.context_lines {
            if ctx_lines > MAX_DIFF_CONTEXT_LINES {
                return Err(GitToolError::LimitExceeded {
                    resource: "diff_context_lines",
                    actual: usize::try_from(ctx_lines).unwrap_or(usize::MAX),
                    limit: usize::try_from(MAX_DIFF_CONTEXT_LINES).unwrap_or(50),
                });
            }
        }
        if request.head.is_some() && request.base.is_none() {
            return Err(GitToolError::unsafe_input(
                "head",
                "`head` revision requires `base` revision to be specified",
            ));
        }

        let mut result = match self {
            Self::Git(backend) => backend.diff(request, cancel).await?,
            Self::Jj(backend) => backend.diff(request, cancel).await?,
        };
        if parse_hunks && !result.truncated {
            result.parsed = Some(parse_unified_diff(&result.raw_diff)?);
        }
        Ok(result)
    }

    /// Query recent commit history.
    pub async fn log(
        &self,
        request: &LogRequest,
        cancel: CancelSignal,
    ) -> Result<Vec<LogEntry>, GitToolError> {
        if request.limit == 0 || request.limit > MAX_LOG_LIMIT {
            return Err(GitToolError::LimitExceeded {
                resource: "log_limit",
                actual: request.limit,
                limit: MAX_LOG_LIMIT,
            });
        }
        match self {
            Self::Git(backend) => backend.log(request, cancel).await,
            Self::Jj(backend) => backend.log(request, cancel).await,
        }
    }

    /// Stage specific files and/or unified diff hunks into the Git index.
    ///
    /// Fails closed with [`GitToolError::UnsupportedOperation`] on pure Jujutsu workspaces.
    pub async fn stage_hunks(
        &self,
        selections: &[HunkSelection],
        cancel: CancelSignal,
    ) -> Result<StageHunksResult, GitToolError> {
        if selections.len() > MAX_PATHS_PER_REQUEST {
            return Err(GitToolError::LimitExceeded {
                resource: "hunk_selections",
                actual: selections.len(),
                limit: MAX_PATHS_PER_REQUEST,
            });
        }
        match self {
            Self::Git(backend) => backend.stage_hunks(selections, cancel).await,
            Self::Jj(_) => Err(GitToolError::UnsupportedOperation {
                operation: "stage_hunks",
                backend: "jj",
            }),
        }
    }

    /// Apply a pre-built unified patch directly into the Git index (`git apply --cached`).
    pub async fn stage_patch(
        &self,
        patch_text: &str,
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        match self {
            Self::Git(backend) => backend.stage_patch(patch_text, cancel).await,
            Self::Jj(_) => Err(GitToolError::UnsupportedOperation {
                operation: "stage_patch",
                backend: "jj",
            }),
        }
    }

    /// Stage whole repository-relative file paths into the Git index.
    pub async fn stage_paths(
        &self,
        paths: &[SafeRepoPath],
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        validate_path_count(paths)?;
        match self {
            Self::Git(backend) => backend.stage_paths(paths, cancel).await,
            Self::Jj(_) => Err(GitToolError::UnsupportedOperation {
                operation: "stage_paths",
                backend: "jj",
            }),
        }
    }

    /// Read a file's blob content at `HEAD` (returns `Ok(None)` if absent or unborn `HEAD`).
    pub async fn read_head_file(
        &self,
        path: &SafeRepoPath,
        cancel: CancelSignal,
    ) -> Result<Option<String>, GitToolError> {
        match self {
            Self::Git(backend) => backend.read_head_file(path, cancel).await,
            Self::Jj(backend) => backend.read_parent_file(path, cancel).await,
        }
    }

    /// Create a commit (Git index commit or Jujutsu working-copy commit).
    pub async fn commit(
        &self,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        validate_path_count(&request.paths)?;
        match self {
            Self::Git(backend) => backend.commit(request, cancel).await,
            Self::Jj(backend) => backend.commit(request, cancel).await,
        }
    }

    /// Commit ONLY the explicitly selected files/hunks.
    ///
    /// On Git, isolates the commit inside a temporary `GIT_INDEX_FILE` so unrelated pre-existing
    /// staged edits in `.git/index` are preserved untouched. On Jujutsu, supports whole-file
    /// selections (`HunkSpec::All`) via `jj commit -- <paths...>` and fails closed on sub-file
    /// hunk selections.
    pub async fn commit_selections(
        &self,
        selections: &[HunkSelection],
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        if selections.len() > MAX_PATHS_PER_REQUEST {
            return Err(GitToolError::LimitExceeded {
                resource: "hunk_selections",
                actual: selections.len(),
                limit: MAX_PATHS_PER_REQUEST,
            });
        }
        match self {
            Self::Git(backend) => backend.commit_selections(selections, request, cancel).await,
            Self::Jj(backend) => backend.commit_selections(selections, request, cancel).await,
        }
    }

    /// Execute a selective commit on Git using an isolated temporary `GIT_INDEX_FILE` initialized
    /// from `HEAD` plus `patch_text`, leaving the repository's shared index and any unrelated
    /// worktree modifications completely untouched!
    pub async fn commit_isolated_patch(
        &self,
        patch_text: &str,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        self.commit_isolated_patch_with_paths(patch_text, &[], request, cancel)
            .await
    }

    /// Internal variant of [`Self::commit_isolated_patch`] that also stages whole binary paths
    /// inside the isolated temporary index (used by [`crate::execute_multi_commit`]).
    pub(crate) async fn commit_isolated_patch_with_paths(
        &self,
        patch_text: &str,
        extra_whole_paths: &[SafeRepoPath],
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        match self {
            Self::Git(backend) => {
                backend
                    .commit_isolated_patch_with_paths(
                        patch_text,
                        extra_whole_paths,
                        request,
                        cancel,
                    )
                    .await
            }
            Self::Jj(_) => Err(GitToolError::UnsupportedOperation {
                operation: "commit_isolated_patch",
                backend: "jj",
            }),
        }
    }

    /// Execute a branch (Git) or bookmark (Jujutsu) operation.
    pub async fn branch(
        &self,
        action: &BranchAction,
        cancel: CancelSignal,
    ) -> Result<BranchResult, GitToolError> {
        match self {
            Self::Git(backend) => backend.branch(action, cancel).await,
            Self::Jj(backend) => backend.branch(action, cancel).await,
        }
    }
}

fn validate_path_count(paths: &[SafeRepoPath]) -> Result<(), GitToolError> {
    if paths.len() > MAX_PATHS_PER_REQUEST {
        return Err(GitToolError::LimitExceeded {
            resource: "paths",
            actual: paths.len(),
            limit: MAX_PATHS_PER_REQUEST,
        });
    }
    Ok(())
}
