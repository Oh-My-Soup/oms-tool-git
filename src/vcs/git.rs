//! Native Git CLI adapter (`GitBackend`) with strict `R13` path/flag hardening,
//! `--no-optional-locks` + `-c core.fsmonitor=false` reads, confined file access,
//! private-index selective commits, and unified diff hunk staging.

mod isolated;
mod parse;
mod safety_checks;
mod skipped_steps;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

use oms_platform_fs_safe::{EntryKind, WorkspaceBoundary};
use oms_sdk::CancelSignal;

pub use self::parse::{parse_git_branches, parse_git_log, parse_git_status_porcelain_z};
use super::{
    BranchAction, BranchInfo, BranchResult, CommitRequest, CommitResult, DiffRequest, DiffResult,
    LogEntry, LogRequest, StageHunksResult, StatusEntry, StatusReport, StatusRequest,
    StatusSummary, VcsExecutionConfig, VcsKind,
};
use crate::{
    diff::{
        HunkSelection, HunkSpec, MAX_PARSED_DIFF_BYTES, build_selective_patch_with_applied,
        format_text_patch, join_patches, parse_unified_diff, select_file_hunks,
    },
    error::GitToolError,
    process::{CommandRunner, CommandSpec, HARD_MAX_CAPTURE_BYTES, RawCommandOutput},
    safety::{
        CommitOid, SafeRepoPath, read_confined_utf8, stat_confined_entry,
        validate_commit_message_bytes,
    },
};

/// Endpoint that makes `git-lfs` use only objects it already has. `GIT_ALLOW_PROTOCOL` does not
/// bind `git-lfs`, and the repository could otherwise name any server in `.lfsconfig`.
const NO_LFS_DOWNLOAD: &str = "lfs.url=file:///dev/null";

/// Safe Git CLI overrides applied to every read-only invocation so hostile `.git/config`
/// cannot execute fsmonitor daemons, hooks, external pagers, diff drivers, signature checkers,
/// submodules, or network transports, and neither it nor the user's own config changes the output
/// that this crate parses.
pub(super) const SAFE_GIT_READ_ARGS: &[&str] = &[
    "--no-optional-locks",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.untrackedCache=false",
    "-c",
    if cfg!(windows) {
        "core.hooksPath=?:/none"
    } else {
        "core.hooksPath=/dev/null"
    },
    "-c",
    "core.pager=cat",
    "-c",
    "core.sshCommand=false",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "diff.noprefix=false",
    "-c",
    "diff.mnemonicPrefix=false",
    "-c",
    "diff.external=",
    "-c",
    "diff.srcPrefix=a/",
    "-c",
    "diff.dstPrefix=b/",
    "-c",
    "diff.context=3",
    "-c",
    "diff.submodule=short",
    "-c",
    "column.ui=never",
    "-c",
    "log.showSignature=false",
    "-c",
    NO_LFS_DOWNLOAD,
    "-c",
    "submodule.recurse=false",
    "-c",
    "maintenance.autoDetach=false",
    "-c",
    "gc.autoDetach=false",
    "-c",
    "gc.auto=0",
];

/// Safe Git CLI overrides applied to every mutating invocation so hostile `.git/config` cannot
/// execute hooks, GPG signers, external diff programs, submodules, or background GC.
const SAFE_GIT_WRITE_ARGS: &[&str] = &[
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.untrackedCache=false",
    "-c",
    if cfg!(windows) {
        "core.hooksPath=?:/none"
    } else {
        "core.hooksPath=/dev/null"
    },
    "-c",
    "core.pager=cat",
    "-c",
    "core.sshCommand=false",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "diff.noprefix=false",
    "-c",
    "diff.mnemonicPrefix=false",
    "-c",
    "diff.external=",
    "-c",
    "diff.srcPrefix=a/",
    "-c",
    "diff.dstPrefix=b/",
    "-c",
    "diff.context=3",
    "-c",
    "diff.submodule=short",
    "-c",
    "column.ui=never",
    "-c",
    "log.showSignature=false",
    "-c",
    NO_LFS_DOWNLOAD,
    "-c",
    "commit.gpgSign=false",
    "-c",
    "tag.gpgSign=false",
    "-c",
    "submodule.recurse=false",
    "-c",
    "maintenance.autoDetach=false",
    "-c",
    "gc.autoDetach=false",
    "-c",
    "gc.auto=0",
];

/// Workspace-confined Git backend powered by a hardened [`CommandRunner`].
#[derive(Debug, Clone)]
pub struct GitBackend {
    boundary: WorkspaceBoundary,
    colocated: bool,
    runner: Arc<dyn CommandRunner>,
    config: VcsExecutionConfig,
}

#[derive(Debug, Clone)]
struct PreparedSelectionStaging {
    patch: String,
    whole_paths: Vec<SafeRepoPath>,
    staged_files: Vec<String>,
    staged_hunk_count: usize,
}

impl GitBackend {
    /// Construct a new [`GitBackend`] bound to `boundary`.
    pub fn new(
        boundary: WorkspaceBoundary,
        colocated: bool,
        runner: Arc<dyn CommandRunner>,
        config: VcsExecutionConfig,
    ) -> Self {
        Self {
            boundary,
            colocated,
            runner,
            config,
        }
    }

    /// Returns `true` when this repository is colocated with `.jj`.
    pub const fn is_colocated(&self) -> bool {
        self.colocated
    }

    /// Borrow the enforced [`WorkspaceBoundary`].
    pub fn boundary(&self) -> &WorkspaceBoundary {
        &self.boundary
    }

    /// Run a read-only `git` command with `--no-optional-locks` and hostile-config defenses.
    async fn run_read(
        &self,
        args: Vec<String>,
        max_bytes: Option<usize>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
        self.ensure_no_unsafe_repo_config(cancel.clone()).await?;
        let mut full_args = Vec::with_capacity(args.len().saturating_add(SAFE_GIT_READ_ARGS.len()));
        for setting in SAFE_GIT_READ_ARGS {
            full_args.push((*setting).to_owned());
        }
        full_args.extend(args);
        let spec = CommandSpec::new("git", self.boundary.as_path().to_path_buf(), full_args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(max_bytes.unwrap_or(self.config.max_capture_bytes));
        self.runner.run(spec, cancel).await
    }

    /// Run a read-only `git` command returning raw `stdout` bytes (for strict UTF-8/truncation checks).
    async fn run_read_raw(
        &self,
        args: Vec<String>,
        max_bytes: Option<usize>,
        cancel: CancelSignal,
    ) -> Result<RawCommandOutput, GitToolError> {
        self.ensure_no_unsafe_repo_config(cancel.clone()).await?;
        let mut full_args = Vec::with_capacity(args.len().saturating_add(SAFE_GIT_READ_ARGS.len()));
        for setting in SAFE_GIT_READ_ARGS {
            full_args.push((*setting).to_owned());
        }
        full_args.extend(args);
        let spec = CommandSpec::new("git", self.boundary.as_path().to_path_buf(), full_args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(max_bytes.unwrap_or(self.config.max_capture_bytes));
        self.runner.run_raw(spec, cancel).await
    }

    /// Run a mutating `git` command pinning fsmonitor, hooks, GPG, submodules, and unsafe transports off.
    async fn run_write(
        &self,
        args: Vec<String>,
        stdin: Option<Vec<u8>>,
        extra_env: Vec<(String, String)>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
        self.ensure_no_unsafe_repo_config(cancel.clone()).await?;
        let mut full_args =
            Vec::with_capacity(args.len().saturating_add(SAFE_GIT_WRITE_ARGS.len()));
        for setting in SAFE_GIT_WRITE_ARGS {
            full_args.push((*setting).to_owned());
        }
        full_args.extend(args);
        let mut spec = CommandSpec::new("git", self.boundary.as_path().to_path_buf(), full_args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(self.config.max_capture_bytes);
        if let Some(bytes) = stdin {
            spec = spec.with_stdin(bytes);
        }
        for (env_key, env_value) in extra_env {
            spec = spec.with_env(env_key, env_value);
        }
        self.runner.run(spec, cancel).await
    }

    fn verify_paths_in_workspace(&self, paths: &[SafeRepoPath]) -> Result<(), GitToolError> {
        for path in paths {
            let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        }
        Ok(())
    }

    /// Resolve current `HEAD` commit OID, returning `Ok(None)` for an unborn branch.
    pub async fn head_oid(&self, cancel: CancelSignal) -> Result<Option<CommitOid>, GitToolError> {
        self.resolve_optional_commit("HEAD", cancel).await
    }

    async fn resolve_optional_commit(
        &self,
        reference: &str,
        cancel: CancelSignal,
    ) -> Result<Option<CommitOid>, GitToolError> {
        let output = self
            .run_read(
                vec![
                    "rev-parse".to_owned(),
                    "--verify".to_owned(),
                    "--quiet".to_owned(),
                    reference.to_owned(),
                ],
                None,
                cancel,
            )
            .await?;
        if output.exit_code != 0 {
            return Ok(None);
        }
        let trimmed = output.stdout.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        Ok(Some(CommitOid::parse(trimmed)?))
    }

    /// Query structured Git status (`git status --porcelain=v1 -z -b`).
    pub async fn status(
        &self,
        request: &StatusRequest,
        cancel: CancelSignal,
    ) -> Result<StatusReport, GitToolError> {
        self.verify_paths_in_workspace(&request.paths)?;
        let mut args = vec![
            "status".to_owned(),
            "--porcelain=v1".to_owned(),
            "-z".to_owned(),
            "-b".to_owned(),
            if request.include_untracked {
                "--untracked-files=all".to_owned()
            } else {
                "--untracked-files=no".to_owned()
            },
        ];
        if !request.paths.is_empty() {
            args.push("--".to_owned());
            for path in &request.paths {
                args.push(path.as_str().to_owned());
            }
        }
        let output = self
            .run_read(args, None, cancel.clone())
            .await?
            .into_checked("git")?;
        let (branch, upstream, entries, summary) = parse_git_status_porcelain_z(&output.stdout);
        let head_oid = self.head_oid(cancel).await?;

        Ok(StatusReport {
            backend: VcsKind::Git,
            colocated: self.colocated,
            branch,
            head_oid,
            upstream,
            summary,
            entries,
        })
    }

    /// Generate an exact unified Git diff (`--no-ext-diff --no-textconv --no-color`).
    ///
    /// Always terminates revision arguments with `--` even when `paths` is empty so Git never
    /// interprets a revision token as a pathspec (`R13`). Returns exact unredacted diff text so
    /// downstream patch slicing and `git apply --cached` never corrupt the index.
    pub async fn diff(
        &self,
        request: &DiffRequest,
        cancel: CancelSignal,
    ) -> Result<DiffResult, GitToolError> {
        self.verify_paths_in_workspace(&request.paths)?;
        let mut args = vec![
            "diff".to_owned(),
            "--no-ext-diff".to_owned(),
            "--no-textconv".to_owned(),
            "--no-color".to_owned(),
        ];
        if request.staged {
            args.push("--cached".to_owned());
        }
        if let Some(context) = request.context_lines {
            args.push(format!("-U{context}"));
        }
        if let Some(base) = &request.base {
            args.push(base.as_str().to_owned());
        }
        if let Some(head) = &request.head {
            args.push(head.as_str().to_owned());
        }
        args.push("--".to_owned());
        for path in &request.paths {
            args.push(path.as_str().to_owned());
        }
        let output = self
            .run_read(args, request.max_bytes, cancel)
            .await?
            .into_checked("git")?;

        Ok(DiffResult {
            raw_diff: output.stdout,
            truncated: output.stdout_truncated,
            parsed: None,
        })
    }

    /// Query commit log entries using unambiguous ASCII record/unit separators.
    ///
    /// Always appends `--` after revisions so Git never resolves a revision token as a pathspec.
    pub async fn log(
        &self,
        request: &LogRequest,
        cancel: CancelSignal,
    ) -> Result<Vec<LogEntry>, GitToolError> {
        if let Some(path) = &request.path {
            let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        }
        let mut args = vec![
            "log".to_owned(),
            "--no-color".to_owned(),
            format!("--max-count={}", request.limit),
            "--format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e".to_owned(),
        ];
        match (&request.base, &request.rev) {
            (Some(base), Some(rev)) => args.push(format!("{}..{}", base.as_str(), rev.as_str())),
            (Some(base), None) => args.push(format!("{}..HEAD", base.as_str())),
            (None, Some(rev)) => args.push(rev.as_str().to_owned()),
            (None, None) => {}
        }
        args.push("--".to_owned());
        if let Some(path) = &request.path {
            args.push(path.as_str().to_owned());
        }
        let output = self.run_read(args, None, cancel).await?;
        if output.exit_code != 0 {
            let lowered = output.stderr.to_ascii_lowercase();
            if lowered.contains("does not have any commits yet")
                || lowered.contains("your current branch")
                    && lowered.contains("does not have any commits")
            {
                return Ok(Vec::new());
            }
            return Err(GitToolError::command_failed(
                "git",
                output.exit_code,
                &output.stdout,
                &output.stderr,
            ));
        }
        parse_git_log(&output.stdout)
    }

    /// Read a tracked file's content at `HEAD` (`Ok(None)` if unborn or absent in `HEAD`).
    ///
    /// Fails closed on capture truncation ([`GitToolError::LimitExceeded`]) and binary/non-UTF-8
    /// baseline blobs ([`GitToolError::StagingConflict`]) so attribution never operates on
    /// silently truncated or lossily decoded baseline content.
    pub async fn read_head_file(
        &self,
        path: &SafeRepoPath,
        cancel: CancelSignal,
    ) -> Result<Option<String>, GitToolError> {
        let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        let spec = format!("HEAD:{}", path.as_str());
        let output = self
            .run_read_raw(vec!["show".to_owned(), spec], None, cancel)
            .await?;
        if output.exit_code != 0 {
            return Ok(None);
        }
        if output.stdout_truncated {
            return Err(GitToolError::LimitExceeded {
                resource: "head_file_bytes",
                actual: output.stdout.len().saturating_add(1),
                limit: self.config.max_capture_bytes.min(HARD_MAX_CAPTURE_BYTES),
            });
        }
        if output.stdout.contains(&0) {
            return Err(GitToolError::StagingConflict {
                message: format!("`{path}` at HEAD is a binary file; stage whole file explicitly"),
            });
        }
        let text = String::from_utf8(output.stdout).map_err(|_| GitToolError::StagingConflict {
            message: format!(
                "`{path}` at HEAD is not valid UTF-8 text; stage whole file explicitly"
            ),
        })?;
        Ok(Some(text))
    }

    /// Stage whole workspace-relative files with `git add -A -- <paths...>`.
    pub async fn stage_paths(
        &self,
        paths: &[SafeRepoPath],
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        if paths.is_empty() {
            return Ok(());
        }
        self.verify_paths_in_workspace(paths)?;
        let mut args = vec!["add".to_owned(), "-A".to_owned(), "--".to_owned()];
        for path in paths {
            args.push(path.as_str().to_owned());
        }
        let _ = self
            .run_write(args, None, Vec::new(), cancel)
            .await?
            .into_checked("git")?;
        Ok(())
    }

    /// Apply a validated unified patch directly to the Git index (`git apply --cached`).
    pub async fn stage_patch(
        &self,
        patch_text: &str,
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        if patch_text.trim().is_empty() {
            return Ok(());
        }
        self.validate_unified_patch_safety(patch_text)?;
        let args = vec![
            "apply".to_owned(),
            "--cached".to_owned(),
            "--whitespace=nowarn".to_owned(),
            "-".to_owned(),
        ];
        let _ = self
            .run_write(
                args,
                Some(patch_text.as_bytes().to_vec()),
                Vec::new(),
                cancel,
            )
            .await?
            .into_checked("git")?;
        Ok(())
    }

    async fn prepare_selection_staging(
        &self,
        selections: &[HunkSelection],
        cancel: CancelSignal,
    ) -> Result<PreparedSelectionStaging, GitToolError> {
        if selections.is_empty() {
            return Err(GitToolError::PatchError {
                message: "at least one hunk selection is required".to_owned(),
            });
        }
        let mut requested_paths = Vec::with_capacity(selections.len());
        for selection in selections {
            let _contained = self.boundary.resolve(Path::new(selection.path.as_str()))?;
            requested_paths.push(selection.path.clone());
        }

        let diff_res = self
            .diff(
                &DiffRequest {
                    staged: false,
                    base: None,
                    head: None,
                    paths: requested_paths,
                    context_lines: None,
                    max_bytes: None,
                },
                cancel.clone(),
            )
            .await?;
        if diff_res.truncated {
            return Err(GitToolError::LimitExceeded {
                resource: "diff_bytes",
                actual: diff_res.raw_diff.len(),
                limit: self.config.max_capture_bytes,
            });
        }
        let parsed = parse_unified_diff(&diff_res.raw_diff)?;

        // Identify missing selections that might be genuinely untracked files (never clean tracked files!).
        let missing_paths: Vec<SafeRepoPath> = selections
            .iter()
            .filter(|sel| parsed.file(sel.path.as_str()).is_none())
            .map(|sel| sel.path.clone())
            .collect();
        let untracked_paths: BTreeSet<String> = if missing_paths.is_empty() {
            BTreeSet::new()
        } else {
            let status_report = self
                .status(
                    &StatusRequest {
                        include_untracked: true,
                        paths: missing_paths,
                    },
                    cancel,
                )
                .await?;
            status_report
                .entries
                .into_iter()
                .filter(|entry| entry.index_status == '?' && entry.worktree_status == '?')
                .map(|entry| entry.path)
                .collect()
        };

        let mut tracked_selections = Vec::new();
        let mut untracked_by_path: BTreeMap<SafeRepoPath, Vec<HunkSelection>> = BTreeMap::new();
        let mut staged_files = Vec::new();
        let mut staged_hunk_count = 0usize;

        for selection in selections {
            if let Some(file_diff) = parsed.file(selection.path.as_str()) {
                if !matches!(selection.hunks, HunkSpec::All) {
                    let _validated = select_file_hunks(file_diff, &selection.hunks)?;
                }
                staged_files.push(selection.path.as_str().to_owned());
                tracked_selections.push(selection.clone());
                continue;
            }
            if !untracked_paths.contains(selection.path.as_str()) {
                return Err(GitToolError::PatchError {
                    message: format!("no unstaged changes found for `{}`", selection.path),
                });
            }
            untracked_by_path
                .entry(selection.path.clone())
                .or_default()
                .push(selection.clone());
        }

        let mut patch_parts = Vec::new();
        let mut whole_paths_set: BTreeSet<SafeRepoPath> = BTreeSet::new();
        let empty_committed = BTreeMap::new();

        if !tracked_selections.is_empty() {
            let tracked_plan = build_selective_patch_with_applied(
                &parsed,
                &tracked_selections,
                &empty_committed,
                true,
            )?;
            if !tracked_plan.patch.is_empty() {
                patch_parts.push(tracked_plan.patch);
            }
            for indices in tracked_plan.selected_indices_by_file.values() {
                staged_hunk_count = staged_hunk_count.saturating_add(indices.len().max(1));
            }
            for binary_path in tracked_plan.binary_whole_paths {
                if whole_paths_set.insert(binary_path) {
                    staged_hunk_count = staged_hunk_count.saturating_add(1);
                }
            }
        }

        for (untracked_path, file_selections) in untracked_by_path {
            let entry = stat_confined_entry(self.boundary.as_path(), &untracked_path)?;
            match entry {
                Some(info) if info.kind == EntryKind::File => {
                    let all_whole = file_selections
                        .iter()
                        .all(|sel| matches!(sel.hunks, HunkSpec::All));
                    if all_whole {
                        if whole_paths_set.insert(untracked_path.clone()) {
                            staged_hunk_count = staged_hunk_count.saturating_add(1);
                        }
                        staged_files.push(untracked_path.as_str().to_owned());
                    } else {
                        let content = read_confined_utf8(
                            self.boundary.as_path(),
                            &untracked_path,
                            MAX_PARSED_DIFF_BYTES,
                            "untracked_file_bytes",
                        )?;
                        let full_patch = format_text_patch(&untracked_path, None, Some(&content));
                        let synthetic_parsed = parse_unified_diff(&full_patch)?;
                        let synthetic_plan = build_selective_patch_with_applied(
                            &synthetic_parsed,
                            &file_selections,
                            &empty_committed,
                            true,
                        )?;
                        if !synthetic_plan.patch.is_empty() {
                            patch_parts.push(synthetic_plan.patch);
                        }
                        let selected_hunks = synthetic_plan
                            .selected_indices_by_file
                            .values()
                            .fold(0usize, |acc, set| acc.saturating_add(set.len()));
                        staged_hunk_count = staged_hunk_count.saturating_add(selected_hunks.max(1));
                        staged_files.push(untracked_path.as_str().to_owned());
                    }
                }
                Some(info) if info.kind == EntryKind::Symlink => {
                    return Err(GitToolError::workspace_escape(format!(
                        "symlink blocked while staging `{untracked_path}`"
                    )));
                }
                _ => {
                    return Err(GitToolError::PatchError {
                        message: format!("no unstaged regular file found for `{untracked_path}`"),
                    });
                }
            }
        }

        staged_files.sort();
        staged_files.dedup();
        Ok(PreparedSelectionStaging {
            patch: join_patches(&patch_parts),
            whole_paths: whole_paths_set.into_iter().collect(),
            staged_files,
            staged_hunk_count,
        })
    }

    /// Selectively stage ONLY the requested files and hunks from the current worktree diff,
    /// leaving all unrelated hunks and files untouched in the working tree!
    pub async fn stage_hunks(
        &self,
        selections: &[HunkSelection],
        cancel: CancelSignal,
    ) -> Result<StageHunksResult, GitToolError> {
        let prepared = self
            .prepare_selection_staging(selections, cancel.clone())
            .await?;
        let patch_bytes = prepared.patch.len();
        if !prepared.patch.is_empty() {
            self.stage_patch(&prepared.patch, cancel.clone()).await?;
        }
        if !prepared.whole_paths.is_empty() {
            self.stage_paths(&prepared.whole_paths, cancel).await?;
        }
        Ok(StageHunksResult {
            staged_files: prepared.staged_files,
            staged_hunk_count: prepared.staged_hunk_count,
            patch_bytes,
        })
    }

    /// Commit ONLY the explicitly selected files and hunks via an isolated temporary
    /// `GIT_INDEX_FILE`, preserving any unrelated pre-existing staged edits in `.git/index`!
    ///
    /// Fails closed before creating a commit if any selected path already has pre-existing
    /// staged edits in `.git/index`.
    pub async fn commit_selections(
        &self,
        selections: &[HunkSelection],
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        if selections.is_empty() {
            return Err(GitToolError::PatchError {
                message: "at least one hunk selection is required".to_owned(),
            });
        }
        let selected_paths: Vec<SafeRepoPath> = selections
            .iter()
            .map(|sel| sel.path.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        self.verify_paths_in_workspace(&selected_paths)?;

        let status = self
            .status(
                &StatusRequest {
                    include_untracked: true,
                    paths: selected_paths,
                },
                cancel.clone(),
            )
            .await?;
        for entry in &status.entries {
            let is_staged =
                entry.index_status != ' ' && entry.index_status != '?' && entry.index_status != '!';
            if is_staged {
                return Err(GitToolError::StagingConflict {
                    message: format!(
                        "selected file `{}` already has pre-existing staged changes in the Git index",
                        entry.path
                    ),
                });
            }
        }

        let prepared = self
            .prepare_selection_staging(selections, cancel.clone())
            .await?;
        self.commit_isolated_patch_with_paths(
            &prepared.patch,
            &prepared.whole_paths,
            request,
            cancel,
        )
        .await
    }

    /// Create a Git commit using `--file=-` (`stdin`) so commit messages can never inject flags.
    pub async fn commit(
        &self,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        validate_commit_message_bytes(&request.message)?;
        self.verify_paths_in_workspace(&request.paths)?;
        let mut args = vec!["commit".to_owned(), "--file=-".to_owned()];
        if request.allow_empty {
            args.push("--allow-empty".to_owned());
        }
        if request.amend {
            args.push("--amend".to_owned());
        }
        if request.no_verify {
            args.push("--no-verify".to_owned());
        }
        let mut extra_env = Vec::new();
        if let Some(author) = &request.author {
            author.validate()?;
            args.push(format!("--author={}", author.format_git_author()));
            extra_env.push(("GIT_COMMITTER_NAME".to_owned(), author.name.clone()));
            extra_env.push(("GIT_COMMITTER_EMAIL".to_owned(), author.email.clone()));
        }
        if !request.paths.is_empty() {
            args.push("--".to_owned());
            for path in &request.paths {
                args.push(path.as_str().to_owned());
            }
        }
        let skipped = self
            .skipped_commit_steps(request.no_verify, cancel.clone())
            .await?;
        let _ = self
            .run_write(
                args,
                Some(request.message.as_bytes().to_vec()),
                extra_env,
                cancel,
            )
            .await?
            .into_checked("git")?;

        // The commit exists now, so a late cancellation must not report it as failed.
        let oid = self.head_oid(CancelSignal::never()).await?;
        let files = self
            .committed_files("HEAD", CancelSignal::never())
            .await
            .unwrap_or_default();
        let subject = request
            .message
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_owned();

        Ok(CommitResult {
            backend: VcsKind::Git,
            oid,
            subject,
            files,
            skipped,
        })
    }

    async fn committed_files(
        &self,
        commit: &str,
        cancel: CancelSignal,
    ) -> Result<Vec<String>, GitToolError> {
        let output = self
            .run_read(
                vec![
                    "diff-tree".to_owned(),
                    "--no-commit-id".to_owned(),
                    "--name-only".to_owned(),
                    "-r".to_owned(),
                    "--root".to_owned(),
                    commit.to_owned(),
                ],
                None,
                cancel,
            )
            .await?
            .into_checked("git")?;
        Ok(output
            .stdout
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(ToOwned::to_owned)
            .collect())
    }

    /// Execute Git branch list, create, switch, or delete operations.
    pub async fn branch(
        &self,
        action: &BranchAction,
        cancel: CancelSignal,
    ) -> Result<BranchResult, GitToolError> {
        match action {
            BranchAction::List => {
                let output = self
                    .run_read(
                        vec![
                            "branch".to_owned(),
                            "--no-color".to_owned(),
                            "--format=%(HEAD)%1f%(refname:short)%1f%(objectname:short)%1f%(upstream:short)"
                                .to_owned(),
                        ],
                        None,
                        cancel,
                    )
                    .await?
                    .into_checked("git")?;
                let branches = parse_git_branches(&output.stdout);
                Ok(BranchResult {
                    backend: VcsKind::Git,
                    action: "list".to_owned(),
                    branches,
                    branch: None,
                })
            }
            BranchAction::Create { name, start_point } => {
                let mut args = vec!["branch".to_owned(), name.as_str().to_owned()];
                if let Some(start) = start_point {
                    args.push(start.as_str().to_owned());
                }
                let _ = self
                    .run_write(args, None, Vec::new(), cancel)
                    .await?
                    .into_checked("git")?;
                Ok(BranchResult {
                    backend: VcsKind::Git,
                    action: "create".to_owned(),
                    branches: Vec::new(),
                    branch: Some(name.as_str().to_owned()),
                })
            }
            BranchAction::Switch { name } => {
                let args = vec!["switch".to_owned(), name.as_str().to_owned()];
                let _ = self
                    .run_write(args, None, Vec::new(), cancel)
                    .await?
                    .into_checked("git")?;
                Ok(BranchResult {
                    backend: VcsKind::Git,
                    action: "switch".to_owned(),
                    branches: Vec::new(),
                    branch: Some(name.as_str().to_owned()),
                })
            }
            BranchAction::Delete { name, force } => {
                if *force && !self.config.allow_force_branch_delete {
                    return Err(GitToolError::unsafe_input(
                        "force",
                        "destructive force branch deletion (`-D`) is disabled by policy",
                    ));
                }
                let flag = if *force { "-D" } else { "-d" };
                let args = vec![
                    "branch".to_owned(),
                    flag.to_owned(),
                    name.as_str().to_owned(),
                ];
                let _ = self
                    .run_write(args, None, Vec::new(), cancel)
                    .await?
                    .into_checked("git")?;
                Ok(BranchResult {
                    backend: VcsKind::Git,
                    action: "delete".to_owned(),
                    branches: Vec::new(),
                    branch: Some(name.as_str().to_owned()),
                })
            }
        }
    }
}
