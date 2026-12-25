//! Native Git CLI adapter (`GitBackend`) with strict `R13` path/flag hardening,
//! `--no-optional-locks` + `-c core.fsmonitor=false` reads, confined file access,
//! private-index selective commits, and unified diff hunk staging.

mod isolated;
mod parse;

use std::{collections::BTreeSet, path::Path, sync::Arc};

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
        HunkSelection, HunkSpec, MAX_PARSED_DIFF_BYTES, build_selective_patch, format_text_patch,
        parse_unified_diff, select_file_hunks,
    },
    error::GitToolError,
    process::{CommandRunner, CommandSpec},
    safety::{
        CommitOid, SafeRepoPath, read_confined_utf8, stat_confined_entry,
        validate_commit_message_bytes,
    },
};

/// Safe Git CLI overrides applied to every read-only invocation so hostile `.git/config`
/// cannot execute fsmonitor daemons, hooks, external pagers, or network transports.
const SAFE_GIT_READ_ARGS: &[&str] = &[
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
    "maintenance.autoDetach=false",
    "-c",
    "gc.autoDetach=false",
];

/// Safe Git CLI overrides applied to every mutating invocation.
const SAFE_GIT_WRITE_ARGS: &[&str] = &[
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.untrackedCache=false",
    "-c",
    "core.pager=cat",
    "-c",
    "core.sshCommand=false",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "maintenance.autoDetach=false",
    "-c",
    "gc.autoDetach=false",
];

/// Workspace-confined Git backend powered by a hardened [`CommandRunner`].
#[derive(Debug, Clone)]
pub struct GitBackend {
    boundary: WorkspaceBoundary,
    colocated: bool,
    runner: Arc<dyn CommandRunner>,
    config: VcsExecutionConfig,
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

    /// Run a mutating `git` command pinning fsmonitor, untracked-cache, and unsafe transports off.
    async fn run_write(
        &self,
        args: Vec<String>,
        stdin: Option<Vec<u8>>,
        extra_env: Vec<(String, String)>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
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
        let output = self
            .run_read(
                vec![
                    "rev-parse".to_owned(),
                    "--verify".to_owned(),
                    "--quiet".to_owned(),
                    "HEAD".to_owned(),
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
    pub async fn read_head_file(
        &self,
        path: &SafeRepoPath,
        cancel: CancelSignal,
    ) -> Result<Option<String>, GitToolError> {
        let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        let spec = format!("HEAD:{}", path.as_str());
        let output = self
            .run_read(vec!["show".to_owned(), spec], None, cancel)
            .await?;
        if output.exit_code != 0 {
            return Ok(None);
        }
        Ok(Some(output.stdout))
    }

    /// Stage whole workspace-relative files with `git add -- <paths...>`.
    pub async fn stage_paths(
        &self,
        paths: &[SafeRepoPath],
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        if paths.is_empty() {
            return Ok(());
        }
        self.verify_paths_in_workspace(paths)?;
        let mut args = vec!["add".to_owned(), "--".to_owned()];
        for path in paths {
            args.push(path.as_str().to_owned());
        }
        let _ = self
            .run_write(args, None, Vec::new(), cancel)
            .await?
            .into_checked("git")?;
        Ok(())
    }

    /// Apply a unified patch directly to the Git index (`git apply --cached`).
    pub async fn stage_patch(
        &self,
        patch_text: &str,
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        if patch_text.trim().is_empty() {
            return Ok(());
        }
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

    /// Selectively stage ONLY the requested files and hunks from the current worktree diff,
    /// leaving all unrelated hunks and files untouched in the working tree!
    pub async fn stage_hunks(
        &self,
        selections: &[HunkSelection],
        cancel: CancelSignal,
    ) -> Result<StageHunksResult, GitToolError> {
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
                    cancel.clone(),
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
        let mut untracked_whole_paths = Vec::new();
        let mut synthetic_patches = Vec::new();
        let mut staged_files = Vec::new();
        let mut staged_hunk_count = 0usize;

        for selection in selections {
            if let Some(file_diff) = parsed.file(selection.path.as_str()) {
                let selected_count = match &selection.hunks {
                    HunkSpec::All => file_diff.hunks.len().max(1),
                    spec => select_file_hunks(file_diff, spec)?.len(),
                };
                staged_hunk_count = staged_hunk_count.saturating_add(selected_count);
                staged_files.push(selection.path.as_str().to_owned());
                tracked_selections.push(selection.clone());
                continue;
            }
            if !untracked_paths.contains(selection.path.as_str()) {
                return Err(GitToolError::PatchError {
                    message: format!("no unstaged changes found for `{}`", selection.path),
                });
            }
            let entry = stat_confined_entry(self.boundary.as_path(), &selection.path)?;
            match entry {
                Some(info) if info.kind == EntryKind::File => match &selection.hunks {
                    HunkSpec::All => {
                        untracked_whole_paths.push(selection.path.clone());
                        staged_files.push(selection.path.as_str().to_owned());
                        staged_hunk_count = staged_hunk_count.saturating_add(1);
                    }
                    other_spec => {
                        let content = read_confined_utf8(
                            self.boundary.as_path(),
                            &selection.path,
                            MAX_PARSED_DIFF_BYTES,
                            "untracked_file_bytes",
                        )?;
                        let full_patch = format_text_patch(&selection.path, None, Some(&content));
                        let synthetic_parsed = parse_unified_diff(&full_patch)?;
                        let synthetic_file = synthetic_parsed
                            .file(selection.path.as_str())
                            .ok_or_else(|| GitToolError::PatchError {
                                message: format!(
                                    "failed constructing synthetic diff for `{}`",
                                    selection.path
                                ),
                            })?;
                        let chosen = select_file_hunks(synthetic_file, other_spec)?;
                        let synthetic_slice = build_selective_patch(
                            &synthetic_parsed,
                            &[HunkSelection {
                                path: selection.path.clone(),
                                hunks: other_spec.clone(),
                            }],
                        )?;
                        synthetic_patches.push(synthetic_slice);
                        staged_files.push(selection.path.as_str().to_owned());
                        staged_hunk_count = staged_hunk_count.saturating_add(chosen.len().max(1));
                    }
                },
                Some(info) if info.kind == EntryKind::Symlink => {
                    return Err(GitToolError::workspace_escape(format!(
                        "symlink blocked while staging `{}`",
                        selection.path
                    )));
                }
                _ => {
                    return Err(GitToolError::PatchError {
                        message: format!("no unstaged regular file found for `{}`", selection.path),
                    });
                }
            }
        }

        let mut total_patch_bytes = 0usize;
        if !tracked_selections.is_empty() {
            let patch = build_selective_patch(&parsed, &tracked_selections)?;
            total_patch_bytes = total_patch_bytes.saturating_add(patch.len());
            self.stage_patch(&patch, cancel.clone()).await?;
        }
        for synthetic in &synthetic_patches {
            total_patch_bytes = total_patch_bytes.saturating_add(synthetic.len());
            self.stage_patch(synthetic, cancel.clone()).await?;
        }
        if !untracked_whole_paths.is_empty() {
            self.stage_paths(&untracked_whole_paths, cancel).await?;
        }

        staged_files.sort();
        staged_files.dedup();
        Ok(StageHunksResult {
            staged_files,
            staged_hunk_count,
            patch_bytes: total_patch_bytes,
        })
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
        let _ = self
            .run_write(
                args,
                Some(request.message.as_bytes().to_vec()),
                extra_env,
                cancel.clone(),
            )
            .await?
            .into_checked("git")?;

        let oid = self.head_oid(cancel.clone()).await?;
        let files = self
            .committed_files_for_head(cancel)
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
        })
    }

    async fn committed_files_for_head(
        &self,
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
                    "HEAD".to_owned(),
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
