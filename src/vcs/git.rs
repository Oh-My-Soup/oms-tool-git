//! Native Git CLI adapter (`GitBackend`) with strict `R13` path/flag hardening,
//! `--no-optional-locks` reads, private-index selective commits, and unified diff hunk staging.

use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use oms_platform_fs_safe::WorkspaceBoundary;
use oms_sdk::CancelSignal;

use super::{
    BranchAction, BranchInfo, BranchResult, CommitRequest, CommitResult, DiffRequest, DiffResult,
    LogEntry, LogRequest, StageHunksResult, StatusEntry, StatusReport, StatusRequest,
    StatusSummary, VcsExecutionConfig, VcsKind,
};
use crate::{
    diff::{HunkSelection, HunkSpec, build_selective_patch, format_text_patch, parse_unified_diff},
    error::{GitToolError, scrub_secrets},
    process::{CommandRunner, CommandSpec},
    safety::{CommitOid, SafeRepoPath, validate_commit_message_bytes},
};

static TEMP_INDEX_COUNTER: AtomicU64 = AtomicU64::new(1);

const RECORD_SEPARATOR: char = '\x1e';
const UNIT_SEPARATOR: char = '\x1f';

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

    /// Run a read-only `git` command with `--no-optional-locks`.
    async fn run_read(
        &self,
        args: Vec<String>,
        max_bytes: Option<usize>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
        let mut full_args = Vec::with_capacity(args.len().saturating_add(1));
        full_args.push("--no-optional-locks".to_owned());
        full_args.extend(args);
        let spec = CommandSpec::new("git", self.boundary.as_path().to_path_buf(), full_args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(max_bytes.unwrap_or(self.config.max_capture_bytes));
        self.runner.run(spec, cancel).await
    }

    /// Run a mutating `git` command pinning fsmonitor and untracked-cache off.
    async fn run_write(
        &self,
        args: Vec<String>,
        stdin: Option<Vec<u8>>,
        extra_env: Vec<(String, String)>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
        let mut full_args = Vec::with_capacity(args.len().saturating_add(4));
        full_args.push("-c".to_owned());
        full_args.push("core.fsmonitor=false".to_owned());
        full_args.push("-c".to_owned());
        full_args.push("core.untrackedCache=false".to_owned());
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

    /// Generate a unified Git diff (`--no-ext-diff --no-textconv --no-color`).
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
        if !request.paths.is_empty() {
            args.push("--".to_owned());
            for path in &request.paths {
                args.push(path.as_str().to_owned());
            }
        }
        let output = self
            .run_read(args, request.max_bytes, cancel)
            .await?
            .into_checked("git")?;

        Ok(DiffResult {
            raw_diff: scrub_secrets(&output.stdout),
            truncated: output.stdout_truncated,
            parsed: None,
        })
    }

    /// Query commit log entries using unambiguous ASCII record/unit separators.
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
        if let Some(path) = &request.path {
            args.push("--".to_owned());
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

        let mut tracked_selections = Vec::new();
        let mut untracked_whole_paths = Vec::new();
        let mut synthetic_patches = Vec::new();
        let mut staged_files = Vec::new();
        let mut staged_hunk_count = 0usize;

        for selection in selections {
            if let Some(file_diff) = parsed.file(selection.path.as_str()) {
                let selected_count = match &selection.hunks {
                    HunkSpec::All => file_diff.hunks.len().max(1),
                    spec => crate::diff::select_file_hunks(file_diff, spec)?.len(),
                };
                staged_hunk_count = staged_hunk_count.saturating_add(selected_count);
                staged_files.push(selection.path.as_str().to_owned());
                tracked_selections.push(selection.clone());
                continue;
            }
            // If not in tracked diff, check whether it's an untracked file inside workspace.
            let contained = self.boundary.resolve(Path::new(selection.path.as_str()))?;
            if contained.absolute.is_file() {
                match &selection.hunks {
                    HunkSpec::All => {
                        untracked_whole_paths.push(selection.path.clone());
                        staged_files.push(selection.path.as_str().to_owned());
                        staged_hunk_count = staged_hunk_count.saturating_add(1);
                    }
                    other_spec => {
                        let content = std::fs::read_to_string(&contained.absolute)
                            .map_err(|error| GitToolError::io("reading untracked file", &error))?;
                        let full_patch = format_text_patch(&selection.path, None, Some(&content));
                        let synthetic_parsed = parse_unified_diff(&full_patch)?;
                        let synthetic_slice = build_selective_patch(
                            &synthetic_parsed,
                            &[HunkSelection {
                                path: selection.path.clone(),
                                hunks: other_spec.clone(),
                            }],
                        )?;
                        synthetic_patches.push(synthetic_slice);
                        staged_files.push(selection.path.as_str().to_owned());
                        staged_hunk_count = staged_hunk_count.saturating_add(1);
                    }
                }
            } else {
                return Err(GitToolError::PatchError {
                    message: format!("no unstaged changes found for `{}`", selection.path),
                });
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

    /// Commit ONLY `patch_text` on top of `HEAD` using an isolated temporary `GIT_INDEX_FILE`.
    ///
    /// Preserves any unrelated staged or unstaged developer changes in the shared index and
    /// working tree without sweeping them into the agent's commit!
    pub async fn commit_isolated_patch(
        &self,
        patch_text: &str,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        validate_commit_message_bytes(&request.message)?;
        if patch_text.trim().is_empty() && !request.allow_empty {
            return Err(GitToolError::PatchError {
                message: "isolated selective patch is empty; nothing to commit".to_owned(),
            });
        }
        let git_dir_out = self
            .run_read(
                vec!["rev-parse".to_owned(), "--git-dir".to_owned()],
                None,
                cancel.clone(),
            )
            .await?
            .into_checked("git")?;
        let raw_git_dir = git_dir_out.stdout.trim();
        let git_dir_path = if Path::new(raw_git_dir).is_absolute() {
            Path::new(raw_git_dir).to_path_buf()
        } else {
            self.boundary.as_path().join(raw_git_dir)
        };

        let seq = TEMP_INDEX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_index =
            git_dir_path.join(format!("oms-selective-{}-{seq}.index", std::process::id()));
        let temp_index_str = temp_index.to_string_lossy().into_owned();
        let index_env = vec![("GIT_INDEX_FILE".to_owned(), temp_index_str)];

        let commit_res = async {
            if let Some(head) = self.head_oid(cancel.clone()).await? {
                let _ = self
                    .run_write(
                        vec!["read-tree".to_owned(), head.as_str().to_owned()],
                        None,
                        index_env.clone(),
                        cancel.clone(),
                    )
                    .await?
                    .into_checked("git")?;
            }
            if !patch_text.trim().is_empty() {
                let _ = self
                    .run_write(
                        vec![
                            "apply".to_owned(),
                            "--cached".to_owned(),
                            "--whitespace=nowarn".to_owned(),
                            "-".to_owned(),
                        ],
                        Some(patch_text.as_bytes().to_vec()),
                        index_env.clone(),
                        cancel.clone(),
                    )
                    .await?
                    .into_checked("git")?;
            }

            let mut commit_args = vec!["commit".to_owned(), "--file=-".to_owned()];
            if request.allow_empty {
                commit_args.push("--allow-empty".to_owned());
            }
            if request.amend {
                commit_args.push("--amend".to_owned());
            }
            if request.no_verify {
                commit_args.push("--no-verify".to_owned());
            }
            let mut commit_env = index_env.clone();
            if let Some(author) = &request.author {
                author.validate()?;
                commit_args.push(format!("--author={}", author.format_git_author()));
                commit_env.push(("GIT_COMMITTER_NAME".to_owned(), author.name.clone()));
                commit_env.push(("GIT_COMMITTER_EMAIL".to_owned(), author.email.clone()));
            }
            let _ = self
                .run_write(
                    commit_args,
                    Some(request.message.as_bytes().to_vec()),
                    commit_env,
                    cancel.clone(),
                )
                .await?
                .into_checked("git")?;

            // Reconcile the shared index for committed patches where it cleanly applies
            // so `git status` reflects the newly committed hunks without touching other files.
            if !patch_text.trim().is_empty() {
                let _reconcile = self
                    .run_write(
                        vec![
                            "apply".to_owned(),
                            "--cached".to_owned(),
                            "--whitespace=nowarn".to_owned(),
                            "-".to_owned(),
                        ],
                        Some(patch_text.as_bytes().to_vec()),
                        Vec::new(),
                        cancel.clone(),
                    )
                    .await;
            }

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
        .await;

        let _cleanup = std::fs::remove_file(&temp_index);
        commit_res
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

/// Parse `git status --porcelain=v1 -z -b` output into branch, upstream, entries, and summary.
pub fn parse_git_status_porcelain_z(
    raw: &str,
) -> (
    Option<String>,
    Option<String>,
    Vec<StatusEntry>,
    StatusSummary,
) {
    let mut branch = None;
    let mut upstream = None;
    let mut entries = Vec::new();
    let mut summary = StatusSummary::default();

    let records: Vec<&str> = raw.split('\0').collect();
    let mut idx = 0usize;
    while let Some(record) = records.get(idx).copied() {
        idx = idx.saturating_add(1);
        if record.is_empty() {
            continue;
        }
        if let Some(header) = record.strip_prefix("## ") {
            let (parsed_branch, parsed_upstream) = parse_porcelain_branch_header(header);
            branch = parsed_branch;
            upstream = parsed_upstream;
            continue;
        }
        let mut chars = record.chars();
        let Some(index_status) = chars.next() else {
            continue;
        };
        let Some(worktree_status) = chars.next() else {
            continue;
        };
        // Skip the single space separator after the 2-char XY status code.
        let _space = chars.next();
        let path_part = chars.as_str();
        if path_part.is_empty() {
            continue;
        }

        let original_path =
            if matches!(index_status, 'R' | 'C') || matches!(worktree_status, 'R' | 'C') {
                let orig = records.get(idx).copied().filter(|val| !val.is_empty());
                if orig.is_some() {
                    idx = idx.saturating_add(1);
                }
                orig.map(ToOwned::to_owned)
            } else {
                None
            };

        let conflicted = is_conflict_pair(index_status, worktree_status);
        if conflicted {
            summary.conflicted = summary.conflicted.saturating_add(1);
        } else if index_status == '?' && worktree_status == '?' {
            summary.untracked = summary.untracked.saturating_add(1);
        } else {
            if index_status != ' ' && index_status != '!' {
                summary.staged = summary.staged.saturating_add(1);
            }
            if worktree_status != ' ' && worktree_status != '!' {
                summary.unstaged = summary.unstaged.saturating_add(1);
            }
        }

        entries.push(StatusEntry {
            path: path_part.to_owned(),
            original_path,
            index_status,
            worktree_status,
            conflicted,
        });
    }

    (branch, upstream, entries, summary)
}

fn parse_porcelain_branch_header(header: &str) -> (Option<String>, Option<String>) {
    if let Some(unborn) = header.strip_prefix("No commits yet on ") {
        return (Some(unborn.trim().to_owned()), None);
    }
    if let Some(initial) = header.strip_prefix("Initial commit on ") {
        return (Some(initial.trim().to_owned()), None);
    }
    if header.starts_with("HEAD (no branch)") {
        return (None, None);
    }
    let without_ahead = header.split(" [").next().unwrap_or(header);
    if let Some((local, remote)) = without_ahead.split_once("...") {
        return (
            Some(local.trim().to_owned()),
            Some(remote.trim().to_owned()),
        );
    }
    (Some(without_ahead.trim().to_owned()), None)
}

const fn is_conflict_pair(index_status: char, worktree_status: char) -> bool {
    matches!(
        (index_status, worktree_status),
        ('D' | 'U', 'D') | ('A' | 'D' | 'U', 'U') | ('U' | 'A', 'A')
    )
}

/// Parse structured `git log --format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e` output.
pub fn parse_git_log(raw: &str) -> Result<Vec<LogEntry>, GitToolError> {
    let mut entries = Vec::new();
    for record in raw.split(RECORD_SEPARATOR) {
        let trimmed = record.trim_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split(UNIT_SEPARATOR);
        let Some(oid_raw) = fields.next() else {
            continue;
        };
        let short_oid = fields.next().unwrap_or_default().trim().to_owned();
        let author_name = scrub_secrets(fields.next().unwrap_or_default().trim());
        let date = fields.next().unwrap_or_default().trim().to_owned();
        let subject = scrub_secrets(fields.next().unwrap_or_default().trim());
        let oid = CommitOid::parse(oid_raw)?;
        entries.push(LogEntry {
            oid,
            short_oid,
            author_name,
            date,
            subject,
        });
    }
    Ok(entries)
}

/// Parse structured `git branch --format=%(HEAD)%x1f%(refname:short)%x1f%(objectname:short)%x1f%(upstream:short)` output.
pub fn parse_git_branches(raw: &str) -> Vec<BranchInfo> {
    let mut branches = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split(UNIT_SEPARATOR);
        let head_marker = fields.next().unwrap_or_default().trim();
        let name = fields.next().unwrap_or_default().trim();
        if name.is_empty() {
            continue;
        }
        let target_raw = fields.next().unwrap_or_default().trim();
        let upstream_raw = fields.next().unwrap_or_default().trim();
        branches.push(BranchInfo {
            name: name.to_owned(),
            current: head_marker == "*",
            target_oid: (!target_raw.is_empty()).then(|| target_raw.to_owned()),
            upstream: (!upstream_raw.is_empty()).then(|| upstream_raw.to_owned()),
        });
    }
    branches
}
