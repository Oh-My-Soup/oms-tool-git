//! [`GitTool`] implementing [`oms_sdk::Tool`] for workspace-confined Git and Jujutsu operations.
//!
//! Exposes 8 structured operations: `status`, `diff`, `log`, `stage_hunks`, `commit`,
//! `multi_commit`, `changelog`, and `branch`.

mod redact;
mod schema;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, CapabilitySpec, ConflictFootprint, ContentBlock, MountMode, SchedulingClass,
    SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::{EntryKind, WorkspaceBoundary};
use oms_sdk::{CancelSignal, SdkError, Tool, ToolExecutionContext};
use serde::Serialize;
use serde_json::{Value, json};

use self::{
    redact::{
        sanitize_agent_plan, sanitize_branch_result, sanitize_changelog_report,
        sanitize_commit_result, sanitize_diff_result, sanitize_lint_report, sanitize_log_entries,
        sanitize_multi_commit_result, sanitize_multi_commit_split, sanitize_stage_hunks_result,
        sanitize_status_report, scrub_json_strings,
    },
    schema::{
        BranchOpKind, GitToolInput, build_capabilities, build_footprint, git_tool_input_schema,
        parse_safe_paths, resolve_commit_message,
    },
};
use crate::{
    changelog::{
        CHANGELOG_FILENAME, ChangelogUpdate, MAX_CHANGELOG_BYTES, apply_changelog_update,
        detect_changelog_boundaries,
    },
    conventional::{
        CommitLintPolicy, MultiCommitSplit, execute_multi_commit, lint_commit_message_with_policy,
        preflight_multi_commit_split,
    },
    error::{GitToolError, scrub_secrets, truncate_utf8_bytes},
    journal::{AgentSelectivePlan, ChangeJournal, MAX_JOURNAL_SNAPSHOT_BYTES},
    process::{
        CommandRunner, DEFAULT_COMMAND_TIMEOUT, DEFAULT_MAX_CAPTURE_BYTES, TokioCommandRunner,
    },
    safety::{
        AgentId, BranchName, RevisionSpec, SafeRepoPath, read_confined_bytes, read_confined_utf8,
        resolve_workspace_subdir, stat_confined_entry, write_confined_atomic,
    },
    vcs::{
        BranchAction, CommitRequest, DEFAULT_LOG_LIMIT, DiffRequest, LogRequest, StatusRequest,
        VcsBackend, VcsExecutionConfig, VcsPreference,
    },
};

/// Canonical OMS tool identifier advertised by [`GitTool`].
pub const GIT_TOOL_ID: &str = "git";

/// Workspace root resource handle referenced in descriptors and conflict footprints.
pub const WORKSPACE_ROOT_HANDLE: &str = "workspace-root";

/// Program handle for Git subprocess capability declarations.
pub const GIT_PROGRAM_HANDLE: &str = "git";

/// Program handle for Jujutsu subprocess capability declarations.
pub const JJ_PROGRAM_HANDLE: &str = "jj";

/// Default maximum formatted text output bytes returned to the model (`CS-37`).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 128 * 1024;

/// Hard maximum formatted text output bytes returned to the model (`CS-37`).
pub const HARD_MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// Exclusive lock key acquired on mutating VCS operations to serialize index/HEAD mutations.
pub const VCS_INDEX_LOCK_KEY: &str = "vcs-index";

/// Configuration for [`GitTool`].
#[derive(Debug, Clone)]
pub struct GitToolConfig {
    /// Absolute workspace root directory confining every VCS operation (`R13`).
    pub workspace_dir: PathBuf,
    /// Backend preference when `.jj` and `.git` are colocated at the same root.
    pub backend_preference: VcsPreference,
    /// Maximum text bytes returned in `ToolOutput` content blocks (`CS-37`).
    pub max_output_bytes: usize,
    /// Per-command execution deadline (`CS-37`).
    pub command_timeout: Duration,
    /// Maximum bytes captured from subprocess stdout/stderr (`CS-37`).
    pub max_capture_bytes: usize,
    /// Enforce RFC-0002 `CS-60` Conventional Commit linting on `commit` and `multi_commit`.
    pub strict_cs60: bool,
    /// Permit destructive force branch deletion (`git branch -D`). Defaults to `false`.
    pub allow_force_branch_delete: bool,
    /// Optional shared [`ChangeJournal`] enabling per-agent selective staging and commits.
    pub journal: Option<Arc<ChangeJournal>>,
}

impl GitToolConfig {
    /// Create a [`GitToolConfig`] scoped to `workspace_dir` with secure RFC-0001/RFC-0002 defaults.
    pub fn new(workspace_dir: impl Into<PathBuf>) -> Self {
        Self {
            workspace_dir: workspace_dir.into(),
            backend_preference: VcsPreference::Auto,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            command_timeout: DEFAULT_COMMAND_TIMEOUT,
            max_capture_bytes: DEFAULT_MAX_CAPTURE_BYTES,
            strict_cs60: true,
            allow_force_branch_delete: false,
            journal: None,
        }
    }

    /// Attach a shared [`ChangeJournal`] for per-agent attribution and selective commits.
    pub fn with_journal(mut self, journal: Arc<ChangeJournal>) -> Self {
        self.journal = Some(journal);
        self
    }

    /// Configure backend preference for colocated `.jj` + `.git` repositories.
    pub const fn with_backend_preference(mut self, preference: VcsPreference) -> Self {
        self.backend_preference = preference;
        self
    }

    /// Enable or disable strict `CS-60` commit message validation.
    pub const fn with_strict_cs60(mut self, enabled: bool) -> Self {
        self.strict_cs60 = enabled;
        self
    }

    /// Enable or disable destructive force branch deletion (`-D`).
    pub const fn with_allow_force_branch_delete(mut self, enabled: bool) -> Self {
        self.allow_force_branch_delete = enabled;
        self
    }
}

/// Slot 3 native Git + Jujutsu VCS tool (`oms_sdk::Tool`).
#[derive(Debug, Clone)]
pub struct GitTool {
    config: GitToolConfig,
    boundary: WorkspaceBoundary,
    runner: Arc<dyn CommandRunner>,
}

impl GitTool {
    /// Construct a [`GitTool`] using the production [`TokioCommandRunner`].
    pub fn new(config: GitToolConfig) -> Result<Self, GitToolError> {
        Self::with_runner(config, Arc::new(TokioCommandRunner))
    }

    /// Construct a [`GitTool`] with a custom [`CommandRunner`] (for deterministic offline tests).
    pub fn with_runner(
        config: GitToolConfig,
        runner: Arc<dyn CommandRunner>,
    ) -> Result<Self, GitToolError> {
        let boundary = WorkspaceBoundary::new(&config.workspace_dir)?;
        Ok(Self {
            config,
            boundary,
            runner,
        })
    }

    /// Borrow the configured [`WorkspaceBoundary`].
    pub fn boundary(&self) -> &WorkspaceBoundary {
        &self.boundary
    }

    /// Borrow the tool's [`GitToolConfig`].
    pub fn config(&self) -> &GitToolConfig {
        &self.config
    }

    fn open_backend(&self, working_subdir: Option<&str>) -> Result<VcsBackend, GitToolError> {
        let start_dir = resolve_workspace_subdir(&self.boundary, working_subdir)?;
        VcsBackend::detect_with_runner(
            self.boundary.as_path(),
            &start_dir,
            self.config.backend_preference,
            Arc::clone(&self.runner),
            VcsExecutionConfig {
                timeout: self.config.command_timeout,
                max_capture_bytes: self.config.max_capture_bytes,
                allow_force_branch_delete: self.config.allow_force_branch_delete,
            },
        )
    }

    fn lint_policy(&self) -> CommitLintPolicy {
        CommitLintPolicy {
            strict_cs60_header: self.config.strict_cs60,
            ..CommitLintPolicy::default()
        }
    }

    fn capped_text(&self, text: &str) -> String {
        let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
        let scrubbed = scrub_secrets(text);
        if scrubbed.len() <= cap {
            return scrubbed;
        }
        let truncated = truncate_utf8_bytes(&scrubbed, cap);
        format!("{truncated}\n[output truncated at {cap} bytes]")
    }

    async fn execute_inner(
        &self,
        input: GitToolInput,
        ctx: &ToolExecutionContext,
    ) -> Result<ToolOutput, GitToolError> {
        let cancel = ctx.cancel.clone();
        match input {
            GitToolInput::Status {
                working_subdir,
                include_untracked,
                paths,
            } => {
                let _emit = ctx.progress.emit("inspecting VCS status", None, None).await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                let report = backend
                    .status(
                        &StatusRequest {
                            include_untracked: include_untracked.unwrap_or(true),
                            paths: parse_safe_paths(paths)?,
                        },
                        cancel,
                    )
                    .await?;
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_report = sanitize_status_report(report, cap);
                let text = format!(
                    "backend: {} | branch: {} | staged: {} unstaged: {} untracked: {} conflicted: {}",
                    sanitized_report.backend.as_str(),
                    sanitized_report.branch.as_deref().unwrap_or("(detached)"),
                    sanitized_report.summary.staged,
                    sanitized_report.summary.unstaged,
                    sanitized_report.summary.untracked,
                    sanitized_report.summary.conflicted
                );
                structured_output(self.capped_text(&text), &sanitized_report)
            }

            GitToolInput::Diff {
                working_subdir,
                staged,
                base,
                head,
                paths,
                context_lines,
                parse_hunks,
                max_bytes,
            } => {
                let _emit = ctx.progress.emit("computing VCS diff", None, None).await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                let request = DiffRequest {
                    staged: staged.unwrap_or(false),
                    base: base.as_deref().map(RevisionSpec::parse).transpose()?,
                    head: head.as_deref().map(RevisionSpec::parse).transpose()?,
                    paths: parse_safe_paths(paths)?,
                    context_lines,
                    max_bytes,
                };
                let diff = backend
                    .diff(&request, parse_hunks.unwrap_or(true), cancel)
                    .await?;
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized = sanitize_diff_result(diff, cap);
                let text = if sanitized.raw_diff.is_empty() {
                    "(no diff)".to_owned()
                } else {
                    sanitized.raw_diff.clone()
                };
                structured_output(text, &sanitized)
            }

            GitToolInput::Log {
                working_subdir,
                limit,
                rev,
                base,
                path,
            } => {
                let _emit = ctx.progress.emit("reading VCS log", None, None).await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                let entries = backend
                    .log(
                        &LogRequest {
                            limit: limit.unwrap_or(DEFAULT_LOG_LIMIT),
                            rev: rev.as_deref().map(RevisionSpec::parse).transpose()?,
                            base: base.as_deref().map(RevisionSpec::parse).transpose()?,
                            path: path.as_deref().map(SafeRepoPath::parse).transpose()?,
                        },
                        cancel,
                    )
                    .await?;
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_entries = sanitize_log_entries(entries, cap);
                let text = if sanitized_entries.is_empty() {
                    "(no commits)".to_owned()
                } else {
                    sanitized_entries
                        .iter()
                        .map(|entry| format!("{} {}", entry.short_oid, entry.subject))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                structured_output(self.capped_text(&text), &sanitized_entries)
            }

            GitToolInput::StageHunks {
                working_subdir,
                selections,
                agent_id,
                include_subagents,
                fail_on_entangled,
            } => {
                if agent_id.is_some() && !selections.is_empty() {
                    return Err(GitToolError::unsafe_input(
                        "selections",
                        "`selections` and `agent_id` are mutually exclusive; provide either explicit hunk selections or an `agent_id` scope",
                    ));
                }
                let _emit = ctx
                    .progress
                    .emit("staging selected hunks", None, None)
                    .await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                if let Some(raw_agent) = agent_id {
                    let agent = AgentId::new(raw_agent)?;
                    let plan = self
                        .build_agent_plan(
                            &backend,
                            &agent,
                            include_subagents.unwrap_or(true),
                            fail_on_entangled.unwrap_or(true),
                            cancel.clone(),
                        )
                        .await?;
                    if !plan.combined_patch.is_empty() {
                        backend.stage_patch(&plan.combined_patch, cancel).await?;
                    }
                    let text = format!(
                        "staged {} file(s) for agent `{}` (skipped {} unrelated file(s), {} entangled)",
                        plan.staged_paths.len(),
                        agent,
                        plan.untouched_other_paths.len(),
                        plan.entangled_paths.len()
                    );
                    let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                    let sanitized_plan = sanitize_agent_plan(plan, cap);
                    return structured_output(self.capped_text(&text), &sanitized_plan);
                }
                let staged = backend.stage_hunks(&selections, cancel).await?;
                let text = format!(
                    "staged {} hunk(s) across {} file(s)",
                    staged.staged_hunk_count,
                    staged.staged_files.len()
                );
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_staged = sanitize_stage_hunks_result(staged, cap);
                structured_output(self.capped_text(&text), &sanitized_staged)
            }

            GitToolInput::Commit {
                working_subdir,
                message,
                commit_type,
                scope,
                summary,
                body,
                footers,
                selections,
                agent_id,
                include_subagents,
                fail_on_entangled,
                allow_empty,
                amend,
                no_verify,
                author,
            } => {
                if agent_id.is_some() && !selections.is_empty() {
                    return Err(GitToolError::unsafe_input(
                        "selections",
                        "`selections` and `agent_id` are mutually exclusive; provide either explicit hunk selections or an `agent_id` scope",
                    ));
                }
                let _emit = ctx.progress.emit("creating VCS commit", None, None).await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                let rendered_message =
                    resolve_commit_message(message, commit_type, scope, summary, body, footers)?;
                let lint_report =
                    lint_commit_message_with_policy(&rendered_message, self.lint_policy(), &[]);
                if self.config.strict_cs60 {
                    let _checked = lint_report.clone().into_result()?;
                }
                if let Some(auth) = &author {
                    auth.validate()?;
                }

                let commit_request = CommitRequest {
                    message: rendered_message,
                    author,
                    allow_empty: allow_empty.unwrap_or(false),
                    amend: amend.unwrap_or(false),
                    no_verify: no_verify.unwrap_or(false),
                    paths: Vec::new(),
                };
                let commit_result = if let Some(raw_agent) = agent_id {
                    let agent = AgentId::new(raw_agent)?;
                    let plan = self
                        .build_agent_plan(
                            &backend,
                            &agent,
                            include_subagents.unwrap_or(true),
                            fail_on_entangled.unwrap_or(true),
                            cancel.clone(),
                        )
                        .await?;
                    backend
                        .commit_isolated_patch(&plan.combined_patch, &commit_request, cancel)
                        .await?
                } else if !selections.is_empty() {
                    backend
                        .commit_selections(&selections, &commit_request, cancel)
                        .await?
                } else {
                    backend.commit(&commit_request, cancel).await?
                };

                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_commit = sanitize_commit_result(commit_result, cap);
                let sanitized_lint = sanitize_lint_report(lint_report, cap);
                let mut details = json!({
                    "commit": sanitized_commit,
                    "lint": sanitized_lint,
                });
                scrub_json_strings(&mut details);
                let oid_str = sanitized_commit
                    .oid
                    .as_ref()
                    .map_or("(unknown)", |oid| oid.short());
                let mut text = format!("committed {oid_str}: {}", sanitized_commit.subject);
                for step in &sanitized_commit.skipped {
                    text.push('\n');
                    text.push_str(step);
                }
                Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: self.capped_text(&text),
                    }],
                    details_json: details,
                    is_error: false,
                    artifacts: Vec::new(),
                })
            }

            GitToolInput::MultiCommit {
                working_subdir,
                plan,
                auto_plan,
                scope_hint,
                dry_run,
                author,
                no_verify,
            } => {
                let _emit = ctx
                    .progress
                    .emit("planning/executing multi-commit split", None, None)
                    .await;
                if let Some(auth) = &author {
                    auth.validate()?;
                }
                let backend = self.open_backend(working_subdir.as_deref())?;
                let split = if let Some(explicit_plan) = plan {
                    explicit_plan
                } else if auto_plan.unwrap_or(false) {
                    let diff = backend
                        .diff(&DiffRequest::default(), true, cancel.clone())
                        .await?;
                    let parsed = diff.parsed.ok_or_else(|| GitToolError::InvalidCommitPlan {
                        message: "diff could not be parsed for auto multi-commit planning"
                            .to_owned(),
                    })?;
                    MultiCommitSplit::plan_from_diff(&parsed, scope_hint.as_deref())?
                } else {
                    return Err(GitToolError::InvalidCommitPlan {
                        message: "either `plan` or `auto_plan: true` must be provided".to_owned(),
                    });
                };

                if dry_run.unwrap_or(false) {
                    let preflight =
                        preflight_multi_commit_split(&backend, &split, self.lint_policy(), cancel)
                            .await?;
                    let text = format!(
                        "validated multi-commit plan ({} commits, dry_run=true)",
                        preflight.execution_order.len()
                    );
                    let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                    let (sanitized_plan, plan_truncated) = sanitize_multi_commit_split(split, cap);
                    let mut details = json!({
                        "dry_run": true,
                        "execution_order": preflight.execution_order,
                        "plan": sanitized_plan,
                        "truncated": plan_truncated,
                    });
                    scrub_json_strings(&mut details);
                    return Ok(ToolOutput {
                        content_blocks: vec![ContentBlock::Text {
                            text: self.capped_text(&text),
                        }],
                        details_json: details,
                        is_error: false,
                        artifacts: Vec::new(),
                    });
                }

                let result = execute_multi_commit(
                    &backend,
                    &split,
                    self.lint_policy(),
                    author.as_ref(),
                    no_verify.unwrap_or(false),
                    cancel,
                )
                .await?;
                let mut text = format!("created {} split commit(s)", result.commits.len());
                // The same steps are left out of every commit of the split.
                for step in result
                    .commits
                    .iter()
                    .take(1)
                    .flat_map(|commit| &commit.skipped)
                {
                    text.push('\n');
                    text.push_str(step);
                }
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_result = sanitize_multi_commit_result(result, cap);
                structured_output(self.capped_text(&text), &sanitized_result)
            }

            GitToolInput::Changelog {
                working_subdir,
                path,
                entries,
                deletions,
                dry_run,
                stage,
            } => {
                let _emit = ctx.progress.emit("updating CHANGELOG.md", None, None).await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                let target_path = if let Some(raw_path) = path {
                    SafeRepoPath::parse(raw_path)?
                } else {
                    let status = backend
                        .status(&StatusRequest::default(), cancel.clone())
                        .await?;
                    let changed_paths: Vec<SafeRepoPath> = status
                        .entries
                        .iter()
                        .filter_map(|entry| SafeRepoPath::parse(&entry.path).ok())
                        .collect();
                    let boundaries =
                        detect_changelog_boundaries(backend.boundary(), &changed_paths)?;
                    if let Some(item) = boundaries.first() {
                        item.changelog_path.clone()
                    } else {
                        SafeRepoPath::parse(CHANGELOG_FILENAME)?
                    }
                };
                let current_content = read_confined_utf8(
                    backend.boundary().as_path(),
                    &target_path,
                    MAX_CHANGELOG_BYTES,
                    "changelog_bytes",
                )?;
                let update = ChangelogUpdate {
                    additions: entries,
                    deletions,
                };
                let report = apply_changelog_update(&current_content, &target_path, &update)?;
                if !dry_run.unwrap_or(false) && report.changed {
                    write_confined_atomic(
                        backend.boundary().as_path(),
                        &target_path,
                        report.rendered.as_bytes(),
                        false,
                    )?;
                    if stage.unwrap_or(false) {
                        backend
                            .stage_paths(std::slice::from_ref(&target_path), cancel)
                            .await?;
                    }
                }
                let text = format!(
                    "{}: +{} -{} entry change(s) (changed={}, dry_run={})",
                    report.path,
                    report.added_count,
                    report.removed_count,
                    report.changed,
                    dry_run.unwrap_or(false)
                );
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_report = sanitize_changelog_report(report, cap);
                structured_output(self.capped_text(&text), &sanitized_report)
            }

            GitToolInput::Branch {
                working_subdir,
                action,
                name,
                start_point,
                force,
            } => {
                let _emit = ctx
                    .progress
                    .emit("executing VCS branch op", None, None)
                    .await;
                let backend = self.open_backend(working_subdir.as_deref())?;
                let branch_action = match action {
                    BranchOpKind::List => BranchAction::List,
                    BranchOpKind::Create => {
                        let raw_name = name.ok_or_else(|| {
                            GitToolError::unsafe_input("name", "branch `create` requires `name`")
                        })?;
                        BranchAction::Create {
                            name: BranchName::parse(raw_name)?,
                            start_point: start_point
                                .as_deref()
                                .map(RevisionSpec::parse)
                                .transpose()?,
                        }
                    }
                    BranchOpKind::Switch => {
                        let raw_name = name.ok_or_else(|| {
                            GitToolError::unsafe_input("name", "branch `switch` requires `name`")
                        })?;
                        BranchAction::Switch {
                            name: BranchName::parse(raw_name)?,
                        }
                    }
                    BranchOpKind::Delete => {
                        let raw_name = name.ok_or_else(|| {
                            GitToolError::unsafe_input("name", "branch `delete` requires `name`")
                        })?;
                        BranchAction::Delete {
                            name: BranchName::parse(raw_name)?,
                            force: force.unwrap_or(false),
                        }
                    }
                };
                let result = backend.branch(&branch_action, cancel).await?;
                let cap = self.config.max_output_bytes.min(HARD_MAX_OUTPUT_BYTES);
                let sanitized_result = sanitize_branch_result(result, cap);
                let text = if sanitized_result.action == "list" {
                    sanitized_result
                        .branches
                        .iter()
                        .map(|branch| {
                            let prefix = if branch.current { "* " } else { "  " };
                            format!("{prefix}{}", branch.name)
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    format!(
                        "branch {}: {}",
                        sanitized_result.action,
                        sanitized_result.branch.as_deref().unwrap_or_default()
                    )
                };
                structured_output(self.capped_text(&text), &sanitized_result)
            }
        }
    }

    async fn build_agent_plan(
        &self,
        backend: &VcsBackend,
        agent: &AgentId,
        include_subagents: bool,
        fail_on_entangled: bool,
        cancel: CancelSignal,
    ) -> Result<AgentSelectivePlan, GitToolError> {
        let journal = self
            .config
            .journal
            .as_ref()
            .ok_or_else(|| GitToolError::JournalError {
                message:
                    "no ChangeJournal configured on GitTool for agent-scoped selective staging"
                        .to_owned(),
            })?;
        let scope = journal.resolve_agent_scope(agent, include_subagents)?;
        let status = backend
            .status(
                &StatusRequest {
                    include_untracked: true,
                    paths: Vec::new(),
                },
                cancel.clone(),
            )
            .await?;

        let touched_paths: BTreeSet<SafeRepoPath> = journal
            .touched_paths_for_scope(&scope)?
            .into_iter()
            .collect();

        // Untouched paths in `git status` belong strictly to other actors (developers / peer
        // agents) — NEVER open or read them so unrelated binary/large/symlink files cannot abort
        // the agent's selective commit!
        let mut extra_untouched: BTreeSet<SafeRepoPath> = BTreeSet::new();
        for entry in &status.entries {
            if let Ok(safe) = SafeRepoPath::parse(&entry.path) {
                if !touched_paths.contains(&safe) {
                    extra_untouched.insert(safe);
                }
            }
        }

        let mut file_states = BTreeMap::new();
        for path in touched_paths {
            let head_content = backend.read_head_file(&path, cancel.clone()).await?;
            let work_content = match stat_confined_entry(backend.boundary().as_path(), &path)? {
                None => None,
                Some(info) if info.kind == EntryKind::File => {
                    let bytes = match read_confined_bytes(
                        backend.boundary().as_path(),
                        &path,
                        MAX_JOURNAL_SNAPSHOT_BYTES,
                        "journal_worktree_bytes",
                    ) {
                        Ok(raw) => raw,
                        Err(GitToolError::LimitExceeded { limit, .. }) => {
                            return Err(GitToolError::StagingConflict {
                                message: format!(
                                    "`{path}` exceeds max journal snapshot size ({limit} bytes); stage whole file explicitly"
                                ),
                            });
                        }
                        Err(other) => return Err(other),
                    };
                    let text =
                        String::from_utf8(bytes).map_err(|_| GitToolError::StagingConflict {
                            message: format!(
                                "`{path}` is a binary file; stage whole file explicitly"
                            ),
                        })?;
                    Some(text)
                }
                Some(info) if info.kind == EntryKind::Symlink => {
                    return Err(GitToolError::workspace_escape(format!(
                        "symlink blocked while planning agent commit for `{path}`"
                    )));
                }
                Some(_) => {
                    return Err(GitToolError::StagingConflict {
                        message: format!(
                            "`{path}` is not a regular file; stage whole file explicitly"
                        ),
                    });
                }
            };
            if head_content != work_content {
                file_states.insert(path, (head_content, work_content));
            }
        }

        let mut plan = journal.build_selective_plan(&scope, &file_states, fail_on_entangled)?;
        if !extra_untouched.is_empty() {
            let mut merged_untouched: BTreeSet<SafeRepoPath> =
                plan.untouched_other_paths.into_iter().collect();
            merged_untouched.extend(extra_untouched);
            plan.untouched_other_paths = merged_untouched.into_iter().collect();
        }
        Ok(plan)
    }
}

#[async_trait]
impl Tool for GitTool {
    fn descriptor(&self) -> ToolDescriptor {
        let agent_scope = self.config.journal.is_some();
        let agent_commits = if agent_scope {
            " per-agent ChangeJournal commits,"
        } else {
            ""
        };
        ToolDescriptor {
            tool_id: GIT_TOOL_ID.to_owned(),
            description: format!(
                "Workspace-confined Git and Jujutsu (jj) VCS tool supporting status, diff, log, selective hunk staging,{agent_commits} CS-60 Conventional Commit multi-commit splitting, Keep-a-Changelog updates, and branch operations. Commits are unsigned and run no Git hooks."
            ),
            input_schema_json: git_tool_input_schema(agent_scope),
            scheduling_class: SchedulingClass::Write,
            conflict_footprint: Some(build_footprint(true)),
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::TopLevel,
            required_capabilities: build_capabilities(true),
        }
    }

    fn invocation_capabilities(&self, arguments: &Value) -> Result<Vec<CapabilitySpec>, SdkError> {
        let parsed: GitToolInput = serde_json::from_value(arguments.clone()).map_err(|error| {
            SdkError::InvalidArgument(format!("invalid `git` tool arguments: {error}"))
        })?;
        Ok(build_capabilities(parsed.is_mutating()))
    }

    fn invocation_footprint(&self, arguments: &Value) -> Option<ConflictFootprint> {
        let parsed: GitToolInput = serde_json::from_value(arguments.clone()).ok()?;
        Some(build_footprint(parsed.is_mutating()))
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "git tool invocation cancelled before execution".to_owned(),
            ));
        }
        let parsed: GitToolInput =
            serde_json::from_value(invocation.arguments_json).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid `git` tool arguments: {error}"))
            })?;
        self.execute_inner(parsed, &ctx)
            .await
            .map_err(GitToolError::into_sdk_error)
    }
}

fn structured_output<Payload: Serialize>(
    text: String,
    payload: &Payload,
) -> Result<ToolOutput, GitToolError> {
    let mut details_json =
        serde_json::to_value(payload).map_err(|error| GitToolError::PatchError {
            message: format!("failed serializing tool details: {error}"),
        })?;
    scrub_json_strings(&mut details_json);
    Ok(ToolOutput {
        content_blocks: vec![ContentBlock::Text { text }],
        details_json,
        is_error: false,
        artifacts: Vec::new(),
    })
}
