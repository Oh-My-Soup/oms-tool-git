//! Native Jujutsu (`jj`) CLI command builders, output parsers, and [`JjBackend`] adapter.
//!
//! All command builders are pure functions operating exclusively on validated `R13` types
//! ([`SafeRepoPath`], [`RevisionSpec`], [`BranchName`]) with `--` path separators and
//! `--no-pager --color=never` flags, making both the argument construction and output parsers
//! 100% deterministically testable even on hosts without `jj` installed.

use std::{collections::BTreeSet, path::Path, sync::Arc};

use oms_platform_fs_safe::WorkspaceBoundary;
use oms_sdk::CancelSignal;

use super::{
    BranchAction, BranchInfo, BranchResult, CommitRequest, CommitResult, DiffRequest, DiffResult,
    LogEntry, LogRequest, StatusEntry, StatusReport, StatusRequest, StatusSummary,
    VcsExecutionConfig, VcsKind,
};
use crate::{
    diff::{HunkSelection, HunkSpec},
    error::{GitToolError, scrub_secrets},
    process::{CommandRunner, CommandSpec, HARD_MAX_CAPTURE_BYTES, RawCommandOutput},
    safety::{BranchName, CommitOid, RevisionSpec, SafeRepoPath, validate_commit_message_bytes},
};

const JJ_RECORD_SEPARATOR: char = '\x1e';
const JJ_UNIT_SEPARATOR: char = '\x1f';

/// Overrides placed before every `jj` command, because config that comes with the repository can
/// name the signing program and the filesystem monitor. `core.fsmonitor` is the name that older
/// versions use.
const SAFE_JJ_CONFIG_ARGS: [&str; 4] = [
    "--config=signing.behavior=\"drop\"",
    "--config=signing.backend=\"none\"",
    "--config=fsmonitor.backend=\"none\"",
    "--config=core.fsmonitor=\"none\"",
];

/// Jujutsu log template emitting unambiguous unit/record-separated fields.
pub const JJ_LOG_TEMPLATE: &str = r#"commit_id ++ "\x1f" ++ change_id.short(8) ++ "\x1f" ++ author.name() ++ "\x1f" ++ author.timestamp() ++ "\x1f" ++ description.first_line() ++ "\x1e""#;

/// Jujutsu bookmark list template emitting unambiguous unit-separated lines.
pub const JJ_BOOKMARK_TEMPLATE: &str = r#"if(!remote, name ++ "\x1f" ++ if(normal_target, normal_target.commit_id().short(12), "") ++ "\x1f" ++ if(tracked, "tracked", "") ++ "\n")"#;

/// Jujutsu bookmark action enum mirroring [`BranchAction`] for direct builder testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JjBookmarkAction<'action> {
    /// List local bookmarks.
    List,
    /// Create a bookmark at an optional revision.
    Create {
        /// Bookmark name.
        name: &'action BranchName,
        /// Optional target revision.
        revision: Option<&'action RevisionSpec>,
    },
    /// Start a new change / edit a bookmark.
    Switch {
        /// Target bookmark name.
        name: &'action BranchName,
    },
    /// Delete an existing bookmark.
    Delete {
        /// Bookmark name to delete.
        name: &'action BranchName,
    },
}

/// Build hardened `jj status` arguments (`--no-pager --color=never status`).
pub fn build_jj_status_args() -> Vec<String> {
    vec![
        "--no-pager".to_owned(),
        "--color=never".to_owned(),
        "status".to_owned(),
    ]
}

/// Build hardened `jj diff --git` arguments, refusing Git-only `--cached` staged diffs.
pub fn build_jj_diff_args(request: &DiffRequest) -> Result<Vec<String>, GitToolError> {
    if request.staged {
        return Err(GitToolError::UnsupportedOperation {
            operation: "staged_diff",
            backend: "jj",
        });
    }
    let mut args = vec![
        "--no-pager".to_owned(),
        "--color=never".to_owned(),
        "diff".to_owned(),
        "--git".to_owned(),
    ];
    if let Some(context) = request.context_lines {
        args.push("--context".to_owned());
        args.push(context.to_string());
    }
    if let Some(base) = &request.base {
        args.push("--from".to_owned());
        args.push(base.as_str().to_owned());
    }
    if let Some(head) = &request.head {
        args.push("--to".to_owned());
        args.push(head.as_str().to_owned());
    }
    if !request.paths.is_empty() {
        args.push("--".to_owned());
        for path in &request.paths {
            args.push(path.as_str().to_owned());
        }
    }
    Ok(args)
}

/// Build hardened `jj log` arguments with explicit limit, revset, template, and `-- <path>`.
pub fn build_jj_log_args(request: &LogRequest) -> Vec<String> {
    let mut args = vec![
        "--no-pager".to_owned(),
        "--color=never".to_owned(),
        "log".to_owned(),
        "--no-graph".to_owned(),
        "-n".to_owned(),
        request.limit.to_string(),
        "-T".to_owned(),
        JJ_LOG_TEMPLATE.to_owned(),
    ];
    match (&request.base, &request.rev) {
        (Some(base), Some(rev)) => {
            args.push("-r".to_owned());
            args.push(format!("{}..{}", base.as_str(), rev.as_str()));
        }
        (Some(base), None) => {
            args.push("-r".to_owned());
            args.push(format!("{}..@", base.as_str()));
        }
        (None, Some(rev)) => {
            args.push("-r".to_owned());
            args.push(format!("::{}", rev.as_str()));
        }
        (None, None) => {}
    }
    if let Some(path) = &request.path {
        args.push("--".to_owned());
        args.push(path.as_str().to_owned());
    }
    args
}

/// Build hardened `jj commit` (or `jj describe` when `amend == true`) arguments.
///
/// Validates the commit message and optional author, passes `--message=<msg>` inline so
/// leading `-` messages can never be misinterpreted as CLI flags, propagates `request.author`
/// via `--config=user.name=...` / `--config=user.email=...`, refuses `amend` combined with
/// path filters fail-closed (`CS-34`), and appends `-- <paths...>` for path-selective commits.
pub fn build_jj_commit_args(request: &CommitRequest) -> Result<Vec<String>, GitToolError> {
    validate_commit_message_bytes(&request.message)?;
    if request.amend && !request.paths.is_empty() {
        return Err(GitToolError::UnsupportedOperation {
            operation: "amend_with_paths",
            backend: "jj",
        });
    }
    let mut args = vec!["--no-pager".to_owned(), "--color=never".to_owned()];
    if let Some(author) = &request.author {
        author.validate()?;
        let encoded_name = serde_json::to_string(&author.name).map_err(|error| {
            GitToolError::unsafe_input("author.name", format!("encoding author name: {error}"))
        })?;
        let encoded_email = serde_json::to_string(&author.email).map_err(|error| {
            GitToolError::unsafe_input("author.email", format!("encoding author email: {error}"))
        })?;
        args.push(format!("--config=user.name={encoded_name}"));
        args.push(format!("--config=user.email={encoded_email}"));
    }
    if request.amend {
        args.push("describe".to_owned());
        args.push(format!("--message={}", request.message));
    } else {
        args.push("commit".to_owned());
        args.push(format!("--message={}", request.message));
        if !request.paths.is_empty() {
            args.push("--".to_owned());
            for path in &request.paths {
                args.push(path.as_str().to_owned());
            }
        }
    }
    Ok(args)
}

/// Build hardened `jj bookmark` / `jj new` arguments for branch operations.
pub fn build_jj_bookmark_args(action: &JjBookmarkAction<'_>) -> Vec<String> {
    let mut args = vec!["--no-pager".to_owned(), "--color=never".to_owned()];
    match action {
        JjBookmarkAction::List => {
            args.push("bookmark".to_owned());
            args.push("list".to_owned());
            args.push("-T".to_owned());
            args.push(JJ_BOOKMARK_TEMPLATE.to_owned());
        }
        JjBookmarkAction::Create { name, revision } => {
            args.push("bookmark".to_owned());
            args.push("create".to_owned());
            args.push(name.as_str().to_owned());
            if let Some(rev) = revision {
                args.push("-r".to_owned());
                args.push(rev.as_str().to_owned());
            }
        }
        JjBookmarkAction::Switch { name } => {
            args.push("new".to_owned());
            args.push(name.as_str().to_owned());
        }
        JjBookmarkAction::Delete { name } => {
            args.push("bookmark".to_owned());
            args.push("delete".to_owned());
            args.push(name.as_str().to_owned());
        }
    }
    args
}

/// Parse `jj status` plain-text output into a structured [`StatusReport`].
pub fn parse_jj_status(raw: &str, colocated: bool, path_filter: &[SafeRepoPath]) -> StatusReport {
    let mut branch = None;
    let mut head_oid = None;
    let mut entries = Vec::new();
    let mut summary = StatusSummary::default();
    let mut in_working_copy_changes = false;
    let mut in_conflicts_section = false;

    for raw_line in raw.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("Working copy changes:") {
            in_working_copy_changes = true;
            in_conflicts_section = false;
            continue;
        }
        if trimmed.starts_with("The working copy has no changes.") {
            in_working_copy_changes = false;
            in_conflicts_section = false;
            continue;
        }
        if trimmed.starts_with("Working copy ") && trimmed.contains(':') {
            in_working_copy_changes = false;
            in_conflicts_section = false;
            if let Some((_prefix, details)) = trimmed.split_once(':') {
                let mut tokens = details.split_whitespace();
                let change_token = tokens.next();
                let commit_token = tokens.next();
                if let Some(commit_raw) = commit_token {
                    if let Ok(parsed_oid) = CommitOid::parse(commit_raw) {
                        head_oid = Some(parsed_oid);
                    }
                }
                // Prefer any bookmark label after commit ID if not `(empty)`/`(no description...)`.
                let bookmark_candidate = tokens
                    .next()
                    .filter(|token| !token.starts_with('(') && !token.starts_with('|'));
                branch = bookmark_candidate
                    .or(change_token)
                    .map(|val| val.trim_end_matches('*').to_owned());
            }
            continue;
        }
        if trimmed.starts_with("Parent commit ") {
            in_working_copy_changes = false;
            in_conflicts_section = false;
            continue;
        }
        if trimmed.starts_with("There are unresolved conflicts")
            || trimmed.starts_with("Conflicted paths:")
        {
            in_working_copy_changes = false;
            in_conflicts_section = true;
            continue;
        }

        if in_conflicts_section {
            let conflict_path = trimmed.trim_start_matches("conflict:").trim();
            if !conflict_path.is_empty() && matches_path_filter(conflict_path, path_filter) {
                summary.conflicted = summary.conflicted.saturating_add(1);
                entries.push(StatusEntry {
                    path: conflict_path.to_owned(),
                    original_path: None,
                    index_status: 'U',
                    worktree_status: 'U',
                    conflicted: true,
                });
            }
            continue;
        }

        if in_working_copy_changes {
            if let Some(entry) = parse_jj_change_line(trimmed) {
                if matches_path_filter(&entry.path, path_filter) {
                    if entry.conflicted {
                        summary.conflicted = summary.conflicted.saturating_add(1);
                    } else {
                        summary.unstaged = summary.unstaged.saturating_add(1);
                    }
                    entries.push(entry);
                }
            }
        }
    }

    StatusReport {
        backend: VcsKind::Jj,
        colocated,
        branch,
        head_oid,
        upstream: None,
        summary,
        entries,
    }
}

fn parse_jj_change_line(line: &str) -> Option<StatusEntry> {
    let mut chars = line.chars();
    let code = chars.next()?;
    if !matches!(code, 'A' | 'M' | 'D' | 'R' | 'C') {
        return None;
    }
    let rest = chars.as_str();
    if !rest.starts_with(' ') {
        return None;
    }
    let path_spec = rest.trim();
    if path_spec.is_empty() {
        return None;
    }
    let (path, original_path) = if matches!(code, 'R' | 'C') {
        if let Some((old_part, new_part)) = parse_jj_rename_spec(path_spec) {
            (new_part, Some(old_part))
        } else {
            (path_spec.to_owned(), None)
        }
    } else {
        (path_spec.to_owned(), None)
    };
    Some(StatusEntry {
        path,
        original_path,
        index_status: ' ',
        worktree_status: code,
        conflicted: false,
    })
}

/// Parse Jujutsu rename formats such as `old.rs => new.rs` or `src/{old.rs => new.rs}`.
fn parse_jj_rename_spec(spec: &str) -> Option<(String, String)> {
    if let (Some(brace_open), Some(brace_close)) = (spec.find('{'), spec.rfind('}')) {
        if brace_open < brace_close {
            let prefix = spec.get(..brace_open).unwrap_or_default();
            let inner = spec
                .get(brace_open.saturating_add(1)..brace_close)
                .unwrap_or_default();
            let suffix = spec
                .get(brace_close.saturating_add(1)..)
                .unwrap_or_default();
            if let Some((old_mid, new_mid)) = inner.split_once(" => ") {
                return Some((
                    format!("{prefix}{}{suffix}", old_mid.trim()),
                    format!("{prefix}{}{suffix}", new_mid.trim()),
                ));
            }
        }
    }
    if let Some((old_side, new_side)) = spec.split_once(" => ") {
        return Some((old_side.trim().to_owned(), new_side.trim().to_owned()));
    }
    None
}

fn matches_path_filter(path: &str, filter: &[SafeRepoPath]) -> bool {
    if filter.is_empty() {
        return true;
    }
    filter.iter().any(|allowed| {
        let prefix = allowed.as_str();
        path == prefix
            || path
                .strip_prefix(prefix)
                .is_some_and(|tail| tail.starts_with('/'))
    })
}

/// Parse structured `jj log` output generated by [`JJ_LOG_TEMPLATE`].
pub fn parse_jj_log(raw: &str) -> Result<Vec<LogEntry>, GitToolError> {
    let mut entries = Vec::new();
    for record in raw.split(JJ_RECORD_SEPARATOR) {
        let trimmed = record.trim_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split(JJ_UNIT_SEPARATOR);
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

/// Parse structured `jj bookmark list` output generated by [`JJ_BOOKMARK_TEMPLATE`].
pub fn parse_jj_bookmarks(raw: &str, active_bookmark: Option<&str>) -> Vec<BranchInfo> {
    let mut bookmarks = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split(JJ_UNIT_SEPARATOR);
        let name = fields.next().unwrap_or_default().trim();
        if name.is_empty() {
            continue;
        }
        let target_raw = fields.next().unwrap_or_default().trim();
        let tracked_raw = fields.next().unwrap_or_default().trim();
        bookmarks.push(BranchInfo {
            name: name.to_owned(),
            current: active_bookmark.is_some_and(|active| active == name),
            target_oid: (!target_raw.is_empty()).then(|| target_raw.to_owned()),
            upstream: (!tracked_raw.is_empty()).then(|| tracked_raw.to_owned()),
        });
    }
    bookmarks
}

/// Workspace-confined Jujutsu (`jj`) backend powered by a hardened [`CommandRunner`].
#[derive(Debug, Clone)]
pub struct JjBackend {
    boundary: WorkspaceBoundary,
    colocated: bool,
    runner: Arc<dyn CommandRunner>,
    config: VcsExecutionConfig,
}

impl JjBackend {
    /// Construct a new [`JjBackend`] bound to `boundary`.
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

    /// Returns `true` when `.git` is colocated at this workspace root.
    pub const fn is_colocated(&self) -> bool {
        self.colocated
    }

    /// Borrow the enforced [`WorkspaceBoundary`].
    pub fn boundary(&self) -> &WorkspaceBoundary {
        &self.boundary
    }

    fn verify_paths_in_workspace(&self, paths: &[SafeRepoPath]) -> Result<(), GitToolError> {
        for path in paths {
            let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        }
        Ok(())
    }

    async fn run_jj(
        &self,
        args: Vec<String>,
        max_bytes: Option<usize>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
        self.run_jj_with_env(args, Vec::new(), max_bytes, cancel)
            .await
    }

    async fn run_jj_raw(
        &self,
        args: Vec<String>,
        max_bytes: Option<usize>,
        cancel: CancelSignal,
    ) -> Result<RawCommandOutput, GitToolError> {
        let spec = self.jj_command(args, max_bytes);
        self.runner.run_raw(spec, cancel).await
    }

    fn jj_command(&self, args: Vec<String>, max_bytes: Option<usize>) -> CommandSpec {
        let full_args = SAFE_JJ_CONFIG_ARGS
            .iter()
            .map(|setting| (*setting).to_owned())
            .chain(args)
            .collect();
        CommandSpec::new("jj", self.boundary.as_path().to_path_buf(), full_args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(max_bytes.unwrap_or(self.config.max_capture_bytes))
    }

    async fn run_jj_with_env(
        &self,
        args: Vec<String>,
        extra_env: Vec<(String, String)>,
        max_bytes: Option<usize>,
        cancel: CancelSignal,
    ) -> Result<crate::process::CommandOutput, GitToolError> {
        let mut spec = self.jj_command(args, max_bytes);
        for (env_key, env_value) in extra_env {
            spec = spec.with_env(env_key, env_value);
        }
        self.runner.run(spec, cancel).await
    }

    /// Query Jujutsu working-copy status.
    pub async fn status(
        &self,
        request: &StatusRequest,
        cancel: CancelSignal,
    ) -> Result<StatusReport, GitToolError> {
        self.verify_paths_in_workspace(&request.paths)?;
        let output = self
            .run_jj(build_jj_status_args(), None, cancel)
            .await?
            .into_checked("jj")?;
        Ok(parse_jj_status(
            &output.stdout,
            self.colocated,
            &request.paths,
        ))
    }

    /// Generate a git-format unified diff from Jujutsu (`jj diff --git`).
    pub async fn diff(
        &self,
        request: &DiffRequest,
        cancel: CancelSignal,
    ) -> Result<DiffResult, GitToolError> {
        self.verify_paths_in_workspace(&request.paths)?;
        let args = build_jj_diff_args(request)?;
        let output = self
            .run_jj(args, request.max_bytes, cancel)
            .await?
            .into_checked("jj")?;
        Ok(DiffResult {
            raw_diff: output.stdout,
            truncated: output.stdout_truncated,
            parsed: None,
        })
    }

    /// Query commit history via `jj log`.
    pub async fn log(
        &self,
        request: &LogRequest,
        cancel: CancelSignal,
    ) -> Result<Vec<LogEntry>, GitToolError> {
        if let Some(path) = &request.path {
            let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        }
        let args = build_jj_log_args(request);
        let output = self.run_jj(args, None, cancel).await?.into_checked("jj")?;
        parse_jj_log(&output.stdout)
    }

    /// Read a file's contents at `@-` (parent commit of the working copy).
    ///
    /// Fails closed on capture truncation ([`GitToolError::LimitExceeded`]) and binary/non-UTF-8
    /// baseline blobs ([`GitToolError::StagingConflict`]).
    pub async fn read_parent_file(
        &self,
        path: &SafeRepoPath,
        cancel: CancelSignal,
    ) -> Result<Option<String>, GitToolError> {
        let _contained = self.boundary.resolve(Path::new(path.as_str()))?;
        let args = vec![
            "--no-pager".to_owned(),
            "--color=never".to_owned(),
            "file".to_owned(),
            "show".to_owned(),
            "-r".to_owned(),
            "@-".to_owned(),
            "--".to_owned(),
            path.as_str().to_owned(),
        ];
        let output = self.run_jj_raw(args, None, cancel).await?;
        if output.exit_code != 0 {
            return Ok(None);
        }
        if output.stdout_truncated {
            return Err(GitToolError::LimitExceeded {
                resource: "parent_file_bytes",
                actual: output.stdout.len().saturating_add(1),
                limit: self.config.max_capture_bytes.min(HARD_MAX_CAPTURE_BYTES),
            });
        }
        if output.stdout.contains(&0) {
            return Err(GitToolError::StagingConflict {
                message: format!("`{path}` at `@-` is a binary file; stage whole file explicitly"),
            });
        }
        let text = String::from_utf8(output.stdout).map_err(|_| GitToolError::StagingConflict {
            message: format!(
                "`{path}` at `@-` is not valid UTF-8 text; stage whole file explicitly"
            ),
        })?;
        Ok(Some(text))
    }

    /// Commit whole-file selections (`HunkSpec::All`) via `jj commit -- <paths...>`, failing
    /// closed with [`GitToolError::UnsupportedOperation`] on sub-file hunk selections.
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
        let mut seen = BTreeSet::new();
        let mut paths = Vec::with_capacity(selections.len());
        for selection in selections {
            if !matches!(selection.hunks, HunkSpec::All) {
                return Err(GitToolError::UnsupportedOperation {
                    operation: "sub_file_hunk_commit",
                    backend: "jj",
                });
            }
            if seen.insert(selection.path.clone()) {
                paths.push(selection.path.clone());
            }
        }
        let mut scoped_request = request.clone();
        scoped_request.paths = paths;
        self.commit(&scoped_request, cancel).await
    }

    /// Create a commit (or update description when `amend == true`) via `jj commit`/`jj describe`.
    pub async fn commit(
        &self,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        self.verify_paths_in_workspace(&request.paths)?;
        let args = build_jj_commit_args(request)?;
        let mut extra_env = Vec::new();
        if let Some(author) = &request.author {
            extra_env.push(("JJ_USER".to_owned(), author.name.clone()));
            extra_env.push(("JJ_EMAIL".to_owned(), author.email.clone()));
        }
        let _ = self
            .run_jj_with_env(args, extra_env, None, cancel.clone())
            .await?
            .into_checked("jj")?;

        let rev_query = if request.amend { "@" } else { "@-" };
        let log_rev = RevisionSpec::parse(rev_query)?;
        let latest = self
            .log(
                &LogRequest {
                    limit: 1,
                    rev: Some(log_rev),
                    base: None,
                    path: None,
                },
                cancel,
            )
            .await
            .ok()
            .and_then(|mut entries| entries.drain(..).next());
        let subject = request
            .message
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_owned();

        let files = if request.amend {
            Vec::new()
        } else {
            request
                .paths
                .iter()
                .map(|path| path.as_str().to_owned())
                .collect()
        };

        Ok(CommitResult {
            backend: VcsKind::Jj,
            oid: latest.map(|entry| entry.oid),
            subject,
            files,
            skipped: Vec::new(),
        })
    }

    /// Execute Jujutsu bookmark list, create, switch (`jj new`), or delete operations.
    pub async fn branch(
        &self,
        action: &BranchAction,
        cancel: CancelSignal,
    ) -> Result<BranchResult, GitToolError> {
        match action {
            BranchAction::List => {
                let status = self
                    .status(&StatusRequest::default(), cancel.clone())
                    .await
                    .ok();
                let active_label = status.and_then(|report| report.branch);
                let output = self
                    .run_jj(
                        build_jj_bookmark_args(&JjBookmarkAction::List),
                        None,
                        cancel,
                    )
                    .await?
                    .into_checked("jj")?;
                let branches = parse_jj_bookmarks(&output.stdout, active_label.as_deref());
                Ok(BranchResult {
                    backend: VcsKind::Jj,
                    action: "list".to_owned(),
                    branches,
                    branch: None,
                })
            }
            BranchAction::Create { name, start_point } => {
                let args = build_jj_bookmark_args(&JjBookmarkAction::Create {
                    name,
                    revision: start_point.as_ref(),
                });
                let _ = self.run_jj(args, None, cancel).await?.into_checked("jj")?;
                Ok(BranchResult {
                    backend: VcsKind::Jj,
                    action: "create".to_owned(),
                    branches: Vec::new(),
                    branch: Some(name.as_str().to_owned()),
                })
            }
            BranchAction::Switch { name } => {
                let args = build_jj_bookmark_args(&JjBookmarkAction::Switch { name });
                let _ = self.run_jj(args, None, cancel).await?.into_checked("jj")?;
                Ok(BranchResult {
                    backend: VcsKind::Jj,
                    action: "switch".to_owned(),
                    branches: Vec::new(),
                    branch: Some(name.as_str().to_owned()),
                })
            }
            BranchAction::Delete { name, force } => {
                if *force && !self.config.allow_force_branch_delete {
                    return Err(GitToolError::unsafe_input(
                        "force",
                        "destructive force branch/bookmark deletion is disabled by policy",
                    ));
                }
                let args = build_jj_bookmark_args(&JjBookmarkAction::Delete { name });
                let _ = self.run_jj(args, None, cancel).await?.into_checked("jj")?;
                Ok(BranchResult {
                    backend: VcsKind::Jj,
                    action: "delete".to_owned(),
                    branches: Vec::new(),
                    branch: Some(name.as_str().to_owned()),
                })
            }
        }
    }
}
