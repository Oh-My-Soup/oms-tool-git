//! Comprehensive offline behavior-named integration tests for `oms-tool-git`.
//!
//! Covers:
//! - Real local Git repository lifecycle (`status`, `diff`, `log`, `branch`)
//! - Unified diff parsing and selective hunk staging (`HunkSpec::Indices`, `HunkSpec::LineRange`)
//! - Per-agent `ChangeJournal` persistence, line attribution, isolated commits, and entanglement refusal
//! - RFC-0002 `CS-60` Conventional Commit linting, `CommitPlan`, and DAG-ordered `MultiCommitSplit`
//! - Keep-a-Changelog `CHANGELOG.md` boundary detection, parsing, idempotent updates, and deletions
//! - Jujutsu (`jj`) auto-detection, command builders, output parsers, and mock-runner execution
//! - `R13` flag-injection refusal, workspace/symlink escape blocking, secret redaction, and
//!   dynamic `GitTool` capability/footprint narrowing

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Write as _,
    fs,
    path::Path,
    process::Command,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, CapabilitySpec, ContentBlock, LogicalCallId, SessionId, ToolInvocation, TurnId,
};
use oms_platform_fs_safe::WorkspaceBoundary;
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, Tool, ToolExecutionContext,
};
use oms_tool_git::{
    AgentId, AuthorIdentity, BranchAction, BranchName, CHANGELOG_FILENAME, ChangeInput,
    ChangeJournal, ChangelogCategory, ChangelogUpdate, CommandOutput, CommandRunner, CommandSpec,
    CommitLintPolicy, CommitOid, CommitPlan, ConventionalMessage, ConventionalType, DiffRequest,
    GitTool, GitToolConfig, GitToolError, HunkSelection, HunkSpec, JjBookmarkAction, LogRequest,
    MultiCommitSplit, OwnershipStatus, PlannedChangelogUpdate, REDACTED_SECRET_MARKER,
    RevisionSpec, SafeRepoPath, StatusRequest, VCS_INDEX_LOCK_KEY, VcsBackend, VcsExecutionConfig,
    VcsFeature, VcsKind, VcsPreference, apply_changelog_update, build_jj_bookmark_args,
    build_jj_commit_args, build_jj_diff_args, build_jj_log_args, build_jj_status_args,
    compute_dependency_order, detect_changelog_boundaries, detect_vcs_in_boundary,
    execute_multi_commit, lint_commit_message, lint_commit_message_with_policy, parse_jj_bookmarks,
    parse_jj_log, parse_jj_status, parse_unified_diff, parse_unreleased_section, scrub_secrets,
};
use serde_json::json;

// ============================================================================
// Helpers
// ============================================================================

fn run_git_cli(root: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .current_dir(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env("LC_ALL", "C")
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "git {args:?} failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn init_local_git_repo(root: &Path) {
    run_git_cli(root, &["init", "-q", "-b", "main"]);
    run_git_cli(root, &["config", "user.name", "OMS Test"]);
    run_git_cli(root, &["config", "user.email", "oms-test@example.com"]);
    run_git_cli(root, &["config", "commit.gpgsign", "false"]);
    run_git_cli(root, &["config", "core.autocrlf", "false"]);
}

fn mock_tool_context() -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: Arc::new(DenyAllHostCapProxy::new(
            "git tool runs locally in workspace",
        )),
        progress: ProgressReporter::noop(LogicalCallId::initial()),
        cancel: CancelSignal::never(),
        earlier_settled: EarlierSettled::default(),
    }
}

fn invocation(arguments_json: serde_json::Value) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::initial(),
        tool_id: "git".to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities: Vec::new(),
    }
}

fn numbered_lines(count: usize, prefix: &str) -> String {
    let mut output = String::new();
    for idx in 1..=count {
        writeln!(output, "{prefix}_{idx:02}").unwrap();
    }
    output
}

#[derive(Debug)]
struct MockCommandRunner {
    recorded: Mutex<Vec<CommandSpec>>,
    replies: Mutex<VecDeque<CommandOutput>>,
}

impl MockCommandRunner {
    fn new(replies: Vec<CommandOutput>) -> Self {
        Self {
            recorded: Mutex::new(Vec::new()),
            replies: Mutex::new(replies.into()),
        }
    }

    fn recorded_specs(&self) -> Vec<CommandSpec> {
        self.recorded.lock().unwrap().clone()
    }
}

#[async_trait]
impl CommandRunner for MockCommandRunner {
    async fn run(
        &self,
        spec: CommandSpec,
        _cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError> {
        self.recorded.lock().unwrap().push(spec);
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| GitToolError::command_failed("mock", 1, "", "no scripted reply left"))
    }
}

fn ok_output(stdout: impl Into<String>) -> CommandOutput {
    CommandOutput {
        exit_code: 0,
        stdout: stdout.into(),
        stderr: String::new(),
        stdout_truncated: false,
        stderr_truncated: false,
    }
}

// ============================================================================
// Real Local Git Repository Lifecycle Tests
// ============================================================================

#[tokio::test]
async fn git_backend_reports_status_diff_log_and_branch_lifecycle_in_real_repo() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("README.md"), "# Demo\n").unwrap();
    run_git_cli(dir.path(), &["add", "README.md"]);
    run_git_cli(
        dir.path(),
        &["commit", "-q", "-m", "docs: add initial readme"],
    );

    // Modify tracked file and create an untracked file.
    fs::write(dir.path().join("README.md"), "# Demo\n\nAdded details.\n").unwrap();
    fs::write(dir.path().join("untracked.txt"), "hello\n").unwrap();

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    assert_eq!(backend.kind(), VcsKind::Git);
    assert!(backend.supports(VcsFeature::StagedDiff));
    assert!(backend.supports(VcsFeature::HunkStaging));

    let status = backend
        .status(
            &StatusRequest {
                include_untracked: true,
                paths: Vec::new(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(status.branch.as_deref(), Some("main"));
    assert!(status.head_oid.is_some());
    assert_eq!(status.summary.staged, 0);
    assert_eq!(status.summary.unstaged, 1);
    assert_eq!(status.summary.untracked, 1);

    let diff = backend
        .diff(&DiffRequest::default(), true, CancelSignal::never())
        .await
        .unwrap();
    let parsed = diff.parsed.unwrap();
    assert_eq!(parsed.files.len(), 1);
    assert_eq!(parsed.files[0].path, "README.md");
    assert_eq!(parsed.files[0].additions, 2);

    let log = backend
        .log(&LogRequest::default(), CancelSignal::never())
        .await
        .unwrap();
    assert_eq!(log.len(), 1);
    assert_eq!(log[0].subject, "docs: add initial readme");

    // Branch create, list, switch, delete lifecycle + force-delete policy refusal.
    let feature_branch = BranchName::parse("feat/vcs-adapter").unwrap();
    let created = backend
        .branch(
            &BranchAction::Create {
                name: feature_branch.clone(),
                start_point: None,
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(created.branch.as_deref(), Some("feat/vcs-adapter"));

    let listed = backend
        .branch(&BranchAction::List, CancelSignal::never())
        .await
        .unwrap();
    assert!(
        listed
            .branches
            .iter()
            .any(|branch| branch.name == "main" && branch.current)
    );
    assert!(
        listed
            .branches
            .iter()
            .any(|branch| branch.name == "feat/vcs-adapter" && !branch.current)
    );

    let _switched = backend
        .branch(
            &BranchAction::Switch {
                name: feature_branch.clone(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    let main_branch = BranchName::parse("main").unwrap();
    let _back = backend
        .branch(
            &BranchAction::Switch { name: main_branch },
            CancelSignal::never(),
        )
        .await
        .unwrap();

    // Force-delete MUST fail closed by default.
    let force_err = backend
        .branch(
            &BranchAction::Delete {
                name: feature_branch.clone(),
                force: true,
            },
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(force_err, GitToolError::UnsafeInput { .. }));

    // Safe `-d` deletion succeeds on merged branch.
    let deleted = backend
        .branch(
            &BranchAction::Delete {
                name: feature_branch,
                force: false,
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(deleted.action, "delete");
}

// ============================================================================
// Unified Diff Hunk Parsing & Selective Hunk Staging
// ============================================================================

#[tokio::test]
async fn selective_hunk_staging_stages_only_chosen_hunks_and_preserves_other_hunks_unstaged() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    let original = numbered_lines(40, "line");
    fs::write(dir.path().join("src/app.rs"), &original).unwrap();
    run_git_cli(dir.path(), &["add", "src/app.rs"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed app file"]);

    // Modify 3 well-separated regions: line 2 (hunk 1), line 20 (hunk 2), line 38 (hunk 3).
    let mut lines: Vec<String> = original.lines().map(ToOwned::to_owned).collect();
    lines[1] = "line_02_developer_edit_a\nextra_dev_line".to_owned();
    lines[19] = "line_20_agent_fix".to_owned();
    lines[37] = "line_38_agent_cleanup\nextra_cleanup_line".to_owned();
    let modified = format!("{}\n", lines.join("\n"));
    fs::write(dir.path().join("src/app.rs"), modified).unwrap();

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let diff = backend
        .diff(&DiffRequest::default(), true, CancelSignal::never())
        .await
        .unwrap();
    let parsed = diff.parsed.unwrap();
    assert_eq!(parsed.files.len(), 1);
    assert_eq!(parsed.files[0].hunks.len(), 3);

    // Stage ONLY hunk 2 (even though hunk 1 changed line counts above it!).
    let path = SafeRepoPath::parse("src/app.rs").unwrap();
    let staged = backend
        .stage_hunks(
            &[HunkSelection {
                path: path.clone(),
                hunks: HunkSpec::Indices { indices: vec![2] },
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(staged.staged_hunk_count, 1);

    let cached_diff = run_git_cli(dir.path(), &["diff", "--cached", "--no-ext-diff"]);
    assert!(cached_diff.contains("line_20_agent_fix"));
    assert!(!cached_diff.contains("line_02_developer_edit_a"));
    assert!(!cached_diff.contains("line_38_agent_cleanup"));

    let remaining_unstaged = run_git_cli(dir.path(), &["diff", "--no-ext-diff"]);
    assert!(remaining_unstaged.contains("line_02_developer_edit_a"));
    assert!(!remaining_unstaged.contains("line_20_agent_fix"));
    assert!(remaining_unstaged.contains("line_38_agent_cleanup"));

    // Now stage hunk 3 by line range via GitTool, commit via GitTool, and verify hunk 1 stays unstaged!
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let stage_out = tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "selections": [{
                    "path": "src/app.rs",
                    "hunks": { "mode": "line_range", "start": 38, "end": 42 }
                }]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!stage_out.is_error);

    let commit_out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "commit_type": "fix",
                "scope": "app",
                "summary": "apply targeted hunk fixes"
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!commit_out.is_error);

    let committed_show = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD"]);
    assert!(committed_show.contains("line_20_agent_fix"));
    assert!(committed_show.contains("line_38_agent_cleanup"));
    assert!(!committed_show.contains("line_02_developer_edit_a"));

    let still_unstaged = run_git_cli(dir.path(), &["diff", "--no-ext-diff"]);
    assert!(still_unstaged.contains("line_02_developer_edit_a"));
    assert!(!still_unstaged.contains("line_20_agent_fix"));
}

// ============================================================================
// ChangeJournal Per-Agent Attribution & Isolated Selective Commits
// ============================================================================

#[tokio::test]
async fn change_journal_commits_only_target_agent_hunks_without_sweeping_developer_edits() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    let base_lib = numbered_lines(30, "stmt");
    fs::write(dir.path().join("src/lib.rs"), &base_lib).unwrap();
    fs::write(dir.path().join("notes.txt"), "initial notes\n").unwrap();
    run_git_cli(dir.path(), &["add", "src/lib.rs", "notes.txt"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial files"]);

    // 1. Developer makes unrecorded edits to lines 2-3 of src/lib.rs AND to notes.txt.
    let mut after_dev: Vec<String> = base_lib.lines().map(ToOwned::to_owned).collect();
    after_dev[1] = "stmt_02_dev_wip".to_owned();
    after_dev[2] = "stmt_03_dev_wip".to_owned();
    let after_dev_text = format!("{}\n", after_dev.join("\n"));
    fs::write(dir.path().join("src/lib.rs"), &after_dev_text).unwrap();
    fs::write(dir.path().join("notes.txt"), "developer private scratch\n").unwrap();

    // 2. Agent `worker-alpha` edits lines 26-28 of src/lib.rs and records the edit in ChangeJournal.
    let boundary = WorkspaceBoundary::new(dir.path()).unwrap();
    let journal_rel = SafeRepoPath::parse(".change-journal/changes.jsonl").unwrap();
    let journal = ChangeJournal::open_jsonl(&boundary, &journal_rel).unwrap();

    let mut after_agent = after_dev.clone();
    after_agent[25] = "stmt_26_agent_feature".to_owned();
    after_agent[26] = "stmt_27_agent_feature".to_owned();
    let after_agent_text = format!("{}\n", after_agent.join("\n"));
    fs::write(dir.path().join("src/lib.rs"), &after_agent_text).unwrap();

    let lib_path = SafeRepoPath::parse("src/lib.rs").unwrap();
    let agent_alpha = AgentId::new("worker-alpha").unwrap();
    let recorded = journal
        .record_change(ChangeInput {
            agent_id: agent_alpha.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: lib_path.clone(),
            before: Some(after_dev_text),
            after: Some(after_agent_text.clone()),
            timestamp_unix_ms: 1_700_000_000_000,
        })
        .unwrap()
        .unwrap();
    assert!(recorded.before_digest.is_some());
    assert!(recorded.after_digest.is_some());

    // Reload from disk to verify JSONL persistence.
    let reloaded_journal = Arc::new(ChangeJournal::open_jsonl(&boundary, &journal_rel).unwrap());
    assert_eq!(reloaded_journal.records().unwrap().len(), 1);

    // 3. Agent commits via GitTool with `agent_id: "worker-alpha"`.
    let tool = GitTool::new(GitToolConfig::new(dir.path()).with_journal(reloaded_journal)).unwrap();
    let commit_out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "agent_id": "worker-alpha",
                "message": "feat(lib): implement agent feature lines"
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!commit_out.is_error);

    // HEAD MUST contain ONLY agent's lines 26-27 and MUST NOT contain developer's lines or notes.txt!
    let committed_show = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD"]);
    assert!(committed_show.contains("stmt_26_agent_feature"));
    assert!(committed_show.contains("stmt_27_agent_feature"));
    assert!(!committed_show.contains("stmt_02_dev_wip"));
    assert!(!committed_show.contains("developer private scratch"));
    assert!(!committed_show.contains("notes.txt"));

    // Developer's edits remain completely intact in the worktree!
    let worktree_lib = fs::read_to_string(dir.path().join("src/lib.rs")).unwrap();
    assert!(worktree_lib.contains("stmt_02_dev_wip"));
    assert!(worktree_lib.contains("stmt_26_agent_feature"));
    let worktree_notes = fs::read_to_string(dir.path().join("notes.txt")).unwrap();
    assert_eq!(worktree_notes, "developer private scratch\n");
}

#[test]
fn change_journal_fails_closed_when_agent_and_developer_edits_are_entangled() {
    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/config.rs").unwrap();
    let agent = AgentId::new("worker-beta").unwrap();

    let head = "line_1\nline_2\nline_3\n".to_owned();
    let after_dev = "line_1\nline_2_dev_change\nline_3\n".to_owned();
    let after_agent = "line_1\nline_2_agent_overwrote_dev\nline_3\n".to_owned();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(after_dev),
            after: Some(after_agent.clone()),
            timestamp_unix_ms: 1_700_000_000_100,
        })
        .unwrap();

    let scope = BTreeSet::from([agent]);
    let mut states = BTreeMap::new();
    states.insert(path.clone(), (Some(head), Some(after_agent)));

    let err = journal
        .build_selective_plan(&scope, &states, true)
        .unwrap_err();
    assert!(matches!(err, GitToolError::StagingConflict { .. }));

    let non_failing = journal
        .build_selective_plan(&scope, &states, false)
        .unwrap();
    assert_eq!(non_failing.entangled_paths, vec![path]);
    assert_eq!(non_failing.combined_patch, "");
    assert_eq!(
        non_failing.files[0].hunks[0].ownership,
        OwnershipStatus::Entangled
    );
}

#[test]
fn change_journal_aggregates_subagent_changes_when_parent_scope_enabled() {
    let journal = ChangeJournal::in_memory();
    let lead = AgentId::new("lead-agent").unwrap();
    let helper = AgentId::new("helper-subagent").unwrap();
    let peer = AgentId::new("unrelated-peer").unwrap();

    let file_a = SafeRepoPath::parse("src/a.rs").unwrap();
    let file_b = SafeRepoPath::parse("src/b.rs").unwrap();
    let file_c = SafeRepoPath::parse("src/c.rs").unwrap();

    journal
        .record_change(ChangeInput {
            agent_id: lead.clone(),
            parent_agent_id: None,
            tool: "write".to_owned(),
            path: file_a.clone(),
            before: None,
            after: Some("pub fn a() {}\n".to_owned()),
            timestamp_unix_ms: 1,
        })
        .unwrap();
    journal
        .record_change(ChangeInput {
            agent_id: helper.clone(),
            parent_agent_id: Some(lead.clone()),
            tool: "write".to_owned(),
            path: file_b.clone(),
            before: None,
            after: Some("pub fn b() {}\n".to_owned()),
            timestamp_unix_ms: 2,
        })
        .unwrap();
    journal
        .record_change(ChangeInput {
            agent_id: peer,
            parent_agent_id: None,
            tool: "write".to_owned(),
            path: file_c.clone(),
            before: None,
            after: Some("pub fn c() {}\n".to_owned()),
            timestamp_unix_ms: 3,
        })
        .unwrap();

    let scope = journal.resolve_agent_scope(&lead, true).unwrap();
    assert!(scope.contains(&lead));
    assert!(scope.contains(&helper));
    assert_eq!(scope.len(), 2);

    let touched = journal.touched_paths_for_scope(&scope).unwrap();
    assert_eq!(touched, vec![file_a, file_b]);
    assert!(!touched.contains(&file_c));
}

// ============================================================================
// Conventional Commit CS-60 Lint & Multi-Commit Split Execution
// ============================================================================

#[test]
fn conventional_commit_linter_enforces_cs60_rules_and_rejects_nonconforming_subjects() {
    for valid_subject in [
        "feat(oms-tool-git): add selective hunk staging",
        "fix: handle unborn HEAD cleanly",
        "perf(diff): trim shared prefix before LCS",
        "refactor(vcs): unify git and jj status DTOs",
        "style: apply rustfmt",
        "docs: document RFC-0001 security model",
        "test(journal): verify multi-agent attribution",
        "ci: run clippy across all targets",
        "build: pin pure-rust dependencies",
        "chore(deps): update lockfile",
    ] {
        let report = lint_commit_message(valid_subject);
        assert!(
            report.valid,
            "expected valid CS-60 subject: {valid_subject}"
        );
        assert!(report.parsed.is_some());
    }

    for invalid_message in [
        "",
        "wip: temporary snapshot",
        "Merge pull request #42 from feature/branch",
        "feat(): empty scope is invalid",
        "feat(bad(scope)): nested parens",
        "feat(bad scope): whitespace in scope",
        "feat!: strict CS-60 rejects bang marker",
        "feat: ",
        "feat: ok subject\nmissing blank line on line two",
        &format!("feat: {}", "a".repeat(80)),
    ] {
        let report = lint_commit_message(invalid_message);
        assert!(
            !report.valid,
            "expected invalid CS-60 message to fail: `{invalid_message}`"
        );
    }

    // Quality warnings: trailing period, filler words, and type/file mismatch.
    let warned = lint_commit_message_with_policy(
        "docs: comprehensive update for various modules.",
        CommitLintPolicy::default(),
        &["src/lib.rs".to_owned()],
    );
    assert!(warned.valid);
    assert!(
        warned
            .issues
            .iter()
            .any(|i| i.code == "cs60.trailing_period")
    );
    assert!(warned.issues.iter().any(|i| i.code == "cs60.filler_word"));
    assert!(
        warned
            .issues
            .iter()
            .any(|i| i.code == "cs60.type_files_mismatch")
    );
}

#[tokio::test]
async fn multi_commit_split_executes_topologically_ordered_hunk_and_file_commits_with_changelog() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("tests")).unwrap();

    let base_engine = numbered_lines(36, "engine_line");
    let base_changelog = "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-01-01\n\n### Added\n- Initial release\n";
    fs::write(dir.path().join("src/engine.rs"), &base_engine).unwrap();
    fs::write(
        dir.path().join("tests/engine_test.rs"),
        "// existing tests\n",
    )
    .unwrap();
    fs::write(dir.path().join("README.md"), "# Engine\n").unwrap();
    fs::write(dir.path().join("CHANGELOG.md"), base_changelog).unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(
        dir.path(),
        &["commit", "-q", "-m", "chore: initial repository"],
    );

    // Make 2 distant hunks in src/engine.rs, plus test/docs changes and an unrelated scratch file.
    let mut engine_lines: Vec<String> = base_engine.lines().map(ToOwned::to_owned).collect();
    engine_lines[2] = "engine_line_03_feature_change".to_owned();
    engine_lines[33] = "engine_line_34_unrelated_wip".to_owned();
    fs::write(
        dir.path().join("src/engine.rs"),
        format!("{}\n", engine_lines.join("\n")),
    )
    .unwrap();
    fs::write(
        dir.path().join("tests/engine_test.rs"),
        "// existing tests\n#[test]\nfn verifies_feature() {}\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("README.md"),
        "# Engine\n\nDocumented new engine feature.\n",
    )
    .unwrap();
    fs::write(dir.path().join("scratch.txt"), "do not commit me\n").unwrap();

    // Commit 0 (docs) depends on Commit 1 (test), which depends on Commit 2 (feat + changelog).
    let split = MultiCommitSplit {
        commits: vec![
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Docs,
                    None,
                    "document engine feature",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse("README.md").unwrap(),
                    hunks: HunkSpec::All,
                }],
                dependencies: vec![1],
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Test,
                    Some("engine".to_owned()),
                    "cover new engine feature",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse("tests/engine_test.rs").unwrap(),
                    hunks: HunkSpec::All,
                }],
                dependencies: vec![2],
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("engine".to_owned()),
                    "add engine feature hunk",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse("src/engine.rs").unwrap(),
                    hunks: HunkSpec::Indices { indices: vec![1] },
                }],
                dependencies: Vec::new(),
                changelog: Some(PlannedChangelogUpdate {
                    path: None,
                    update: ChangelogUpdate::default()
                        .push_entry(ChangelogCategory::Added, "Add engine feature support"),
                }),
            },
        ],
    };

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let result = execute_multi_commit(
        &backend,
        &split,
        CommitLintPolicy::default(),
        None,
        false,
        CancelSignal::never(),
    )
    .await
    .unwrap();

    assert_eq!(result.execution_order, vec![2, 1, 0]);
    assert_eq!(result.commits.len(), 3);
    assert_eq!(result.updated_changelogs, vec!["CHANGELOG.md"]);

    let log = backend
        .log(&LogRequest::default(), CancelSignal::never())
        .await
        .unwrap();
    let subjects: Vec<&str> = log.iter().map(|entry| entry.subject.as_str()).collect();
    assert_eq!(
        subjects,
        vec![
            "docs: document engine feature",
            "test(engine): cover new engine feature",
            "feat(engine): add engine feature hunk",
            "chore: initial repository",
        ]
    );

    // Verify CHANGELOG.md was updated and committed with the feat commit.
    let updated_changelog = fs::read_to_string(dir.path().join("CHANGELOG.md")).unwrap();
    assert!(updated_changelog.contains("### Added\n- Add engine feature support"));
    assert!(updated_changelog.contains("## [0.1.0] - 2026-01-01"));

    // Verify hunk 2 of src/engine.rs and scratch.txt were NOT swept into any commit!
    let remaining_diff = run_git_cli(dir.path(), &["diff", "--no-ext-diff"]);
    assert!(remaining_diff.contains("engine_line_34_unrelated_wip"));
    assert!(!remaining_diff.contains("engine_line_03_feature_change"));
    let remaining_status = run_git_cli(dir.path(), &["status", "--porcelain"]);
    assert!(remaining_status.contains("?? scratch.txt"));
}

#[test]
fn multi_commit_split_rejects_cycles_out_of_range_deps_and_overlapping_claims() {
    let make_plan = |summary: &str, path: &str, hunks: HunkSpec, deps: Vec<usize>| CommitPlan {
        message: ConventionalMessage::new(ConventionalType::Fix, None, summary),
        selections: vec![HunkSelection {
            path: SafeRepoPath::parse(path).unwrap(),
            hunks,
        }],
        dependencies: deps,
        changelog: None,
    };

    // Cycle: 0 -> 1 -> 0
    let cyclic = vec![
        make_plan("first", "src/a.rs", HunkSpec::All, vec![1]),
        make_plan("second", "src/b.rs", HunkSpec::All, vec![0]),
    ];
    assert!(matches!(
        compute_dependency_order(&cyclic),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));

    // Out-of-range dependency index
    let out_of_range = vec![make_plan("only", "src/a.rs", HunkSpec::All, vec![3])];
    assert!(matches!(
        compute_dependency_order(&out_of_range),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));

    // Overlapping hunk claim across two commits
    let overlapping = MultiCommitSplit {
        commits: vec![
            make_plan(
                "claim hunk one",
                "src/a.rs",
                HunkSpec::Indices { indices: vec![1] },
                Vec::new(),
            ),
            make_plan(
                "claim hunk one again",
                "src/a.rs",
                HunkSpec::Indices { indices: vec![1] },
                Vec::new(),
            ),
        ],
    };
    assert!(matches!(
        overlapping.validate_and_order(CommitLintPolicy::default(), None),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));
}

#[test]
fn multi_commit_auto_planner_partitions_diff_into_cs60_groups() {
    let raw_diff = concat!(
        "diff --git a/Cargo.toml b/Cargo.toml\n",
        "--- a/Cargo.toml\n+++ b/Cargo.toml\n@@ -1,1 +1,2 @@\n [package]\n+edition = \"2021\"\n",
        "diff --git a/src/parser.rs b/src/parser.rs\n",
        "--- a/src/parser.rs\n+++ b/src/parser.rs\n@@ -1,1 +1,2 @@\n pub fn a() {}\n+pub fn b() {}\n",
        "diff --git a/tests/parser_test.rs b/tests/parser_test.rs\n",
        "--- a/tests/parser_test.rs\n+++ b/tests/parser_test.rs\n@@ -1,1 +1,2 @@\n // tests\n+#[test] fn ok() {}\n",
        "diff --git a/README.md b/README.md\n",
        "--- a/README.md\n+++ b/README.md\n@@ -1,1 +1,2 @@\n # Title\n+Docs\n",
    );
    let parsed = parse_unified_diff(raw_diff).unwrap();
    let split = MultiCommitSplit::plan_from_diff(&parsed, None).unwrap();
    assert_eq!(split.commits.len(), 4);

    let order = split
        .validate_and_order(CommitLintPolicy::default(), Some(&parsed))
        .unwrap();
    assert_eq!(order.len(), 4);
    assert_eq!(
        split.commits[order[0]].message.commit_type,
        ConventionalType::Build
    );
    assert_eq!(
        split.commits[order[1]].message.commit_type,
        ConventionalType::Feat
    );
    assert_eq!(
        split.commits[order[2]].message.commit_type,
        ConventionalType::Test
    );
    assert_eq!(
        split.commits[order[3]].message.commit_type,
        ConventionalType::Docs
    );
}

// ============================================================================
// Keep-a-Changelog CHANGELOG.md Parser, Detector & Updater
// ============================================================================

#[test]
fn changelog_updater_merges_deduplicates_deletes_and_preserves_released_versions() {
    let initial = "\
# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- Existing feature

### Fixed
- Obsolete bug entry

## [0.2.0] - 2026-02-01

### Added
- Previous release item
";
    let parsed = parse_unreleased_section(initial).unwrap();
    assert_eq!(
        parsed.entries.get(&ChangelogCategory::Added),
        Some(&vec!["Existing feature".to_owned()])
    );

    let update = ChangelogUpdate::default()
        .push_entry(ChangelogCategory::Added, "existing feature.") // duplicate (case + trailing dot)
        .push_entry(ChangelogCategory::Added, "Selective hunk staging.")
        .push_entry(ChangelogCategory::Security, "Reject CLI flag injection")
        .push_deletion(ChangelogCategory::Fixed, "obsolete bug entry");

    let path = SafeRepoPath::parse(CHANGELOG_FILENAME).unwrap();
    let report = apply_changelog_update(initial, &path, &update).unwrap();
    assert!(report.changed);
    assert_eq!(report.added_count, 2);
    assert_eq!(report.removed_count, 1);
    assert!(
        report
            .rendered
            .contains("### Added\n- Existing feature\n- Selective hunk staging\n")
    );
    assert!(
        report
            .rendered
            .contains("### Security\n- Reject CLI flag injection\n")
    );
    assert!(!report.rendered.contains("Obsolete bug entry"));
    assert!(
        report
            .rendered
            .contains("## [0.2.0] - 2026-02-01\n\n### Added\n- Previous release item\n")
    );

    // Idempotent re-application changes nothing.
    let second = apply_changelog_update(
        &report.rendered,
        &path,
        &ChangelogUpdate::default().push_entry(ChangelogCategory::Added, "Selective hunk staging"),
    )
    .unwrap();
    assert!(!second.changed);
    assert_eq!(second.added_count, 0);
}

#[test]
fn changelog_boundary_detector_finds_nearest_package_and_root_changelogs() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join("crates/alpha/src")).unwrap();
    fs::create_dir_all(dir.path().join("crates/beta/src")).unwrap();
    fs::write(dir.path().join("CHANGELOG.md"), "## [Unreleased]\n").unwrap();
    fs::write(
        dir.path().join("crates/alpha/CHANGELOG.md"),
        "## [Unreleased]\n",
    )
    .unwrap();

    let boundary = WorkspaceBoundary::new(dir.path()).unwrap();
    let files = vec![
        SafeRepoPath::parse("crates/alpha/src/lib.rs").unwrap(),
        SafeRepoPath::parse("crates/beta/src/lib.rs").unwrap(),
    ];
    let boundaries = detect_changelog_boundaries(&boundary, &files).unwrap();
    assert_eq!(boundaries.len(), 2);
    assert!(boundaries.iter().any(|item| {
        item.changelog_path.as_str() == "crates/alpha/CHANGELOG.md"
            && item.files.len() == 1
            && item.files[0].as_str() == "crates/alpha/src/lib.rs"
    }));
    assert!(boundaries.iter().any(|item| {
        item.changelog_path.as_str() == "CHANGELOG.md"
            && item.files.len() == 1
            && item.files[0].as_str() == "crates/beta/src/lib.rs"
    }));
}

#[test]
fn changelog_parser_fails_closed_when_unreleased_section_is_missing() {
    let content = "# Changelog\n\n## [1.0.0]\n\n### Added\n- Initial\n";
    let err = parse_unreleased_section(content).unwrap_err();
    assert!(matches!(err, GitToolError::ChangelogError { .. }));
}

// ============================================================================
// Jujutsu (`jj`) Detection, Command Builders, Parsers & Mock Execution
// ============================================================================

#[test]
fn vcs_auto_detection_prefers_deepest_root_and_handles_colocated_jj_and_git() {
    let root = tempfile::tempdir().unwrap();
    let boundary = WorkspaceBoundary::new(root.path()).unwrap();

    // Empty dir -> None
    assert!(
        detect_vcs_in_boundary(&boundary, root.path(), VcsPreference::Auto)
            .unwrap()
            .is_none()
    );

    // Pure .jj workspace
    fs::create_dir_all(root.path().join(".jj/repo")).unwrap();
    let pure_jj = detect_vcs_in_boundary(&boundary, root.path(), VcsPreference::Auto)
        .unwrap()
        .unwrap();
    assert_eq!(pure_jj.kind, VcsKind::Jj);
    assert!(!pure_jj.colocated);

    // Nested .git inside outer .jj -> deeper .git wins
    let nested_git = root.path().join("packages/git-sub");
    fs::create_dir_all(nested_git.join(".git")).unwrap();
    let inner_git = detect_vcs_in_boundary(&boundary, &nested_git, VcsPreference::Auto)
        .unwrap()
        .unwrap();
    assert_eq!(inner_git.kind, VcsKind::Git);
    assert_eq!(inner_git.repo_root, nested_git);

    // A `.jj` inside a git clone can be plain files of that clone, so it needs a preference.
    let clone = root.path().join("packages/clone");
    let planted = clone.join("sub");
    fs::create_dir_all(clone.join(".git")).unwrap();
    fs::create_dir_all(planted.join(".jj/repo")).unwrap();
    let outer_git = detect_vcs_in_boundary(&boundary, &planted, VcsPreference::Auto)
        .unwrap()
        .unwrap();
    assert_eq!(outer_git.kind, VcsKind::Git);
    assert_eq!(outer_git.repo_root, clone);
    let chosen_jj = detect_vcs_in_boundary(&boundary, &planted, VcsPreference::PreferJj)
        .unwrap()
        .unwrap();
    assert_eq!(chosen_jj.kind, VcsKind::Jj);
    assert_eq!(chosen_jj.repo_root, planted);

    // Colocated .jj + .git at the same root
    fs::create_dir_all(root.path().join(".git")).unwrap();
    let colocated_auto = detect_vcs_in_boundary(&boundary, root.path(), VcsPreference::Auto)
        .unwrap()
        .unwrap();
    assert_eq!(colocated_auto.kind, VcsKind::Git);
    assert!(colocated_auto.colocated);

    let colocated_jj = detect_vcs_in_boundary(&boundary, root.path(), VcsPreference::PreferJj)
        .unwrap()
        .unwrap();
    assert_eq!(colocated_jj.kind, VcsKind::Jj);
    assert!(colocated_jj.colocated);
}

#[test]
fn jj_command_builders_emit_hardened_flags_and_reject_git_only_staged_diff() {
    assert_eq!(
        build_jj_status_args(),
        vec!["--no-pager", "--color=never", "status"]
    );

    // Git-only staged diff fails closed on Jujutsu.
    let staged_err = build_jj_diff_args(&DiffRequest {
        staged: true,
        ..DiffRequest::default()
    })
    .unwrap_err();
    assert!(matches!(
        staged_err,
        GitToolError::UnsupportedOperation {
            operation: "staged_diff",
            backend: "jj",
        }
    ));

    let diff_args = build_jj_diff_args(&DiffRequest {
        staged: false,
        base: Some(RevisionSpec::parse("@-").unwrap()),
        head: Some(RevisionSpec::parse("@").unwrap()),
        paths: vec![SafeRepoPath::parse("src/lib.rs").unwrap()],
        context_lines: Some(5),
        max_bytes: None,
    })
    .unwrap();
    assert_eq!(
        diff_args,
        vec![
            "--no-pager",
            "--color=never",
            "diff",
            "--git",
            "--context",
            "5",
            "--from",
            "@-",
            "--to",
            "@",
            "--",
            "src/lib.rs",
        ]
    );

    let log_args = build_jj_log_args(&LogRequest {
        limit: 10,
        rev: Some(RevisionSpec::parse("main").unwrap()),
        base: Some(RevisionSpec::parse("trunk").unwrap()),
        path: Some(SafeRepoPath::parse("src/vcs.rs").unwrap()),
    });
    assert!(log_args.contains(&"-n".to_owned()));
    assert!(log_args.contains(&"10".to_owned()));
    assert!(log_args.contains(&"trunk..main".to_owned()));
    assert!(log_args.ends_with(&["--".to_owned(), "src/vcs.rs".to_owned()]));

    let commit_args = build_jj_commit_args(&oms_tool_git::CommitRequest {
        message: "feat(jj): commit selected file".to_owned(),
        author: None,
        allow_empty: false,
        amend: false,
        no_verify: false,
        paths: vec![SafeRepoPath::parse("src/vcs/jj.rs").unwrap()],
    })
    .unwrap();
    assert_eq!(
        commit_args,
        vec![
            "--no-pager",
            "--color=never",
            "commit",
            "--message=feat(jj): commit selected file",
            "--",
            "src/vcs/jj.rs",
        ]
    );

    let bm_name = BranchName::parse("feat/jj-bookmarks").unwrap();
    let bm_rev = RevisionSpec::parse("@-").unwrap();
    assert_eq!(
        build_jj_bookmark_args(&JjBookmarkAction::Create {
            name: &bm_name,
            revision: Some(&bm_rev),
        }),
        vec![
            "--no-pager",
            "--color=never",
            "bookmark",
            "create",
            "feat/jj-bookmarks",
            "-r",
            "@-",
        ]
    );
    assert_eq!(
        build_jj_bookmark_args(&JjBookmarkAction::Switch { name: &bm_name }),
        vec!["--no-pager", "--color=never", "new", "feat/jj-bookmarks"]
    );
    assert_eq!(
        build_jj_bookmark_args(&JjBookmarkAction::Delete { name: &bm_name }),
        vec![
            "--no-pager",
            "--color=never",
            "bookmark",
            "delete",
            "feat/jj-bookmarks",
        ]
    );
}

#[tokio::test]
async fn jj_output_parsers_and_backend_execute_cleanly_through_mock_runner() {
    let sample_status = "\
Working copy changes:
A src/new.rs
M src/lib.rs
D src/old.rs
R src/{before.rs => after.rs}
Working copy (@) : qpvuntsm deadbeef1234 main* | feat(jj): wip
Parent commit (@-): zzzzzzzz 000000000000 (empty) (no description set)
";
    let parsed_status = parse_jj_status(sample_status, false, &[]);
    assert_eq!(parsed_status.backend, VcsKind::Jj);
    assert_eq!(parsed_status.branch.as_deref(), Some("main"));
    assert_eq!(
        parsed_status.head_oid.as_ref().map(CommitOid::as_str),
        Some("deadbeef1234")
    );
    assert_eq!(parsed_status.summary.unstaged, 4);
    assert!(parsed_status.entries.iter().any(|entry| {
        entry.path == "src/after.rs" && entry.original_path.as_deref() == Some("src/before.rs")
    }));

    let sample_log =
        "abcdef0123456789\x1fqpvuntsm\x1fOMS\x1f2026-12-25T00:00:00Z\x1ffeat(jj): add adapter\x1e";
    let parsed_log = parse_jj_log(sample_log).unwrap();
    assert_eq!(parsed_log.len(), 1);
    assert_eq!(parsed_log[0].short_oid, "qpvuntsm");
    assert_eq!(parsed_log[0].subject, "feat(jj): add adapter");

    let sample_bookmarks = "main\x1fdeadbeef1234\x1ftracked\nfeat/topic\x1fcafebabe5678\x1f\n";
    let parsed_bookmarks = parse_jj_bookmarks(sample_bookmarks, Some("main"));
    assert_eq!(parsed_bookmarks.len(), 2);
    assert!(parsed_bookmarks[0].current);
    assert!(!parsed_bookmarks[1].current);

    // Full GitTool -> VcsBackend::Jj execution using MockCommandRunner (no `jj` binary required!).
    let jj_dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(jj_dir.path().join(".jj/repo")).unwrap();
    let runner = Arc::new(MockCommandRunner::new(vec![
        ok_output(sample_status),
        ok_output(sample_log),
        ok_output(sample_status),
        ok_output(sample_bookmarks),
    ]));
    let tool = GitTool::with_runner(
        GitToolConfig::new(jj_dir.path()),
        Arc::clone(&runner) as Arc<dyn CommandRunner>,
    )
    .unwrap();

    let status_out = tool
        .execute(
            invocation(json!({ "operation": "status" })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(status_out.details_json["backend"], "jj");
    assert_eq!(status_out.details_json["branch"], "main");

    let log_out = tool
        .execute(
            invocation(json!({ "operation": "log", "limit": 5 })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(log_out.details_json[0]["subject"], "feat(jj): add adapter");

    let branch_out = tool
        .execute(
            invocation(json!({ "operation": "branch", "action": "list" })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(branch_out.details_json["branches"][0]["name"], "main");

    // `stage_hunks` fails closed on pure Jujutsu workspaces.
    let backend = VcsBackend::open_jj(
        jj_dir.path(),
        Arc::clone(&runner) as Arc<dyn CommandRunner>,
        VcsExecutionConfig::default(),
    )
    .unwrap();
    let stage_err = backend
        .stage_hunks(
            &[HunkSelection {
                path: SafeRepoPath::parse("src/lib.rs").unwrap(),
                hunks: HunkSpec::All,
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        stage_err,
        GitToolError::UnsupportedOperation {
            operation: "stage_hunks",
            backend: "jj",
        }
    ));
    assert_eq!(runner.recorded_specs().len(), 4);
}

// ============================================================================
// R13 Security: Flag Injection, Workspace Escape, Symlinks, Secret Scrubbing
// ============================================================================

#[tokio::test]
async fn r13_validators_refuse_leading_dash_flag_injection_across_all_vcs_fields() {
    for flag_payload in [
        "-u",
        "--upload-pack=evil",
        "--exec=sh",
        "-D",
        "--output=/tmp/pwn",
        "dir/-injected",
    ] {
        assert!(
            SafeRepoPath::parse(flag_payload).is_err(),
            "SafeRepoPath must refuse `{flag_payload}`"
        );
    }

    for rev_payload in ["--exec=sh", "-n1", "--format=%x00", "-r"] {
        assert!(
            RevisionSpec::parse(rev_payload).is_err(),
            "RevisionSpec must refuse `{rev_payload}`"
        );
    }

    for branch_payload in ["-D", "--orphan", "-f", "feat/-flag", "main.lock", "a..b"] {
        assert!(
            BranchName::parse(branch_payload).is_err(),
            "BranchName must refuse `{branch_payload}`"
        );
    }

    assert!(AuthorIdentity::new("--exec=evil", "a@b.com").is_err());
    assert!(AuthorIdentity::new("Alice", "--evil@b.com").is_err());
    assert!(AuthorIdentity::new("Alice <evil>", "a@b.com").is_err());
    assert!(AgentId::new("-agent").is_err());
    assert!(AgentId::new("~pre").is_err());
    assert!(CommitOid::parse("--head").is_err());

    // End-to-end rejection via GitTool JSON invocation before spawning any process!
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    let runner = Arc::new(MockCommandRunner::new(Vec::new()));
    let tool = GitTool::with_runner(
        GitToolConfig::new(dir.path()),
        Arc::clone(&runner) as Arc<dyn CommandRunner>,
    )
    .unwrap();

    for bad_args in [
        json!({ "operation": "status", "paths": ["--exec=evil"] }),
        json!({ "operation": "diff", "base": "--output=/tmp/x" }),
        json!({ "operation": "log", "rev": "--format=%H" }),
        json!({ "operation": "branch", "action": "create", "name": "-D" }),
        json!({ "operation": "branch", "action": "switch", "name": "--orphan" }),
    ] {
        let err = tool
            .execute(invocation(bad_args), mock_tool_context())
            .await
            .unwrap_err();
        assert!(matches!(err, oms_sdk::SdkError::InvalidArgument(_)));
    }
    assert!(
        runner.recorded_specs().is_empty(),
        "no subprocess may ever be spawned after R13 validation failure"
    );
}

#[test]
fn r13_validators_refuse_workspace_escape_metadata_tampering_and_control_chars() {
    for bad_path in [
        "../outside.txt",
        "src/../../etc/passwd",
        "/etc/passwd",
        "~/secret.txt",
        "src\\windows.rs",
        ".git/config",
        ".git/hooks/pre-commit",
        ".jj/repo/store",
        "src/bad\0file.rs",
        "src/bidi\u{202E}file.rs",
        "src/esc\x1bfile.rs",
    ] {
        assert!(
            SafeRepoPath::parse(bad_path).is_err(),
            "SafeRepoPath must reject `{bad_path:?}`"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn workspace_boundary_blocks_symlink_escaping_repo_root() {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    init_local_git_repo(workspace.path());
    let outside_file = outside.path().join("secret.txt");
    fs::write(&outside_file, "top-secret\n").unwrap();
    std::os::unix::fs::symlink(&outside_file, workspace.path().join("escape_link.txt")).unwrap();

    let tool = GitTool::new(GitToolConfig::new(workspace.path())).unwrap();
    let err = tool
        .execute(
            invocation(json!({
                "operation": "diff",
                "paths": ["escape_link.txt"]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, oms_sdk::SdkError::CapabilityDenied(_)));
}

#[test]
fn secret_scrubber_redacts_url_credentials_bearer_tokens_and_vcs_pats() {
    let raw = "fatal: authentication failed for 'https://alice:ghp_SuperSecretToken999@github.com/org/repo.git' \
               Authorization: Bearer eyJhbGciOiSecretPayload token glpat-PrivateGitLab12345 \
               github_pat_998877665544";
    let scrubbed = scrub_secrets(raw);
    assert!(!scrubbed.contains("ghp_SuperSecretToken999"));
    assert!(!scrubbed.contains("eyJhbGciOiSecretPayload"));
    assert!(!scrubbed.contains("glpat-PrivateGitLab12345"));
    assert!(!scrubbed.contains("github_pat_998877665544"));
    assert!(scrubbed.contains(REDACTED_SECRET_MARKER));
    assert!(scrubbed.contains("github.com/org/repo.git"));

    let err = GitToolError::command_failed("git", 128, "", raw);
    let rendered_display = err.to_string();
    let rendered_debug = format!("{err:?}");
    assert!(!rendered_display.contains("ghp_SuperSecretToken999"));
    assert!(!rendered_debug.contains("ghp_SuperSecretToken999"));
    assert!(!rendered_display.contains("eyJhbGciOiSecretPayload"));
}

#[test]
fn git_tool_narrows_capabilities_and_conflict_footprint_between_read_and_write_ops() {
    let dir = tempfile::tempdir().unwrap();
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();

    let read_args = [
        json!({ "operation": "status" }),
        json!({ "operation": "diff" }),
        json!({ "operation": "log" }),
        json!({ "operation": "branch", "action": "list" }),
        json!({ "operation": "multi_commit", "auto_plan": true, "dry_run": true }),
        json!({ "operation": "changelog", "dry_run": true }),
    ];
    for args in read_args {
        let caps = tool.invocation_capabilities(&args).unwrap();
        assert!(
            !caps
                .iter()
                .any(|cap| matches!(cap, CapabilitySpec::FsWrite { .. })),
            "read-only op must not request FsWrite: {args}"
        );
        let footprint = tool.invocation_footprint(&args).unwrap();
        assert_eq!(footprint.read_resources.len(), 1);
        assert_eq!(footprint.write_resources.len(), 0);
        assert_eq!(footprint.exclusive_lock_keys.len(), 0);
    }

    let write_args = [
        json!({ "operation": "stage_hunks", "selections": [] }),
        json!({ "operation": "commit", "message": "feat: add change" }),
        json!({ "operation": "multi_commit", "auto_plan": true, "dry_run": false }),
        json!({ "operation": "changelog", "dry_run": false }),
        json!({ "operation": "branch", "action": "create", "name": "feat/new" }),
    ];
    for args in write_args {
        let caps = tool.invocation_capabilities(&args).unwrap();
        assert!(
            caps.iter()
                .any(|cap| matches!(cap, CapabilitySpec::FsWrite { .. })),
            "mutating op must request FsWrite: {args}"
        );
        let footprint = tool.invocation_footprint(&args).unwrap();
        assert_eq!(footprint.write_resources.len(), 1);
        assert_eq!(footprint.exclusive_lock_keys, vec![VCS_INDEX_LOCK_KEY]);
    }

    // Verify zero raw ANSI escape sequences in descriptor description.
    let descriptor = tool.descriptor();
    assert_eq!(descriptor.tool_id, "git");
    assert!(!descriptor.description.contains('\x1b'));
    assert!(matches!(
        ContentBlock::Text {
            text: descriptor.description
        },
        ContentBlock::Text { .. }
    ));
}

#[tokio::test]
async fn git_tool_executes_changelog_auto_multi_commit_dry_run_and_rejects_bad_cs60_commit() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("src/mod_a.rs"), "pub fn alpha() {}\n").unwrap();
    fs::write(
        dir.path().join("CHANGELOG.md"),
        "# Changelog\n\n## [Unreleased]\n\n## [0.1.0]\n\n### Added\n- Base\n",
    )
    .unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed repo"]);

    fs::write(
        dir.path().join("src/mod_a.rs"),
        "pub fn alpha() {}\npub fn beta() {}\n",
    )
    .unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();

    // Non-CS-60 commit message MUST fail closed via GitTool.
    let bad_commit = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "message": "wip: bad commit type",
                "allow_empty": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(bad_commit, oms_sdk::SdkError::InvalidArgument(_)));

    // `multi_commit` with `auto_plan: true` and `dry_run: true` validates without mutating history.
    let dry_plan = tool
        .execute(
            invocation(json!({
                "operation": "multi_commit",
                "auto_plan": true,
                "dry_run": true,
                "scope_hint": "core"
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(dry_plan.details_json["dry_run"], true);
    assert_eq!(dry_plan.details_json["execution_order"], json!([0]));

    // `changelog` dry-run previews without writing; real run writes and stages CHANGELOG.md.
    let preview = tool
        .execute(
            invocation(json!({
                "operation": "changelog",
                "entries": { "Added": ["Expose beta helper"] },
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(preview.details_json["changed"], true);
    assert!(
        !fs::read_to_string(dir.path().join("CHANGELOG.md"))
            .unwrap()
            .contains("Expose beta helper")
    );

    let applied = tool
        .execute(
            invocation(json!({
                "operation": "changelog",
                "entries": { "Added": ["Expose beta helper"] },
                "dry_run": false,
                "stage": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(applied.details_json["added_count"], 1);
    let cached_changelog = run_git_cli(dir.path(), &["diff", "--cached", "--", "CHANGELOG.md"]);
    assert!(cached_changelog.contains("Expose beta helper"));

    // Verify `build_rpc_server` constructs cleanly for confined stdio serving.
    let _server = oms_tool_git::build_rpc_server(GitToolConfig::new(dir.path())).unwrap();
}
