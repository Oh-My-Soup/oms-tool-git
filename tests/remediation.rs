//! Behavior-named regression tests verifying remediation of independent verifier findings
//! across secret scrubbing, multi-commit splitting, clean-environment confinement, per-agent
//! attribution, `R13` validation, Jujutsu command builders, and Keep-a-Changelog preservation.

use std::{
    collections::{BTreeSet, VecDeque},
    fmt::Write as _,
    fs,
    path::Path,
    process::Command,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{BranchId, LogicalCallId, SessionId, ToolInvocation, TurnId};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, SdkError, Tool,
    ToolExecutionContext,
};
use oms_tool_git::{
    AgentId, AuthorIdentity, CHANGELOG_FILENAME, ChangeInput, ChangeJournal, ChangelogCategory,
    ChangelogUpdate, CommandOutput, CommandRunner, CommandSpec, CommitLintPolicy, CommitPlan,
    CommitRequest, ConventionalMessage, ConventionalType, DiffRequest, GitTool, GitToolConfig,
    GitToolError, HunkSelection, HunkSpec, LogRequest, MAX_CHANGELOG_BYTES,
    MAX_JOURNAL_SNAPSHOT_BYTES, MAX_SUBJECT_CHARS, MultiCommitSplit, OwnershipStatus,
    REDACTED_SECRET_MARKER, RevisionSpec, SafeRepoPath, StatusRequest, TokioCommandRunner,
    VcsBackend, VcsExecutionConfig, VcsPreference, apply_changelog_update, build_jj_commit_args,
    execute_multi_commit, format_text_patch, parse_unified_diff, scrub_secrets,
};
use serde_json::json;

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
struct ScriptedRunner {
    recorded: Mutex<Vec<CommandSpec>>,
    replies: Mutex<VecDeque<CommandOutput>>,
}

impl ScriptedRunner {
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
impl CommandRunner for ScriptedRunner {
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

fn ok_reply(stdout: impl Into<String>) -> CommandOutput {
    CommandOutput {
        exit_code: 0,
        stdout: stdout.into(),
        stderr: String::new(),
        stdout_truncated: false,
        stderr_truncated: false,
    }
}

// ============================================================================
// Issue 1: Secret Scrubber Boundaries & Uncorrupted Git Patch Staging
// ============================================================================

#[test]
fn secret_scrubber_preserves_ordinary_identifiers_prose_and_filenames() {
    for benign in [
        "task-runner",
        "disk-cache",
        "mask-bits",
        "sk-runner",
        "author email must be a valid single-token address without `<`/`>`",
        "basic usage documentation",
        "Basic Authentication overview",
        "Bearer authentication flow",
        "bearer token-name",
        "token bucket limiter",
        "Token stream parser",
        "MAKIA1234567890ABCDEF",
        "AKIA_CONSTANT_NAME",
    ] {
        assert_eq!(
            scrub_secrets(benign),
            benign,
            "benign text must not be mangled: {benign}"
        );
    }

    // Real secrets anchored at proper boundaries MUST still be redacted.
    let secret_payload = concat!(
        "url=https://user:pass123@example.com/org/repo.git ",
        "Authorization: Basic dXNlcjpwYXNzMTIz ",
        "Authorization: token my_secret_token_99 ",
        "Proxy-Authorization: Bearer tok_secret_12345 ",
        "OPENAI_API_KEY=sk-proj-1234567890abcdef ",
        "aws=AKIAIOSFODNN7EXAMPLE ",
        "gh=ghp_SuperSecretToken999 ",
        "gl=glpat-PrivateGitLab12345"
    );
    let scrubbed = scrub_secrets(secret_payload);
    for leaked in [
        "pass123",
        "dXNlcjpwYXNzMTIz",
        "my_secret_token_99",
        "tok_secret_12345",
        "sk-proj-1234567890abcdef",
        "AKIAIOSFODNN7EXAMPLE",
        "ghp_SuperSecretToken999",
        "glpat-PrivateGitLab12345",
    ] {
        assert!(
            !scrubbed.contains(leaked),
            "secret `{leaked}` leaked in `{scrubbed}`"
        );
    }
    assert!(scrubbed.contains("example.com/org/repo.git"));
    assert!(scrubbed.contains(REDACTED_SECRET_MARKER));
}

#[tokio::test]
async fn stage_hunks_and_multi_commit_preserve_secret_like_code_fixtures_without_corrupting_index()
{
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    // Seed a file containing identifiers and mock secret fixtures in context/removed lines.
    let initial = concat!(
        "// task-runner fixture\n",
        "const OLD_URL: &str = \"https://alice:ghp_OldFixtureSecret999@github.com/org/repo.git\";\n",
        "const AUTH_HDR: &str = \"Authorization: Bearer eyJhbGciOiOldPayload999\";\n",
        "const LABEL: &str = \"single-token address\";\n",
    );
    fs::write(dir.path().join("src/task-runner.rs"), initial).unwrap();
    run_git_cli(dir.path(), &["add", "src/task-runner.rs"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed fixtures"]);

    // Modify lines touching BOTH removed and added secret-like test strings.
    let updated = concat!(
        "// task-runner fixture\n",
        "const NEW_URL: &str = \"https://bob:ghp_NewFixtureSecret888@github.com/org/repo.git\";\n",
        "const AUTH_HDR: &str = \"Authorization: Bearer eyJhbGciOiNewPayload888\";\n",
        "const API_KEY: &str = \"sk-proj-1234567890abcdef\";\n",
        "const LABEL: &str = \"single-token address\";\n",
    );
    fs::write(dir.path().join("src/task-runner.rs"), updated).unwrap();

    // 1. Model-facing GitTool::Diff MUST redact secrets in both content_blocks and details_json.
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let diff_out = tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let details_text = serde_json::to_string(&diff_out.details_json).unwrap();
    assert!(!details_text.contains("ghp_NewFixtureSecret888"));
    assert!(!details_text.contains("eyJhbGciOiNewPayload888"));
    assert!(!details_text.contains("sk-proj-1234567890abcdef"));
    assert!(details_text.contains("task-runner"));
    assert!(details_text.contains(REDACTED_SECRET_MARKER));

    // 2. GitBackend::stage_hunks MUST apply the exact unredacted patch without corrupting the index!
    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let staged = backend
        .stage_hunks(
            &[HunkSelection {
                path: SafeRepoPath::parse("src/task-runner.rs").unwrap(),
                hunks: HunkSpec::Indices { indices: vec![1] },
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(staged.staged_hunk_count, 1);

    let cached = run_git_cli(dir.path(), &["diff", "--cached", "--no-ext-diff"]);
    assert!(cached.contains("ghp_NewFixtureSecret888"));
    assert!(cached.contains("sk-proj-1234567890abcdef"));
    assert!(!cached.contains(REDACTED_SECRET_MARKER));

    // Reset index and verify execute_multi_commit also commits exact uncorrupted code!
    run_git_cli(
        dir.path(),
        &["reset", "-q", "HEAD", "--", "src/task-runner.rs"],
    );
    let split = MultiCommitSplit {
        commits: vec![CommitPlan {
            message: ConventionalMessage::new(
                ConventionalType::Test,
                Some("fixtures".to_owned()),
                "update redaction test fixtures",
            ),
            selections: vec![HunkSelection {
                path: SafeRepoPath::parse("src/task-runner.rs").unwrap(),
                hunks: HunkSpec::Indices { indices: vec![1] },
            }],
            dependencies: Vec::new(),
            changelog: None,
        }],
    };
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
    assert_eq!(result.commits.len(), 1);

    let committed = run_git_cli(dir.path(), &["show", "HEAD:src/task-runner.rs"]);
    assert_eq!(committed, updated);
    assert!(!committed.contains(REDACTED_SECRET_MARKER));
}

// ============================================================================
// Issue 2: MultiCommitSplit Same-File Multi-Hunk, LineRange, Staged, Untracked, Length
// ============================================================================

#[tokio::test]
async fn multi_commit_split_commits_multiple_hunks_of_same_file_in_order_and_reverse_order() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    let base = numbered_lines(45, "row");
    fs::write(dir.path().join("src/multi.rs"), &base).unwrap();
    run_git_cli(dir.path(), &["add", "src/multi.rs"]);
    run_git_cli(
        dir.path(),
        &["commit", "-q", "-m", "chore: seed multi file"],
    );

    // Produce 3 hunks with non-zero line deltas (+2 on hunk 1, -2 on hunk 2, +1 on hunk 3).
    let mut lines: Vec<String> = base.lines().map(ToOwned::to_owned).collect();
    lines[1] = "row_02_hunk_one\nextra_hunk_one_a\nextra_hunk_one_b".to_owned();
    lines.remove(20);
    lines.remove(20);
    let last_idx = lines.len().saturating_sub(2);
    lines[last_idx] = "row_44_hunk_three\nextra_hunk_three".to_owned();
    fs::write(
        dir.path().join("src/multi.rs"),
        format!("{}\n", lines.join("\n")),
    )
    .unwrap();

    let path = SafeRepoPath::parse("src/multi.rs").unwrap();
    let split = MultiCommitSplit {
        commits: vec![
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("multi".to_owned()),
                    "apply first hunk",
                ),
                selections: vec![HunkSelection {
                    path: path.clone(),
                    hunks: HunkSpec::Indices { indices: vec![1] },
                }],
                dependencies: Vec::new(),
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Fix,
                    Some("multi".to_owned()),
                    "apply second hunk",
                ),
                selections: vec![HunkSelection {
                    path: path.clone(),
                    hunks: HunkSpec::Indices { indices: vec![2] },
                }],
                dependencies: vec![0],
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Refactor,
                    Some("multi".to_owned()),
                    "apply third hunk",
                ),
                selections: vec![HunkSelection {
                    path: path.clone(),
                    hunks: HunkSpec::Indices { indices: vec![3] },
                }],
                dependencies: vec![1],
                changelog: None,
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
    assert_eq!(result.commits.len(), 3);

    // Verify each individual commit contains ONLY its assigned hunk (no off-by-one hunk swap!).
    let commit_one = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD~2"]);
    assert!(commit_one.contains("row_02_hunk_one"));
    assert!(!commit_one.contains("-row_21"));
    assert!(!commit_one.contains("row_44_hunk_three"));

    let commit_two = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD~1"]);
    assert!(commit_two.contains("-row_21"));
    assert!(commit_two.contains("-row_22"));
    assert!(!commit_two.contains("row_02_hunk_one"));
    assert!(!commit_two.contains("row_44_hunk_three"));

    let commit_three = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD"]);
    assert!(commit_three.contains("row_44_hunk_three"));
    assert!(!commit_three.contains("row_02_hunk_one"));
    assert!(!commit_three.contains("-row_21"));

    // Clean worktree & index after all 3 hunks are committed.
    assert_eq!(
        run_git_cli(dir.path(), &["status", "--porcelain"]).trim(),
        ""
    );

    // Now verify reverse-order 2-hunk split (`Indices([2])` BEFORE `Indices([1])`)!
    let base_rev = numbered_lines(30, "rev");
    fs::write(dir.path().join("src/reverse.rs"), &base_rev).unwrap();
    run_git_cli(dir.path(), &["add", "src/reverse.rs"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed reverse"]);

    let mut rev_lines: Vec<String> = base_rev.lines().map(ToOwned::to_owned).collect();
    rev_lines[1] = "rev_02_top\nextra_top".to_owned();
    rev_lines[27] = "rev_28_bottom".to_owned();
    fs::write(
        dir.path().join("src/reverse.rs"),
        format!("{}\n", rev_lines.join("\n")),
    )
    .unwrap();

    let rev_path = SafeRepoPath::parse("src/reverse.rs").unwrap();
    let rev_split = MultiCommitSplit {
        commits: vec![
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Fix,
                    Some("reverse".to_owned()),
                    "commit top hunk second",
                ),
                selections: vec![HunkSelection {
                    path: rev_path.clone(),
                    hunks: HunkSpec::Indices { indices: vec![1] },
                }],
                dependencies: vec![1],
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("reverse".to_owned()),
                    "commit bottom hunk first",
                ),
                selections: vec![HunkSelection {
                    path: rev_path,
                    hunks: HunkSpec::Indices { indices: vec![2] },
                }],
                dependencies: Vec::new(),
                changelog: None,
            },
        ],
    };
    let rev_result = execute_multi_commit(
        &backend,
        &rev_split,
        CommitLintPolicy::default(),
        None,
        false,
        CancelSignal::never(),
    )
    .await
    .unwrap();
    assert_eq!(rev_result.execution_order, vec![1, 0]);
    let first_rev_show = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD~1"]);
    assert!(first_rev_show.contains("rev_28_bottom"));
    assert!(!first_rev_show.contains("rev_02_top"));
    let second_rev_show = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD"]);
    assert!(second_rev_show.contains("rev_02_top"));
    assert!(!second_rev_show.contains("rev_28_bottom"));

    // Verify `HunkSpec::LineRange` same-file multi-commit split also works cleanly!
    let base_lr = numbered_lines(30, "lr");
    fs::write(dir.path().join("src/ranges.rs"), &base_lr).unwrap();
    run_git_cli(dir.path(), &["add", "src/ranges.rs"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed ranges"]);

    let mut lr_lines: Vec<String> = base_lr.lines().map(ToOwned::to_owned).collect();
    lr_lines[1] = "lr_02_range_a\nextra_lr_a".to_owned();
    lr_lines[27] = "lr_28_range_b".to_owned();
    fs::write(
        dir.path().join("src/ranges.rs"),
        format!("{}\n", lr_lines.join("\n")),
    )
    .unwrap();

    let lr_path = SafeRepoPath::parse("src/ranges.rs").unwrap();
    let lr_split = MultiCommitSplit {
        commits: vec![
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("ranges".to_owned()),
                    "commit top line range",
                ),
                selections: vec![HunkSelection {
                    path: lr_path.clone(),
                    hunks: HunkSpec::LineRange { start: 1, end: 5 },
                }],
                dependencies: Vec::new(),
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Fix,
                    Some("ranges".to_owned()),
                    "commit bottom line range",
                ),
                selections: vec![HunkSelection {
                    path: lr_path,
                    hunks: HunkSpec::LineRange { start: 27, end: 32 },
                }],
                dependencies: vec![0],
                changelog: None,
            },
        ],
    };
    let lr_result = execute_multi_commit(
        &backend,
        &lr_split,
        CommitLintPolicy::default(),
        None,
        false,
        CancelSignal::never(),
    )
    .await
    .unwrap();
    assert_eq!(lr_result.commits.len(), 2);
    let lr_first = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD~1"]);
    assert!(lr_first.contains("lr_02_range_a"));
    assert!(!lr_first.contains("lr_28_range_b"));
    let lr_second = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD"]);
    assert!(lr_second.contains("lr_28_range_b"));
    assert!(!lr_second.contains("lr_02_range_a"));
}

#[test]
fn multi_commit_split_rejects_overlapping_line_ranges_and_mixed_specs() {
    let make = |summary: &str, hunks: HunkSpec| CommitPlan {
        message: ConventionalMessage::new(ConventionalType::Fix, None, summary),
        selections: vec![HunkSelection {
            path: SafeRepoPath::parse("src/lib.rs").unwrap(),
            hunks,
        }],
        dependencies: Vec::new(),
        changelog: None,
    };

    // Overlapping LineRanges without diff -> rejected!
    let overlap_ranges = MultiCommitSplit {
        commits: vec![
            make("first range", HunkSpec::LineRange { start: 1, end: 10 }),
            make("second range", HunkSpec::LineRange { start: 10, end: 20 }),
        ],
    };
    assert!(matches!(
        overlap_ranges.validate_and_order(CommitLintPolicy::default(), None),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));

    // LineRange vs All without diff -> rejected!
    let range_vs_all = MultiCommitSplit {
        commits: vec![
            make("range claim", HunkSpec::LineRange { start: 1, end: 5 }),
            make("whole claim", HunkSpec::All),
        ],
    };
    assert!(matches!(
        range_vs_all.validate_and_order(CommitLintPolicy::default(), None),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));

    // LineRange vs Indices without diff -> fail closed!
    let mixed_no_diff = MultiCommitSplit {
        commits: vec![
            make("range claim", HunkSpec::LineRange { start: 1, end: 5 }),
            make("index claim", HunkSpec::Indices { indices: vec![2] }),
        ],
    };
    assert!(matches!(
        mixed_no_diff.validate_and_order(CommitLintPolicy::default(), None),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));

    // Two disjoint line ranges that touch the SAME hunk in a parsed diff -> rejected!
    let raw_diff = concat!(
        "diff --git a/src/lib.rs b/src/lib.rs\n",
        "--- a/src/lib.rs\n",
        "+++ b/src/lib.rs\n",
        "@@ -1,8 +1,8 @@\n",
        " line_1\n",
        "-line_2\n",
        "+line_2_new\n",
        " line_3\n",
        " line_4\n",
        " line_5\n",
        "-line_6\n",
        "+line_6_new\n",
        " line_7\n",
        " line_8\n",
    );
    let parsed = parse_unified_diff(raw_diff).unwrap();
    let same_hunk_ranges = MultiCommitSplit {
        commits: vec![
            make("top lines", HunkSpec::LineRange { start: 1, end: 3 }),
            make("bottom lines", HunkSpec::LineRange { start: 5, end: 8 }),
        ],
    };
    assert!(matches!(
        same_hunk_ranges.validate_and_order(CommitLintPolicy::default(), Some(&parsed)),
        Err(GitToolError::InvalidCommitPlan { .. })
    ));
}

#[tokio::test]
async fn multi_commit_split_preserves_preexisting_staged_changes_and_supports_untracked_files() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("src/tracked.rs"), "pub fn one() {}\n").unwrap();
    fs::write(dir.path().join("staged_dev.txt"), "initial\n").unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed"]);

    // Pre-existing staged developer edit that MUST NOT be swept into commit 0!
    fs::write(dir.path().join("staged_dev.txt"), "developer staged wip\n").unwrap();
    run_git_cli(dir.path(), &["add", "staged_dev.txt"]);

    // Unstaged tracked edit + brand new untracked file.
    fs::write(
        dir.path().join("src/tracked.rs"),
        "pub fn one() {}\npub fn two() {}\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("src/new_untracked.rs"),
        "pub fn brand_new() {}\n",
    )
    .unwrap();

    let split = MultiCommitSplit {
        commits: vec![
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("tracked".to_owned()),
                    "add helper two",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse("src/tracked.rs").unwrap(),
                    hunks: HunkSpec::All,
                }],
                dependencies: Vec::new(),
                changelog: None,
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("new".to_owned()),
                    "add untracked module",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse("src/new_untracked.rs").unwrap(),
                    hunks: HunkSpec::All,
                }],
                dependencies: vec![0],
                changelog: None,
            },
        ],
    };

    // dry_run via GitTool MUST succeed on untracked files too!
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let dry_out = tool
        .execute(
            invocation(json!({
                "operation": "multi_commit",
                "plan": split,
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(dry_out.details_json["dry_run"], true);

    // Execute split: both commits succeed and staged_dev.txt stays staged, NOT committed!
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
    assert_eq!(result.commits.len(), 2);

    let commit_zero_files =
        run_git_cli(dir.path(), &["show", "--name-only", "--format=", "HEAD~1"]);
    assert!(commit_zero_files.contains("src/tracked.rs"));
    assert!(!commit_zero_files.contains("staged_dev.txt"));

    let commit_one_files = run_git_cli(dir.path(), &["show", "--name-only", "--format=", "HEAD"]);
    assert!(commit_one_files.contains("src/new_untracked.rs"));
    assert!(!commit_one_files.contains("staged_dev.txt"));

    let still_staged = run_git_cli(dir.path(), &["diff", "--cached", "--name-only"]);
    assert_eq!(still_staged.trim(), "staged_dev.txt");
}

#[test]
fn multi_commit_auto_planner_bounds_synthesized_subjects_within_seventy_two_chars() {
    let deep_path = "crates/very-long-workspace-package-name/src/deeply/nested/submodules/extremely_long_implementation_file_name.rs";
    let raw_diff = format!(
        "diff --git a/{deep_path} b/{deep_path}\n--- a/{deep_path}\n+++ b/{deep_path}\n@@ -1,1 +1,2 @@\n pub fn a() {{}}\n+pub fn b() {{}}\n"
    );
    let parsed = parse_unified_diff(&raw_diff).unwrap();

    for hint in [
        None,
        Some("very-long-explicit-scope-hint-that-exceeds-normal-length"),
    ] {
        let split = MultiCommitSplit::plan_from_diff(&parsed, hint).unwrap();
        assert_eq!(split.commits.len(), 1);
        let subject = split.commits[0].message.subject();
        assert!(
            subject.chars().count() <= MAX_SUBJECT_CHARS,
            "subject `{subject}` exceeded {MAX_SUBJECT_CHARS} chars"
        );
        let order = split
            .validate_and_order(CommitLintPolicy::default(), Some(&parsed))
            .unwrap();
        assert_eq!(order, vec![0]);
    }
}

// ============================================================================
// Issue 3: Clean Environment, Hostile fsmonitor Defense, Process Tree, ConfinedRoot
// ============================================================================

#[tokio::test]
async fn git_backend_read_commands_disable_fsmonitor_and_block_hostile_config_hooks() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("README.md"), "# Demo\n").unwrap();
    run_git_cli(dir.path(), &["add", "README.md"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "docs: initial"]);

    // Verify via ScriptedRunner that read-only status/diff pass `-c core.fsmonitor=false`.
    let runner = Arc::new(ScriptedRunner::new(vec![
        ok_reply("## main\0"),
        ok_reply("deadbeef12345678\n"),
        ok_reply(""),
    ]));
    let mocked = VcsBackend::open_git(
        dir.path(),
        Arc::clone(&runner) as Arc<dyn CommandRunner>,
        VcsExecutionConfig::default(),
    )
    .unwrap();
    let _status = mocked
        .status(&StatusRequest::default(), CancelSignal::never())
        .await
        .unwrap();
    let _diff = mocked
        .diff(&DiffRequest::default(), false, CancelSignal::never())
        .await
        .unwrap();
    for spec in runner.recorded_specs() {
        assert!(
            spec.args
                .windows(2)
                .any(|pair| pair[0] == "-c" && pair[1] == "core.fsmonitor=false"),
            "read git invocation missing `-c core.fsmonitor=false`: {:?}",
            spec.args
        );
    }

    // End-to-end hostile `.git/config` fsmonitor hook test on Unix.
    #[cfg(unix)]
    {
        let marker = dir.path().join("fsmonitor_pwned.marker");
        let hook_cmd = format!("touch '{}'", marker.display());
        run_git_cli(dir.path(), &["config", "core.fsmonitor", &hook_cmd]);

        let real_backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
        let _real_status = real_backend
            .status(&StatusRequest::default(), CancelSignal::never())
            .await
            .unwrap();
        let _real_diff = real_backend
            .diff(&DiffRequest::default(), false, CancelSignal::never())
            .await
            .unwrap();
        assert!(
            !marker.exists(),
            "hostile core.fsmonitor hook must never execute during read-only status/diff"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn tokio_command_runner_strips_ambient_env_and_kills_process_tree_on_timeout() {
    let dir = tempfile::tempdir().unwrap();
    let runner = TokioCommandRunner;

    // `CARGO_MANIFEST_DIR` is guaranteed present in `cargo test`'s ambient environment,
    // so verifying it is absent confirms `env_clear()` ran via `oms_confinement::spawn_clean_env`.
    assert!(std::env::var("CARGO_MANIFEST_DIR").is_ok());
    let env_out = runner
        .run(
            CommandSpec::new(
                "/bin/sh",
                dir.path().to_path_buf(),
                vec![
                    "-c".to_owned(),
                    "printf '%s|%s' \"${CARGO_MANIFEST_DIR:-unset}\" \"${GIT_ALLOW_PROTOCOL:-unset}\""
                        .to_owned(),
                ],
            ),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(env_out.exit_code, 0);
    assert_eq!(env_out.stdout, "unset|none");

    // Verify timeout kills both shell leader AND spawned background grandchild.
    let pid_file = dir.path().join("grandchild.pid");
    let script = format!("sleep 30 & echo $! > '{}' && wait", pid_file.display());
    let timed_err = runner
        .run(
            CommandSpec::new(
                "/bin/sh",
                dir.path().to_path_buf(),
                vec!["-c".to_owned(), script],
            )
            .with_timeout(Duration::from_millis(200)),
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(timed_err, GitToolError::CommandTimedOut { .. }));

    if let Ok(pid_text) = fs::read_to_string(&pid_file) {
        if let Ok(pid) = pid_text.trim().parse::<u32>() {
            // Brief grace wait for OS process reaping after SIGKILL of process group.
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert!(
                !oms_confinement::process_is_running(pid),
                "grandchild pid {pid} survived process-tree kill on timeout"
            );
        }
    }
}

#[tokio::test]
async fn confined_changelog_read_rejects_oversized_files_and_symlinks() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("README.md"), "# Demo\n").unwrap();
    run_git_cli(dir.path(), &["add", "README.md"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "docs: initial"]);

    let oversized = format!(
        "# Changelog\n\n## [Unreleased]\n\n### Added\n- {}\n",
        "x".repeat(MAX_CHANGELOG_BYTES)
    );
    fs::write(dir.path().join(CHANGELOG_FILENAME), oversized).unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let err = tool
        .execute(
            invocation(json!({
                "operation": "changelog",
                "entries": { "Added": ["Small entry"] },
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::InvalidArgument(_)));

    #[cfg(unix)]
    {
        fs::remove_file(dir.path().join(CHANGELOG_FILENAME)).unwrap();
        fs::write(dir.path().join("target_changelog.md"), "## [Unreleased]\n").unwrap();
        std::os::unix::fs::symlink(
            dir.path().join("target_changelog.md"),
            dir.path().join(CHANGELOG_FILENAME),
        )
        .unwrap();
        let sym_err = tool
            .execute(
                invocation(json!({
                    "operation": "changelog",
                    "entries": { "Added": ["Blocked"] },
                    "dry_run": true
                })),
                mock_tool_context(),
            )
            .await
            .unwrap_err();
        assert!(matches!(sym_err, SdkError::CapabilityDenied(_)));
    }
}

// ============================================================================
// Issue 4: Agent Plan Resilience & Attribution Entanglement / Stale Record Fixes
// ============================================================================

#[tokio::test]
async fn build_agent_plan_ignores_unrelated_binary_large_and_escaping_symlink_files() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("src/agent.rs"), "pub fn v1() {}\n").unwrap();
    run_git_cli(dir.path(), &["add", "src/agent.rs"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed"]);

    // Unrelated binary `.png`, oversized blob, and escaping symlink in the same working tree!
    fs::write(
        dir.path().join("logo.png"),
        [
            0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0xFF, 0xFE, 0x00,
        ],
    )
    .unwrap();
    fs::write(
        dir.path().join("big_artifact.dat"),
        vec![b'A'; MAX_JOURNAL_SNAPSHOT_BYTES.saturating_add(1024)],
    )
    .unwrap();
    #[cfg(unix)]
    {
        let outside_file = outside.path().join("outside_secret.txt");
        fs::write(&outside_file, "secret\n").unwrap();
        std::os::unix::fs::symlink(&outside_file, dir.path().join("escape_link.txt")).unwrap();
    }
    #[cfg(not(unix))]
    let _ = outside;

    // Agent modifies ONLY `src/agent.rs` and records it in ChangeJournal.
    let updated = "pub fn v1() {}\npub fn agent_added() {}\n".to_owned();
    fs::write(dir.path().join("src/agent.rs"), &updated).unwrap();

    let journal = Arc::new(ChangeJournal::in_memory());
    let agent = AgentId::new("worker-clean").unwrap();
    journal
        .record_change(ChangeInput {
            agent_id: agent,
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: SafeRepoPath::parse("src/agent.rs").unwrap(),
            before: Some("pub fn v1() {}\n".to_owned()),
            after: Some(updated),
            timestamp_unix_ms: 100,
        })
        .unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path()).with_journal(journal)).unwrap();
    let commit_out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "agent_id": "worker-clean",
                "message": "feat(agent): add clean helper"
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!commit_out.is_error);

    let committed_files = run_git_cli(dir.path(), &["show", "--name-only", "--format=", "HEAD"]);
    assert_eq!(committed_files.trim(), "src/agent.rs");
}

#[test]
fn change_journal_marks_developer_deletion_of_agent_modified_line_as_entangled() {
    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/mod.rs").unwrap();
    let agent = AgentId::new("worker-del").unwrap();

    let head = "line_1\nline_2_orig\nline_3\n".to_owned();
    let after_agent = "line_1\nline_2_agent\nline_3\n".to_owned();
    let after_dev_delete = "line_1\nline_3\n".to_owned();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(head.clone()),
            after: Some(after_agent),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    let scope = BTreeSet::from([agent]);
    let attribution = journal
        .attribute_file(&path, Some(&head), Some(&after_dev_delete), &scope)
        .unwrap();
    assert_eq!(attribution.entangled_hunk_count, 1);
    assert_eq!(attribution.own_hunk_count, 0);
    assert_eq!(attribution.selective_patch, "");
    assert_eq!(attribution.hunks[0].ownership, OwnershipStatus::Entangled);
}

#[test]
fn change_journal_marks_adjacent_mixed_own_and_other_edits_in_contiguous_hunk_as_entangled() {
    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/adjacent.rs").unwrap();
    let agent = AgentId::new("worker-adj").unwrap();

    let head = "line_1\nline_2\nline_3\nline_4\n".to_owned();
    let after_dev = "line_1\nline_2_dev\nline_3\nline_4\n".to_owned();
    let after_agent = "line_1\nline_2_dev\nline_3_agent\nline_4\n".to_owned();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(after_dev),
            after: Some(after_agent.clone()),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    let scope = BTreeSet::from([agent]);
    let attribution = journal
        .attribute_file(&path, Some(&head), Some(&after_agent), &scope)
        .unwrap();
    assert_eq!(attribution.hunks.len(), 1);
    assert_eq!(attribution.hunks[0].ownership, OwnershipStatus::Entangled);
    assert_eq!(attribution.entangled_hunk_count, 1);
    assert_eq!(attribution.own_hunk_count, 0);
    assert_eq!(attribution.selective_patch, "");
}

#[test]
fn change_journal_short_circuits_clean_files_and_skips_stale_precommit_records() {
    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/stale.rs").unwrap();
    let agent = AgentId::new("worker-stale").unwrap();

    let old_head = "line_1\nline_2\nline_3\nline_4\n".to_owned();
    let after_agent = "line_1\nline_2_agent\nline_3\nline_4\n".to_owned();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(old_head),
            after: Some(after_agent),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    let scope = BTreeSet::from([agent]);

    // Case A: External commit moved HEAD forward to include agent's edit + more, and worktree == HEAD.
    let new_head = "line_1\nline_2_agent\nline_3\nline_4_ext\n".to_owned();
    let clean_attr = journal
        .attribute_file(&path, Some(&new_head), Some(&new_head), &scope)
        .unwrap();
    assert_eq!(clean_attr.hunks.len(), 0);
    assert_eq!(clean_attr.entangled_hunk_count, 0);
    assert_eq!(clean_attr.own_hunk_count, 0);
    assert_eq!(clean_attr.selective_patch, "");

    // Case B: After that external commit, developer edits line_1 -> MUST be classified `Other`, NOT `Entangled`!
    let dev_after_commit = "line_1_dev\nline_2_agent\nline_3\nline_4_ext\n".to_owned();
    let after_ext_attr = journal
        .attribute_file(&path, Some(&new_head), Some(&dev_after_commit), &scope)
        .unwrap();
    assert_eq!(after_ext_attr.entangled_hunk_count, 0);
    assert_eq!(after_ext_attr.own_hunk_count, 0);
    assert_eq!(after_ext_attr.other_hunk_count, 1);
    assert_eq!(after_ext_attr.selective_patch, "");
}

// ============================================================================
// Issue 5: R13 Bypasses, `--` Separator, Clean Tracked Staging, Index Reconcile, jj
// ============================================================================

#[test]
fn revision_spec_rejects_malformed_three_dot_and_two_dot_paths() {
    for bad_rev in [
        "/etc/passwd...HEAD",
        "HEAD.../etc/passwd",
        "a//b...c/",
        "a...b...c",
        "a....b",
        "/etc/passwd..HEAD",
        "HEAD../etc/passwd",
        "a..-b",
        "a..b..c",
        ".",
        "./foo",
        "foo/.",
    ] {
        assert!(
            RevisionSpec::parse(bad_rev).is_err(),
            "RevisionSpec must reject `{bad_rev}`"
        );
    }

    for valid_rev in [
        "HEAD",
        "main..HEAD",
        "main...HEAD",
        "feat/a...feat/b",
        "HEAD~1",
        "@-",
    ] {
        assert!(
            RevisionSpec::parse(valid_rev).is_ok(),
            "RevisionSpec must accept `{valid_rev}`"
        );
    }
}

#[tokio::test]
async fn git_backend_diff_and_log_always_pass_double_dash_separator() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("README.md"), "# Demo\n").unwrap();
    run_git_cli(dir.path(), &["add", "README.md"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "docs: initial"]);

    let runner = Arc::new(ScriptedRunner::new(vec![ok_reply(""), ok_reply("")]));
    let mocked = VcsBackend::open_git(
        dir.path(),
        Arc::clone(&runner) as Arc<dyn CommandRunner>,
        VcsExecutionConfig::default(),
    )
    .unwrap();

    let _diff = mocked
        .diff(&DiffRequest::default(), false, CancelSignal::never())
        .await
        .unwrap();
    let _log = mocked
        .log(&LogRequest::default(), CancelSignal::never())
        .await
        .unwrap();

    let specs = runner.recorded_specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].args.last().map(String::as_str), Some("--"));
    assert_eq!(specs[1].args.last().map(String::as_str), Some("--"));

    // In a real repo, passing a file name as `base` MUST fail as an unknown revision,
    // never silently treated as a pathspec!
    let real = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let diff_err = real
        .diff(
            &DiffRequest {
                base: Some(RevisionSpec::parse("README.md").unwrap()),
                ..DiffRequest::default()
            },
            false,
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(diff_err, GitToolError::CommandFailed { .. }));
}

#[tokio::test]
async fn stage_hunks_rejects_clean_tracked_files_for_all_and_partial_specs() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("README.md"), "# Clean\n").unwrap();
    run_git_cli(dir.path(), &["add", "README.md"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "docs: initial"]);

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let path = SafeRepoPath::parse("README.md").unwrap();

    let all_err = backend
        .stage_hunks(
            &[HunkSelection {
                path: path.clone(),
                hunks: HunkSpec::All,
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(all_err, GitToolError::PatchError { .. }));

    let idx_err = backend
        .stage_hunks(
            &[HunkSelection {
                path,
                hunks: HunkSpec::Indices { indices: vec![1] },
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(idx_err, GitToolError::PatchError { .. }));
}

#[tokio::test]
async fn commit_isolated_patch_fails_closed_on_conflicting_shared_index_without_moving_head() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("file.txt"), "line_1\nline_2\nline_3\n").unwrap();
    run_git_cli(dir.path(), &["add", "file.txt"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial"]);
    let head_before = run_git_cli(dir.path(), &["rev-parse", "HEAD"]);

    // Developer stages a conflicting edit to line_2 in the shared `.git/index`.
    fs::write(
        dir.path().join("file.txt"),
        "line_1\nline_2_dev_staged\nline_3\n",
    )
    .unwrap();
    run_git_cli(dir.path(), &["add", "file.txt"]);

    // Agent attempts isolated commit modifying line_2 from HEAD -> MUST fail closed BEFORE moving HEAD!
    let path = SafeRepoPath::parse("file.txt").unwrap();
    let agent_patch = format_text_patch(
        &path,
        Some("line_1\nline_2\nline_3\n"),
        Some("line_1\nline_2_agent\nline_3\n"),
    );
    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let err = backend
        .commit_isolated_patch(
            &agent_patch,
            &CommitRequest {
                message: "fix: agent line two\n".to_owned(),
                author: None,
                allow_empty: false,
                amend: false,
                no_verify: false,
                paths: Vec::new(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, GitToolError::StagingConflict { .. }));

    // HEAD MUST NOT have moved, and `.git/index` still holds developer's staged edit intact!
    assert_eq!(run_git_cli(dir.path(), &["rev-parse", "HEAD"]), head_before);
    let cached = run_git_cli(dir.path(), &["diff", "--cached", "--no-ext-diff"]);
    assert!(cached.contains("line_2_dev_staged"));

    // Verify hostile `.git` gitfile pointing outside workspace fails closed with WorkspaceEscape!
    let outside_git = tempfile::tempdir().unwrap();
    init_local_git_repo(outside_git.path());
    let hostile_ws = tempfile::tempdir().unwrap();
    fs::write(
        hostile_ws.path().join(".git"),
        format!("gitdir: {}\n", outside_git.path().join(".git").display()),
    )
    .unwrap();
    let hostile_backend = VcsBackend::detect(hostile_ws.path(), VcsPreference::Auto).unwrap();
    let escape_err = hostile_backend
        .commit_isolated_patch(
            "",
            &CommitRequest {
                message: "chore: empty\n".to_owned(),
                author: None,
                allow_empty: true,
                amend: false,
                no_verify: false,
                paths: Vec::new(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(escape_err, GitToolError::WorkspaceEscape { .. }));
}

#[tokio::test]
async fn author_identity_validates_during_deserialization_and_multi_commit_dry_run() {
    assert!(
        serde_json::from_value::<AuthorIdentity>(json!({
            "name": "--evil-flag",
            "email": "ok@example.com"
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<AuthorIdentity>(json!({
            "name": "Alice\nInjected",
            "email": "ok@example.com"
        }))
        .is_err()
    );
    assert!(
        serde_json::from_value::<AuthorIdentity>(json!({
            "name": "Alice",
            "email": "not-an-email"
        }))
        .is_err()
    );
    let ok_author: AuthorIdentity = serde_json::from_value(json!({
        "name": "OMS",
        "email": "oms@example.com"
    }))
    .unwrap();
    assert_eq!(ok_author.name, "OMS");

    // MultiCommit dry_run MUST reject invalid author fail-closed.
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("a.txt"), "hello\n").unwrap();
    run_git_cli(dir.path(), &["add", "a.txt"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed"]);
    fs::write(dir.path().join("a.txt"), "hello world\n").unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let err = tool
        .execute(
            invocation(json!({
                "operation": "multi_commit",
                "auto_plan": true,
                "dry_run": true,
                "author": { "name": "--exec=evil", "email": "oms@example.com" }
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, SdkError::InvalidArgument(_)));
}

#[tokio::test]
async fn jj_commit_builder_protects_leading_dash_messages_forwards_author_and_rejects_amend_with_paths()
 {
    let author = AuthorIdentity::new("OMS Bot", "oms@example.com").unwrap();
    let args = build_jj_commit_args(&CommitRequest {
        message: "-leading-dash message".to_owned(),
        author: Some(author.clone()),
        allow_empty: false,
        amend: false,
        no_verify: false,
        paths: vec![SafeRepoPath::parse("src/lib.rs").unwrap()],
    })
    .unwrap();
    assert!(args.contains(&"--message=-leading-dash message".to_owned()));
    assert!(args.contains(&"--config=user.name=\"OMS Bot\"".to_owned()));
    assert!(args.contains(&"--config=user.email=\"oms@example.com\"".to_owned()));

    // `amend: true` with non-empty `paths` MUST fail closed!
    let amend_paths_err = build_jj_commit_args(&CommitRequest {
        message: "fix: amend".to_owned(),
        author: None,
        allow_empty: false,
        amend: true,
        no_verify: false,
        paths: vec![SafeRepoPath::parse("src/lib.rs").unwrap()],
    })
    .unwrap_err();
    assert!(matches!(
        amend_paths_err,
        GitToolError::UnsupportedOperation {
            operation: "amend_with_paths",
            backend: "jj",
        }
    ));

    // Verify JjBackend::commit passes JJ_USER/JJ_EMAIL env and reports empty files on amend.
    let jj_dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(jj_dir.path().join(".jj/repo")).unwrap();
    let runner = Arc::new(ScriptedRunner::new(vec![
        ok_reply(""),
        ok_reply(
            "abcdef0123456789\x1fqpvuntsm\x1fOMS Bot\x1f2026-12-25T00:00:00Z\x1ffix: amend\x1e",
        ),
    ]));
    let backend = VcsBackend::open_jj(
        jj_dir.path(),
        Arc::clone(&runner) as Arc<dyn CommandRunner>,
        VcsExecutionConfig::default(),
    )
    .unwrap();
    let res = backend
        .commit(
            &CommitRequest {
                message: "fix: amend".to_owned(),
                author: Some(author),
                allow_empty: false,
                amend: true,
                no_verify: false,
                paths: Vec::new(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(res.files, Vec::<String>::new());
    let specs = runner.recorded_specs();
    assert!(
        specs[0]
            .extra_env
            .contains(&("JJ_USER".to_owned(), "OMS Bot".to_owned()))
    );
    assert!(
        specs[0]
            .extra_env
            .contains(&("JJ_EMAIL".to_owned(), "oms@example.com".to_owned()))
    );
}

// ============================================================================
// Issue 6: Details Redaction/Capping, Changelog Preservation, StatusRequest, Mutual Exclusion, CRLF
// ============================================================================

#[tokio::test]
async fn git_tool_scrubs_and_caps_stage_hunks_and_changelog_details_json() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("src/secret_fixture.rs"), "// seed\n").unwrap();
    let large_changelog = format!(
        "# Changelog\n\n## [Unreleased]\n\n### Added\n- Existing entry\n\n## [0.1.0]\n\n### Added\n- {}\n",
        "long_note_".repeat(80)
    );
    fs::write(dir.path().join(CHANGELOG_FILENAME), &large_changelog).unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed"]);

    // Agent writes a large diff containing a secret-like token.
    let updated_src = format!(
        "// seed\nconst TOK: &str = \"ghp_SuperSecretToken999\";\n// {}\n",
        "padding_".repeat(80)
    );
    fs::write(dir.path().join("src/secret_fixture.rs"), &updated_src).unwrap();

    let journal = Arc::new(ChangeJournal::in_memory());
    journal
        .record_change(ChangeInput {
            agent_id: AgentId::new("worker-cap").unwrap(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: SafeRepoPath::parse("src/secret_fixture.rs").unwrap(),
            before: Some("// seed\n".to_owned()),
            after: Some(updated_src),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    let mut config = GitToolConfig::new(dir.path()).with_journal(journal);
    config.max_output_bytes = 256;
    let tool = GitTool::new(config).unwrap();

    // 1. stage_hunks with agent_id scrubs and caps details_json["combined_patch"]
    //    while STILL staging the exact uncorrupted patch in Git!
    let stage_out = tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "agent_id": "worker-cap"
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let combined = stage_out.details_json["combined_patch"].as_str().unwrap();
    assert!(!combined.contains("ghp_SuperSecretToken999"));
    assert!(combined.len() <= 320);
    let cached_diff = run_git_cli(dir.path(), &["diff", "--cached", "--no-ext-diff"]);
    assert!(cached_diff.contains("ghp_SuperSecretToken999"));

    // 2. changelog caps details_json["rendered"] while writing full file to disk!
    let cl_out = tool
        .execute(
            invocation(json!({
                "operation": "changelog",
                "entries": { "Added": ["Capped response test"] },
                "dry_run": false
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let rendered_in_json = cl_out.details_json["rendered"].as_str().unwrap();
    assert!(rendered_in_json.len() <= 320);
    assert!(rendered_in_json.contains("[output truncated at 256 bytes]"));
    let on_disk = fs::read_to_string(dir.path().join(CHANGELOG_FILENAME)).unwrap();
    assert!(on_disk.contains("Capped response test"));
    assert!(on_disk.contains(&"long_note_".repeat(80)));
}

#[test]
fn changelog_updater_preserves_custom_subsections_prose_and_multiline_continuations() {
    let initial = "\
# Changelog

## [Unreleased]

Upcoming release preamble prose that must remain intact.

### Added
Category intro prose line.
- Existing multi-line feature
  with indented continuation line
  - and nested sub-bullet

### Migration Notes
Custom unrecognized subsection prose.
- Keep this migration instruction verbatim

### Fixed
- Obsolete multi-line bug
  with continuation that should disappear too

## [0.2.0] - 2026-02-01
";
    let path = SafeRepoPath::parse(CHANGELOG_FILENAME).unwrap();
    let update = ChangelogUpdate::default()
        .push_entry(ChangelogCategory::Added, "Brand new feature")
        .push_deletion(ChangelogCategory::Fixed, "obsolete multi-line bug");

    let report = apply_changelog_update(initial, &path, &update).unwrap();
    assert!(report.changed);
    assert_eq!(report.added_count, 1);
    assert_eq!(report.removed_count, 1);
    assert!(
        report
            .rendered
            .contains("Upcoming release preamble prose that must remain intact.")
    );
    assert!(report.rendered.contains("Category intro prose line."));
    assert!(report.rendered.contains(
        "- Existing multi-line feature\n  with indented continuation line\n  - and nested sub-bullet\n- Brand new feature"
    ));
    assert!(report.rendered.contains(
        "### Migration Notes\nCustom unrecognized subsection prose.\n- Keep this migration instruction verbatim"
    ));
    assert!(!report.rendered.contains("Obsolete multi-line bug"));
    assert!(
        !report
            .rendered
            .contains("with continuation that should disappear too")
    );
    assert!(report.rendered.contains("## [0.2.0] - 2026-02-01"));
}

#[tokio::test]
async fn status_request_defaults_to_including_untracked_and_changelog_auto_detects_from_untracked()
{
    assert!(StatusRequest::default().include_untracked);

    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("crates/sub/src")).unwrap();
    fs::write(dir.path().join("CHANGELOG.md"), "## [Unreleased]\n").unwrap();
    fs::write(
        dir.path().join("crates/sub/CHANGELOG.md"),
        "## [Unreleased]\n",
    )
    .unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed"]);

    // ONLY an untracked file exists under `crates/sub/src/`.
    fs::write(
        dir.path().join("crates/sub/src/new_feature.rs"),
        "pub fn fresh() {}\n",
    )
    .unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let out = tool
        .execute(
            invocation(json!({
                "operation": "changelog",
                "entries": { "Added": ["Fresh sub-crate feature"] },
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(out.details_json["path"], "crates/sub/CHANGELOG.md");
}

#[tokio::test]
async fn git_tool_rejects_simultaneous_agent_id_and_selections_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();

    let stage_err = tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "agent_id": "worker-a",
                "selections": [{ "path": "src/lib.rs", "hunks": { "mode": "all" } }]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(stage_err, SdkError::InvalidArgument(_)));

    let commit_err = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "agent_id": "worker-a",
                "message": "feat: reject mixed mode",
                "selections": [{ "path": "src/lib.rs", "hunks": { "mode": "all" } }]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(commit_err, SdkError::InvalidArgument(_)));
}

#[test]
fn change_journal_handles_windows_crlf_worktree_against_lf_head() {
    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/win.rs").unwrap();
    let agent = AgentId::new("worker-win").unwrap();

    let lf_head = "line_1\nline_2\nline_3\n".to_owned();
    let crlf_clean = "line_1\r\nline_2\r\nline_3\r\n".to_owned();
    let crlf_edited = "line_1\r\nline_2_agent\r\nline_3\r\n".to_owned();

    // Unmodified CRLF checkout vs LF HEAD -> clean short-circuit (0 hunks)!
    let scope = BTreeSet::from([agent.clone()]);
    let clean = journal
        .attribute_file(&path, Some(&lf_head), Some(&crlf_clean), &scope)
        .unwrap();
    assert_eq!(clean.hunks.len(), 0);
    assert_eq!(clean.selective_patch, "");

    // Agent edit recorded with CRLF against LF HEAD -> clean Own hunk + LF patch!
    journal
        .record_change(ChangeInput {
            agent_id: agent,
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(crlf_clean),
            after: Some(crlf_edited.clone()),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    let edited = journal
        .attribute_file(&path, Some(&lf_head), Some(&crlf_edited), &scope)
        .unwrap();
    assert_eq!(edited.own_hunk_count, 1);
    assert_eq!(edited.entangled_hunk_count, 0);
    assert!(edited.selective_patch.contains("-line_2\n+line_2_agent\n"));
    assert!(!edited.selective_patch.contains('\r'));
}
