//! Behavior-named regression tests covering attribution edge cases, secret redaction,
//! race-resistant journal persistence, cross-platform VCS metadata refusal, binary/untracked
//! selective staging, transactional multi-commit preflight, commit selection isolation,
//! baseline blob integrity, bounded output redaction, diff space-path parsing, and Jujutsu
//! branch deletion policy.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt::Write as _,
    fs,
    path::Path,
    process::Command,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{BranchId, LogicalCallId, SessionId, ToolInvocation, TurnId};
use oms_platform_fs_safe::WorkspaceBoundary;
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, SdkError, Tool,
    ToolExecutionContext,
};
use oms_tool_git::{
    AgentId, BranchAction, BranchName, CHANGELOG_FILENAME, ChangeInput, ChangeJournal,
    ChangelogCategory, ChangelogUpdate, CommandOutput, CommandRunner, CommandSpec,
    CommitLintPolicy, CommitPlan, CommitRequest, ConventionalMessage, ConventionalType,
    DiffRequest, GitTool, GitToolConfig, GitToolError, HunkSelection, HunkSpec,
    MAX_JOURNAL_FILE_BYTES, MultiCommitSplit, OwnershipStatus, PlannedChangelogUpdate,
    REDACTED_SECRET_MARKER, RawCommandOutput, SafeRepoPath, StatusRequest, TokioCommandRunner,
    VcsBackend, VcsExecutionConfig, VcsPreference, execute_multi_commit, parse_unified_diff,
    scrub_secrets,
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
        writeln!(output, "{prefix}_{idx:03}").unwrap();
    }
    output
}

#[derive(Debug)]
struct ScriptedRawRunner {
    recorded: Mutex<Vec<CommandSpec>>,
    replies: Mutex<VecDeque<RawCommandOutput>>,
}

impl ScriptedRawRunner {
    fn new(replies: Vec<RawCommandOutput>) -> Self {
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
impl CommandRunner for ScriptedRawRunner {
    async fn run(
        &self,
        spec: CommandSpec,
        cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError> {
        let raw = self.run_raw(spec, cancel).await?;
        Ok(CommandOutput {
            exit_code: raw.exit_code,
            stdout: String::from_utf8_lossy(&raw.stdout).into_owned(),
            stderr: raw.stderr,
            stdout_truncated: raw.stdout_truncated,
            stderr_truncated: raw.stderr_truncated,
        })
    }

    async fn run_raw(
        &self,
        spec: CommandSpec,
        _cancel: CancelSignal,
    ) -> Result<RawCommandOutput, GitToolError> {
        self.recorded.lock().unwrap().push(spec);
        self.replies
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| GitToolError::command_failed("mock", 1, "", "no scripted reply left"))
    }
}

fn ok_raw_reply(stdout: impl Into<Vec<u8>>) -> RawCommandOutput {
    RawCommandOutput {
        exit_code: 0,
        stdout: stdout.into(),
        stderr: String::new(),
        stdout_truncated: false,
        stderr_truncated: false,
    }
}

// ============================================================================
// ChangeJournal Attribution: Cleanup, Partial Reverts, and Developer Deletions
// ============================================================================

#[test]
fn change_journal_preserves_own_attribution_when_deleting_line_from_uncommitted_new_file() {
    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/brand_new.rs").unwrap();
    let agent = AgentId::new("worker-new").unwrap();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "write".to_owned(),
            path: path.clone(),
            before: None,
            after: Some("fn keep() {}\ndbg!(temp);\n".to_owned()),
            timestamp_unix_ms: 1,
        })
        .unwrap();
    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some("fn keep() {}\ndbg!(temp);\n".to_owned()),
            after: Some("fn keep() {}\n".to_owned()),
            timestamp_unix_ms: 2,
        })
        .unwrap();

    let scope = BTreeSet::from([agent]);
    let attribution = journal
        .attribute_file(&path, None, Some("fn keep() {}\n"), &scope)
        .unwrap();

    assert_eq!(attribution.own_hunk_count, 1);
    assert_eq!(attribution.other_hunk_count, 0);
    assert_eq!(attribution.entangled_hunk_count, 0);
    assert_eq!(attribution.hunks.len(), 1);
    assert_eq!(attribution.hunks[0].ownership, OwnershipStatus::Own);
    assert!(attribution.selective_patch.contains("+fn keep() {}"));
    assert!(!attribution.selective_patch.contains("dbg!(temp)"));

    // When a developer created the untracked file first and the agent later appended + trimmed
    // a debug line, the mixed new file MUST fail closed as Entangled rather than Other.
    let mixed_journal = ChangeJournal::in_memory();
    let mixed_path = SafeRepoPath::parse("src/mixed_new.rs").unwrap();
    let mixed_agent = AgentId::new("worker-mixed").unwrap();
    mixed_journal
        .record_change(ChangeInput {
            agent_id: mixed_agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: mixed_path.clone(),
            before: Some("dev_line\n".to_owned()),
            after: Some("dev_line\nagent_line\ndebug_line\n".to_owned()),
            timestamp_unix_ms: 1,
        })
        .unwrap();
    mixed_journal
        .record_change(ChangeInput {
            agent_id: mixed_agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: mixed_path.clone(),
            before: Some("dev_line\nagent_line\ndebug_line\n".to_owned()),
            after: Some("dev_line\nagent_line\n".to_owned()),
            timestamp_unix_ms: 2,
        })
        .unwrap();
    let mixed_scope = BTreeSet::from([mixed_agent]);
    let mixed_attr = mixed_journal
        .attribute_file(
            &mixed_path,
            None,
            Some("dev_line\nagent_line\n"),
            &mixed_scope,
        )
        .unwrap();
    assert_eq!(mixed_attr.entangled_hunk_count, 1);
    assert_eq!(mixed_attr.own_hunk_count, 0);
    assert_eq!(mixed_attr.selective_patch, "");
}

#[test]
fn change_journal_preserves_remaining_own_edit_after_reverting_one_of_two_edited_lines() {
    let head = "line_1\nline_2\nline_3\nline_4\nline_5\nline_6\nline_7\nline_8\n".to_owned();
    let both_edited =
        "line_1\nline_2_agent\nline_3\nline_4\nline_5\nline_6\nline_7_agent\nline_8\n".to_owned();
    let reverted_one =
        "line_1\nline_2_agent\nline_3\nline_4\nline_5\nline_6\nline_7\nline_8\n".to_owned();

    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/revert_one.rs").unwrap();
    let agent = AgentId::new("worker-rev").unwrap();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(head.clone()),
            after: Some(both_edited.clone()),
            timestamp_unix_ms: 1,
        })
        .unwrap();
    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(both_edited),
            after: Some(reverted_one.clone()),
            timestamp_unix_ms: 2,
        })
        .unwrap();

    let scope = BTreeSet::from([agent.clone()]);
    let attribution = journal
        .attribute_file(&path, Some(&head), Some(&reverted_one), &scope)
        .unwrap();
    assert_eq!(attribution.own_hunk_count, 1);
    assert_eq!(attribution.other_hunk_count, 0);
    assert_eq!(attribution.entangled_hunk_count, 0);
    assert!(attribution.selective_patch.contains("+line_2_agent"));

    // Repeat when an unrecorded developer edit existed on line_8 BEFORE record 0 so no exact
    // HEAD anchor exists in the journal.
    let dev_pre = "line_1\nline_2\nline_3\nline_4\nline_5\nline_6\nline_7\nline_8_dev\n".to_owned();
    let dev_and_both =
        "line_1\nline_2_agent\nline_3\nline_4\nline_5\nline_6\nline_7_agent\nline_8_dev\n"
            .to_owned();
    let dev_and_one =
        "line_1\nline_2_agent\nline_3\nline_4\nline_5\nline_6\nline_7\nline_8_dev\n".to_owned();

    let journal_with_dev = ChangeJournal::in_memory();
    journal_with_dev
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(dev_pre),
            after: Some(dev_and_both.clone()),
            timestamp_unix_ms: 10,
        })
        .unwrap();
    journal_with_dev
        .record_change(ChangeInput {
            agent_id: agent,
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(dev_and_both),
            after: Some(dev_and_one.clone()),
            timestamp_unix_ms: 11,
        })
        .unwrap();

    let with_dev_attr = journal_with_dev
        .attribute_file(&path, Some(&head), Some(&dev_and_one), &scope)
        .unwrap();
    assert_eq!(with_dev_attr.own_hunk_count, 1);
    assert_eq!(with_dev_attr.other_hunk_count, 1);
    assert_eq!(with_dev_attr.entangled_hunk_count, 0);
    assert!(with_dev_attr.selective_patch.contains("+line_2_agent"));
    assert!(!with_dev_attr.selective_patch.contains("line_8_dev"));
}

#[test]
fn change_journal_keeps_entanglement_when_agent_deletes_uncommitted_developer_line() {
    let head = "line_a\nline_b\nline_c\n".to_owned();
    let after_dev = "line_a\nline_b_dev\ndev_extra_line\nline_c\n".to_owned();
    let after_agent_del = "line_a\nline_b_dev\nline_c\n".to_owned();

    let journal = ChangeJournal::in_memory();
    let path = SafeRepoPath::parse("src/entangled_del.rs").unwrap();
    let agent = AgentId::new("worker-ent").unwrap();

    journal
        .record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some(after_dev),
            after: Some(after_agent_del.clone()),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    let scope = BTreeSet::from([agent.clone()]);
    let attribution = journal
        .attribute_file(&path, Some(&head), Some(&after_agent_del), &scope)
        .unwrap();
    assert_eq!(attribution.entangled_hunk_count, 1);
    assert_eq!(attribution.own_hunk_count, 0);
    assert_eq!(attribution.other_hunk_count, 0);
    assert_eq!(attribution.selective_patch, "");
    assert_eq!(attribution.hunks[0].ownership, OwnershipStatus::Entangled);

    // Also verify when developer replaced a HEAD line and the agent deleted the developer's line.
    let single_del_journal = ChangeJournal::in_memory();
    single_del_journal
        .record_change(ChangeInput {
            agent_id: agent,
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: path.clone(),
            before: Some("line_a\nline_b_dev\nline_c\n".to_owned()),
            after: Some("line_a\nline_c\n".to_owned()),
            timestamp_unix_ms: 2,
        })
        .unwrap();
    let single_del_attr = single_del_journal
        .attribute_file(&path, Some(&head), Some("line_a\nline_c\n"), &scope)
        .unwrap();
    assert_eq!(single_del_attr.entangled_hunk_count, 1);
    assert_eq!(single_del_attr.other_hunk_count, 0);
    assert_eq!(single_del_attr.selective_patch, "");
}

// ============================================================================
// Secret Scrubber: Trailing Delimiters & Arbitrary Authorization Schemes
// ============================================================================

#[test]
fn secret_scrubber_redacts_tokens_before_url_punctuation_and_json_escapes() {
    let cases = [
        (
            "fatal: invalid token ghp_SuperSecretToken999: denied",
            "ghp_SuperSecretToken999",
            "fatal: invalid token [REDACTED]: denied",
        ),
        (
            "https://api.example.com?token=ghp_SuperSecretToken999&repo=oms",
            "ghp_SuperSecretToken999",
            "https://api.example.com?token=[REDACTED]&repo=oms",
        ),
        (
            "fatal: rejected sk-proj-1234567890abcdef.",
            "sk-proj-1234567890abcdef",
            "fatal: rejected [REDACTED].",
        ),
        (
            "Bearer eyJhbGciOiSecretPayload: expired",
            "eyJhbGciOiSecretPayload",
            "Bearer [REDACTED]: expired",
        ),
        (
            "glpat-PrivateGitLab12345/projects",
            "glpat-PrivateGitLab12345",
            "[REDACTED]/projects",
        ),
        (
            r#"\"ghp_SuperSecretToken999\""#,
            "ghp_SuperSecretToken999",
            r#"\"[REDACTED]\""#,
        ),
        (
            r#"\"sk-proj-1234567890abcdef\""#,
            "sk-proj-1234567890abcdef",
            r#"\"[REDACTED]\""#,
        ),
        (
            r#"\"Bearer eyJhbGciOiSecretPayload\""#,
            "eyJhbGciOiSecretPayload",
            r#"\"Bearer [REDACTED]\""#,
        ),
        (
            "https://api.example.com/ghp_SuperSecretToken999?ref=main",
            "ghp_SuperSecretToken999",
            "https://api.example.com/[REDACTED]?ref=main",
        ),
        (
            "key=ghp_SuperSecretToken999=suffix",
            "ghp_SuperSecretToken999",
            "key=[REDACTED]=suffix",
        ),
        (
            "Basic dXNlcjpwYXNzMTIz: denied",
            "dXNlcjpwYXNzMTIz",
            "Basic [REDACTED]: denied",
        ),
    ];

    for (raw, secret, expected) in cases {
        let scrubbed = scrub_secrets(raw);
        assert!(
            !scrubbed.contains(secret),
            "secret `{secret}` leaked in `{scrubbed}` (from `{raw}`)"
        );
        assert_eq!(scrubbed, expected, "unexpected scrub output for `{raw}`");
    }
}

#[test]
fn secret_scrubber_redacts_all_authorization_header_schemes_including_digest_aws_and_custom() {
    let header_cases = [
        (
            r#"Authorization: Digest username="Mufasa", realm="testrealm", nonce="dcd98b71", response="6629fae49393a05397450978507c4ef1""#,
            &["Mufasa", "dcd98b71", "6629fae49393a05397450978507c4ef1"][..],
            "Authorization: Digest [REDACTED]",
        ),
        (
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-date, Signature=fe5f80f77d5fa3beca038a248ff027d0",
            &["AKIAIOSFODNN7EXAMPLE", "fe5f80f77d5fa3beca038a248ff027d0"][..],
            "Authorization: AWS4-HMAC-SHA256 [REDACTED]",
        ),
        (
            "Authorization: ApiKey super_secret_api_key_999",
            &["super_secret_api_key_999"][..],
            "Authorization: ApiKey [REDACTED]",
        ),
        (
            "Authorization: Negotiate YIIFSecretKerberosTicket==",
            &["YIIFSecretKerberosTicket=="][..],
            "Authorization: Negotiate [REDACTED]",
        ),
        (
            "Authorization: NTLM TlRMTVNTUAABSecretChallenge==",
            &["TlRMTVNTUAABSecretChallenge=="][..],
            "Authorization: NTLM [REDACTED]",
        ),
        (
            r#"Authorization: OAuth oauth_consumer_key="ck_secret", oauth_signature="sig_secret_999""#,
            &["ck_secret", "sig_secret_999"][..],
            "Authorization: OAuth [REDACTED]",
        ),
        (
            r#"Proxy-Authorization: Digest username="alice", response="deadbeef1234""#,
            &["alice", "deadbeef1234"][..],
            "Proxy-Authorization: Digest [REDACTED]",
        ),
        (
            "Authorization: CustomScheme custom_secret_999: denied",
            &["custom_secret_999"][..],
            "Authorization: CustomScheme [REDACTED]: denied",
        ),
        (
            r#"{"header":"Authorization: Digest username=\"alice\", response=\"deadbeef1234\""}"#,
            &["alice", "deadbeef1234"][..],
            r#"{"header":"Authorization: Digest [REDACTED]"}"#,
        ),
    ];

    for (raw, secrets, expected) in header_cases {
        let scrubbed = scrub_secrets(raw);
        for secret in secrets {
            assert!(
                !scrubbed.contains(secret),
                "secret `{secret}` leaked in `{scrubbed}` (from `{raw}`)"
            );
        }
        assert_eq!(scrubbed, expected, "unexpected scrub output for `{raw}`");
    }
}

// ============================================================================
// ChangeJournal Confined Persistence & MAX_JOURNAL_FILE_BYTES Enforcement
// ============================================================================

#[test]
fn change_journal_enforces_max_file_bytes_on_append_without_breaking_reload() {
    let dir = tempfile::tempdir().unwrap();
    let boundary = WorkspaceBoundary::new(dir.path()).unwrap();
    let journal_rel = SafeRepoPath::parse("journal/changes.jsonl").unwrap();
    let journal = ChangeJournal::open_jsonl(&boundary, &journal_rel).unwrap();

    let agent = AgentId::new("worker-cap").unwrap();
    let target = SafeRepoPath::parse("src/big.txt").unwrap();
    let chunk = "x".repeat(1_000_000);

    let mut succeeded = 0usize;
    let mut hit_limit = false;
    for step in 0..20usize {
        let content = format!("{step:04}{chunk}");
        match journal.record_change(ChangeInput {
            agent_id: agent.clone(),
            parent_agent_id: None,
            tool: "write".to_owned(),
            path: target.clone(),
            before: None,
            after: Some(content),
            timestamp_unix_ms: u64::try_from(step).unwrap_or(0),
        }) {
            Ok(Some(_)) => succeeded = succeeded.saturating_add(1),
            Ok(None) => panic!("non-empty change unexpectedly returned None"),
            Err(GitToolError::LimitExceeded {
                resource, limit, ..
            }) => {
                assert_eq!(resource, "journal_file_bytes");
                assert_eq!(limit, MAX_JOURNAL_FILE_BYTES);
                hit_limit = true;
                break;
            }
            Err(other) => panic!("unexpected journal error: {other}"),
        }
    }

    assert!(
        hit_limit,
        "expected append to enforce MAX_JOURNAL_FILE_BYTES"
    );
    assert!((15..=16).contains(&succeeded));
    assert_eq!(journal.records().unwrap().len(), succeeded);

    // Persisted file MUST stay <= MAX_JOURNAL_FILE_BYTES and reload cleanly via open_jsonl!
    let disk_len = fs::metadata(dir.path().join("journal/changes.jsonl"))
        .unwrap()
        .len();
    assert!(usize::try_from(disk_len).unwrap() <= MAX_JOURNAL_FILE_BYTES);
    let reloaded = ChangeJournal::open_jsonl(&boundary, &journal_rel).unwrap();
    assert_eq!(reloaded.records().unwrap().len(), succeeded);
}

#[test]
fn change_journal_rejects_reserved_metadata_directories_and_non_regular_targets() {
    let dir = tempfile::tempdir().unwrap();
    let boundary = WorkspaceBoundary::new(dir.path()).unwrap();

    // Reserved host metadata directories `.oms` and `.oms-*` must fail closed on open_jsonl.
    for reserved in [".oms/changes.jsonl", ".oms-journal/changes.jsonl"] {
        let rel = SafeRepoPath::parse(reserved).unwrap();
        let err = ChangeJournal::open_jsonl(&boundary, &rel).unwrap_err();
        assert!(
            matches!(err, GitToolError::WorkspaceEscape { .. }),
            "expected WorkspaceEscape for `{reserved}`, got `{err:?}`"
        );
    }

    // Replacing the journal path with a directory after open_jsonl must fail closed on record_change.
    let dir_target_rel = SafeRepoPath::parse("journal/becomes_dir.jsonl").unwrap();
    let dir_journal = ChangeJournal::open_jsonl(&boundary, &dir_target_rel).unwrap();
    fs::create_dir_all(dir.path().join("journal/becomes_dir.jsonl")).unwrap();
    let dir_err = dir_journal
        .record_change(ChangeInput {
            agent_id: AgentId::new("worker-dir").unwrap(),
            parent_agent_id: None,
            tool: "write".to_owned(),
            path: SafeRepoPath::parse("src/lib.rs").unwrap(),
            before: None,
            after: Some("hello\n".to_owned()),
            timestamp_unix_ms: 1,
        })
        .unwrap_err();
    assert!(matches!(dir_err, GitToolError::Io { .. }));
    assert_eq!(dir_journal.records().unwrap().len(), 0);

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("escaped.jsonl");
        fs::write(&outside_file, "initial\n").unwrap();

        // Leaf replaced by symlink after open_jsonl -> WorkspaceEscape and outside file untouched.
        let sym_rel = SafeRepoPath::parse("journal/leaf_link.jsonl").unwrap();
        let sym_journal = ChangeJournal::open_jsonl(&boundary, &sym_rel).unwrap();
        fs::create_dir_all(dir.path().join("journal")).unwrap();
        symlink(&outside_file, dir.path().join("journal/leaf_link.jsonl")).unwrap();
        let sym_err = sym_journal
            .record_change(ChangeInput {
                agent_id: AgentId::new("worker-sym").unwrap(),
                parent_agent_id: None,
                tool: "write".to_owned(),
                path: SafeRepoPath::parse("src/lib.rs").unwrap(),
                before: None,
                after: Some("payload\n".to_owned()),
                timestamp_unix_ms: 2,
            })
            .unwrap_err();
        assert!(matches!(sym_err, GitToolError::WorkspaceEscape { .. }));
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "initial\n");
        assert_eq!(sym_journal.records().unwrap().len(), 0);

        // Parent replaced by symlink after open_jsonl -> WorkspaceEscape.
        let parent_sym_rel = SafeRepoPath::parse("sym_parent/changes.jsonl").unwrap();
        let parent_journal = ChangeJournal::open_jsonl(&boundary, &parent_sym_rel).unwrap();
        symlink(outside.path(), dir.path().join("sym_parent")).unwrap();
        let parent_err = parent_journal
            .record_change(ChangeInput {
                agent_id: AgentId::new("worker-psym").unwrap(),
                parent_agent_id: None,
                tool: "write".to_owned(),
                path: SafeRepoPath::parse("src/lib.rs").unwrap(),
                before: None,
                after: Some("payload\n".to_owned()),
                timestamp_unix_ms: 3,
            })
            .unwrap_err();
        assert!(matches!(parent_err, GitToolError::WorkspaceEscape { .. }));
        assert!(!outside.path().join("changes.jsonl").exists());

        // Target replaced by FIFO after open_jsonl -> fails closed without blocking!
        let fifo_rel = SafeRepoPath::parse("journal/pipe.jsonl").unwrap();
        let fifo_journal = ChangeJournal::open_jsonl(&boundary, &fifo_rel).unwrap();
        let fifo_path = dir.path().join("journal/pipe.jsonl");
        let status = Command::new("mkfifo").arg(&fifo_path).status().unwrap();
        assert!(status.success());
        let fifo_err = fifo_journal
            .record_change(ChangeInput {
                agent_id: AgentId::new("worker-fifo").unwrap(),
                parent_agent_id: None,
                tool: "write".to_owned(),
                path: SafeRepoPath::parse("src/lib.rs").unwrap(),
                before: None,
                after: Some("payload\n".to_owned()),
                timestamp_unix_ms: 4,
            })
            .unwrap_err();
        assert!(matches!(fifo_err, GitToolError::Io { .. }));
        assert_eq!(fifo_journal.records().unwrap().len(), 0);
    }
}

// ============================================================================
// Cross-Platform VCS Metadata Refusal in SafeRepoPath
// ============================================================================

#[test]
fn safe_repo_path_rejects_cross_platform_git_and_jj_metadata_aliases() {
    for metadata_alias in [
        "GIT~1/config",
        "git~1/hooks/pre-commit",
        "git~12/HEAD",
        "sub/GIT~1/config",
        "JJ~1/repo/config.toml",
        "jj~2/working_copy/checkout",
        ".g\u{200c}it/config",
        ".g\u{200d}it/config",
        ".g\u{feff}it/config",
        ".j\u{200c}j/repo/config.toml",
        ".j\u{200d}j/repo/config.toml",
        ".j\u{feff}j/repo/config.toml",
        ".git./config",
        ".git /config",
        ".git . ./config",
        ".git::$INDEX_ALLOCATION/config",
        ".jj./repo/store",
        ".jj /repo/store",
        ".jj::$INDEX_ALLOCATION/repo",
    ] {
        let err = SafeRepoPath::parse(metadata_alias).unwrap_err();
        assert!(
            matches!(err, GitToolError::WorkspaceEscape { .. }),
            "expected WorkspaceEscape for metadata alias `{metadata_alias:?}`, got `{err:?}`"
        );
    }

    for non_portable in [
        "src/file./x",
        "src/file /x",
        "src/file::$DATA",
        ":(exclude)src/lib.rs",
        "CON/file.rs",
        "NUL",
    ] {
        assert!(
            SafeRepoPath::parse(non_portable).is_err(),
            "expected non-portable path `{non_portable:?}` to be rejected"
        );
    }

    for benign in [
        ".gitignore",
        ".github/workflows/ci.yml",
        ".gitattributes",
        "src/git.rs",
        "src/jj.rs",
        "my dir/file 1.bin",
    ] {
        assert!(
            SafeRepoPath::parse(benign).is_ok(),
            "expected benign path `{benign:?}` to be accepted"
        );
    }
}

// ============================================================================
// GitBackend::stage_hunks: Tracked Binary All & Multiple Untracked Selections
// ============================================================================

#[tokio::test]
async fn stage_hunks_stages_tracked_binary_all_and_merges_multiple_untracked_selections() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("assets")).unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();

    let bin_v1: Vec<u8> = vec![0x89, 0x50, 0x4E, 0x47, 0x00, 0x01, 0xFF, 0xFE];
    let bin_v2: Vec<u8> = vec![0x89, 0x50, 0x4E, 0x47, 0x00, 0x02, 0xAA, 0xBB, 0xCC];
    fs::write(dir.path().join("assets/icon.bin"), &bin_v1).unwrap();
    fs::write(dir.path().join("src/text.rs"), numbered_lines(20, "row")).unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed repo"]);

    // Modify tracked binary and tracked text, plus add a new untracked text file.
    fs::write(dir.path().join("assets/icon.bin"), &bin_v2).unwrap();
    let mut text_lines: Vec<String> = numbered_lines(20, "row")
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    text_lines[1] = "row_002_changed".to_owned();
    text_lines[18] = "row_019_unstaged".to_owned();
    fs::write(
        dir.path().join("src/text.rs"),
        format!("{}\n", text_lines.join("\n")),
    )
    .unwrap();
    fs::write(
        dir.path().join("src/new_file.rs"),
        "fn first() {}\nfn second() {}\nfn third() {}\n",
    )
    .unwrap();

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();

    // Partial hunk selection on binary file MUST fail closed.
    let bad_bin = backend
        .stage_hunks(
            &[HunkSelection {
                path: SafeRepoPath::parse("assets/icon.bin").unwrap(),
                hunks: HunkSpec::Indices { indices: vec![1] },
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(bad_bin, GitToolError::PatchError { .. }));

    // Staging tracked binary with HunkSpec::All + partial text hunk + TWO partial selections on
    // the SAME untracked file MUST all succeed cleanly in one call!
    let staged = backend
        .stage_hunks(
            &[
                HunkSelection {
                    path: SafeRepoPath::parse("assets/icon.bin").unwrap(),
                    hunks: HunkSpec::All,
                },
                HunkSelection {
                    path: SafeRepoPath::parse("src/text.rs").unwrap(),
                    hunks: HunkSpec::Indices { indices: vec![1] },
                },
                HunkSelection {
                    path: SafeRepoPath::parse("src/new_file.rs").unwrap(),
                    hunks: HunkSpec::Indices { indices: vec![1] },
                },
                HunkSelection {
                    path: SafeRepoPath::parse("src/new_file.rs").unwrap(),
                    hunks: HunkSpec::LineRange { start: 1, end: 3 },
                },
            ],
            CancelSignal::never(),
        )
        .await
        .unwrap();

    assert_eq!(
        staged.staged_files,
        vec![
            "assets/icon.bin".to_owned(),
            "src/new_file.rs".to_owned(),
            "src/text.rs".to_owned()
        ]
    );
    let cached_names = run_git_cli(dir.path(), &["diff", "--cached", "--name-only"]);
    assert!(cached_names.contains("assets/icon.bin"));
    assert!(cached_names.contains("src/new_file.rs"));
    assert!(cached_names.contains("src/text.rs"));

    let unstaged_text = run_git_cli(dir.path(), &["diff", "--", "src/text.rs"]);
    assert!(unstaged_text.contains("row_019_unstaged"));
    assert!(!unstaged_text.contains("row_002_changed"));
}

// ============================================================================
// Multi-Commit Preflight: Cross-Commit Changelog Collisions & Unstaged Edits
// ============================================================================

#[tokio::test]
async fn multi_commit_preflight_rejects_cross_commit_changelog_collision_without_mutation() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    let base_changelog = "# Changelog\n\n## [Unreleased]\n\n### Added\n- Initial item\n";
    fs::write(dir.path().join("src/a.rs"), "pub fn alpha() {}\n").unwrap();
    fs::write(dir.path().join(CHANGELOG_FILENAME), base_changelog).unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial commit"]);

    let initial_head = run_git_cli(dir.path(), &["rev-parse", "HEAD"]);

    // Modify both src/a.rs and CHANGELOG.md so Commit B's selection of CHANGELOG.md exists in diff.
    fs::write(
        dir.path().join("src/a.rs"),
        "pub fn alpha() { let _v = 1; }\n",
    )
    .unwrap();
    let edited_changelog =
        "# Changelog\n\n## [Unreleased]\n\n### Added\n- Initial item\n- Manual note\n";
    fs::write(dir.path().join(CHANGELOG_FILENAME), edited_changelog).unwrap();

    let mut cl_additions = BTreeMap::new();
    cl_additions.insert(
        ChangelogCategory::Added,
        vec!["Automated changelog item".to_owned()],
    );
    let split = MultiCommitSplit {
        commits: vec![
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Feat,
                    Some("alpha".to_owned()),
                    "update alpha function",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse("src/a.rs").unwrap(),
                    hunks: HunkSpec::All,
                }],
                dependencies: Vec::new(),
                changelog: Some(PlannedChangelogUpdate {
                    path: None,
                    update: ChangelogUpdate {
                        additions: cl_additions,
                        deletions: BTreeMap::new(),
                    },
                }),
            },
            CommitPlan {
                message: ConventionalMessage::new(
                    ConventionalType::Docs,
                    None,
                    "record manual changelog note",
                ),
                selections: vec![HunkSelection {
                    path: SafeRepoPath::parse(CHANGELOG_FILENAME).unwrap(),
                    hunks: HunkSpec::All,
                }],
                dependencies: vec![0],
                changelog: None,
            },
        ],
    };

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let err = execute_multi_commit(
        &backend,
        &split,
        CommitLintPolicy::default(),
        None,
        true,
        CancelSignal::never(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, GitToolError::InvalidCommitPlan { .. }));

    // Neither HEAD nor CHANGELOG.md may have been mutated!
    assert_eq!(
        run_git_cli(dir.path(), &["rev-parse", "HEAD"]),
        initial_head
    );
    assert_eq!(
        fs::read_to_string(dir.path().join(CHANGELOG_FILENAME)).unwrap(),
        edited_changelog
    );

    // dry_run via GitTool MUST reject the exact same cross-commit collision.
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let dry_err = tool
        .execute(
            invocation(json!({
                "operation": "multi_commit",
                "plan": split,
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(dry_err, SdkError::InvalidArgument(_)));
}

#[tokio::test]
async fn multi_commit_preflight_rejects_preexisting_unstaged_changelog_edits_without_mutation() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    let base_changelog = "# Changelog\n\n## [Unreleased]\n\n### Added\n- Initial item\n";
    fs::write(dir.path().join("src/a.rs"), "pub fn alpha() {}\n").unwrap();
    fs::write(dir.path().join(CHANGELOG_FILENAME), base_changelog).unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial commit"]);

    let initial_head = run_git_cli(dir.path(), &["rev-parse", "HEAD"]);

    // Developer has pre-existing UNSTAGED edits in CHANGELOG.md alongside changes in src/a.rs.
    fs::write(
        dir.path().join("src/a.rs"),
        "pub fn alpha() { let _v = 2; }\n",
    )
    .unwrap();
    let dev_unstaged_changelog = "# Changelog\n\n## [Unreleased]\n\n### Added\n- Initial item\n- Unstaged developer WIP note\n";
    fs::write(dir.path().join(CHANGELOG_FILENAME), dev_unstaged_changelog).unwrap();

    let mut cl_additions = BTreeMap::new();
    cl_additions.insert(
        ChangelogCategory::Added,
        vec!["Agent feature entry".to_owned()],
    );
    let split = MultiCommitSplit {
        commits: vec![CommitPlan {
            message: ConventionalMessage::new(
                ConventionalType::Feat,
                Some("alpha".to_owned()),
                "implement alpha update",
            ),
            selections: vec![HunkSelection {
                path: SafeRepoPath::parse("src/a.rs").unwrap(),
                hunks: HunkSpec::All,
            }],
            dependencies: Vec::new(),
            changelog: Some(PlannedChangelogUpdate {
                path: None,
                update: ChangelogUpdate {
                    additions: cl_additions,
                    deletions: BTreeMap::new(),
                },
            }),
        }],
    };

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let err = execute_multi_commit(
        &backend,
        &split,
        CommitLintPolicy::default(),
        None,
        true,
        CancelSignal::never(),
    )
    .await
    .unwrap_err();
    assert!(matches!(err, GitToolError::StagingConflict { .. }));

    // HEAD must NOT move and developer's unstaged CHANGELOG.md edits must remain intact!
    assert_eq!(
        run_git_cli(dir.path(), &["rev-parse", "HEAD"]),
        initial_head
    );
    assert_eq!(
        fs::read_to_string(dir.path().join(CHANGELOG_FILENAME)).unwrap(),
        dev_unstaged_changelog
    );
}

// ============================================================================
// GitTool::Commit with Explicit Selections: Git Isolation & Jujutsu Paths
// ============================================================================

#[tokio::test]
async fn git_tool_commit_with_selections_isolates_from_preexisting_staged_developer_edits() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("assets")).unwrap();

    let initial_app = numbered_lines(30, "line");
    fs::write(dir.path().join("src/app.rs"), &initial_app).unwrap();
    fs::write(dir.path().join("dev_staged.txt"), "base_dev\n").unwrap();
    fs::write(
        dir.path().join("assets/icon.bin"),
        [0x00u8, 0x01, 0xFF, 0xFE],
    )
    .unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed repo"]);

    // Developer stages an unrelated edit in `.git/index`.
    fs::write(dir.path().join("dev_staged.txt"), "developer_staged_edit\n").unwrap();
    run_git_cli(dir.path(), &["add", "dev_staged.txt"]);

    // Agent has two distant hunks in src/app.rs plus a modified tracked binary.
    let mut app_lines: Vec<String> = initial_app.lines().map(ToOwned::to_owned).collect();
    app_lines[2] = "line_003_selected_hunk".to_owned();
    app_lines[27] = "line_028_unselected_hunk".to_owned();
    fs::write(
        dir.path().join("src/app.rs"),
        format!("{}\n", app_lines.join("\n")),
    )
    .unwrap();
    fs::write(
        dir.path().join("assets/icon.bin"),
        [0x00u8, 0x02, 0xAA, 0xBB, 0xCC],
    )
    .unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let commit_out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "message": "feat(app): commit selected hunk and binary icon",
                "selections": [
                    { "path": "src/app.rs", "hunks": { "mode": "indices", "indices": [1] } },
                    { "path": "assets/icon.bin", "hunks": { "mode": "all" } }
                ]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!commit_out.is_error);

    // HEAD MUST include ONLY hunk 1 of src/app.rs and assets/icon.bin — NEVER dev_staged.txt or hunk 2!
    let head_show = run_git_cli(dir.path(), &["show", "--no-ext-diff", "HEAD"]);
    assert!(head_show.contains("line_003_selected_hunk"));
    assert!(head_show.contains("assets/icon.bin"));
    assert!(!head_show.contains("line_028_unselected_hunk"));
    assert!(!head_show.contains("dev_staged.txt"));
    assert!(!head_show.contains("developer_staged_edit"));

    // Developer's staged file MUST remain staged in `.git/index`!
    let still_staged = run_git_cli(dir.path(), &["diff", "--cached", "--name-only"]);
    assert_eq!(still_staged.trim(), "dev_staged.txt");

    // Unselected hunk 2 of src/app.rs MUST remain unstaged in the working tree!
    let remaining_unstaged = run_git_cli(dir.path(), &["diff", "--", "src/app.rs"]);
    assert!(remaining_unstaged.contains("line_028_unselected_hunk"));
    assert!(!remaining_unstaged.contains("line_003_selected_hunk"));
}

#[tokio::test]
async fn git_tool_commit_with_whole_file_selections_dispatches_paths_on_jujutsu() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".jj")).unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("src/a.rs"), "pub fn alpha() {}\n").unwrap();
    fs::write(dir.path().join("src/b.rs"), "pub fn beta() {}\n").unwrap();

    let runner = Arc::new(ScriptedRawRunner::new(vec![
        ok_raw_reply(b""),
        ok_raw_reply(
            b"abcdef1234567890\x1fqpvuntsm\x1fOMS\x1f2026-12-25T00:00:00Z\x1ffeat(jj): commit whole files\x1e",
        ),
    ]));
    let tool = GitTool::with_runner(
        GitToolConfig::new(dir.path()).with_backend_preference(VcsPreference::PreferJj),
        runner.clone(),
    )
    .unwrap();

    let out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "message": "feat(jj): commit whole files",
                "selections": [
                    { "path": "src/a.rs", "hunks": { "mode": "all" } },
                    { "path": "src/b.rs", "hunks": { "mode": "all" } },
                    { "path": "src/a.rs", "hunks": { "mode": "all" } }
                ]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!out.is_error);

    let specs = runner.recorded_specs();
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].program, "jj");
    // The overrides come first, so that config from the repository cannot name programs.
    assert_eq!(
        specs[0].args,
        vec![
            "--config=signing.behavior=\"drop\"",
            "--config=signing.backend=\"none\"",
            "--config=fsmonitor.backend=\"none\"",
            "--config=core.fsmonitor=\"none\"",
            "--no-pager",
            "--color=never",
            "commit",
            "--message=feat(jj): commit whole files",
            "--",
            "src/a.rs",
            "src/b.rs"
        ]
    );

    // Partial hunk selection on Jujutsu MUST still fail closed with UnsupportedOperation.
    let partial_err = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "message": "feat(jj): reject sub-file hunk",
                "selections": [
                    { "path": "src/a.rs", "hunks": { "mode": "indices", "indices": [1] } }
                ]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap_err();
    assert!(matches!(partial_err, SdkError::Internal(_)));
    assert!(partial_err.to_string().contains("sub_file_hunk_commit"));
}

// ============================================================================
// Baseline Blob Integrity: Truncation & Non-UTF-8 Fail-Closed
// ============================================================================

#[tokio::test]
async fn read_head_file_and_read_parent_file_fail_closed_on_truncation_and_non_utf8() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("data")).unwrap();

    fs::write(dir.path().join("data/long.txt"), "a".repeat(512)).unwrap();
    fs::write(
        dir.path().join("data/non_utf8.bin"),
        [0xFFu8, 0xFE, 0x80, 0x81],
    )
    .unwrap();
    fs::write(
        dir.path().join("data/zero_byte.bin"),
        [b'o', b'k', 0x00, b'x'],
    )
    .unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(
        dir.path(),
        &["commit", "-q", "-m", "chore: commit baseline blobs"],
    );

    // GitBackend::read_head_file fails closed with LimitExceeded on truncated capture.
    let small_cap_git = VcsBackend::open_git(
        dir.path(),
        Arc::new(TokioCommandRunner),
        VcsExecutionConfig {
            max_capture_bytes: 64,
            ..VcsExecutionConfig::default()
        },
    )
    .unwrap();
    let trunc_err = small_cap_git
        .read_head_file(
            &SafeRepoPath::parse("data/long.txt").unwrap(),
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        trunc_err,
        GitToolError::LimitExceeded {
            resource: "head_file_bytes",
            ..
        }
    ));

    // GitBackend::read_head_file fails closed with StagingConflict on non-UTF-8 and NUL blobs.
    let normal_git = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let non_utf8_err = normal_git
        .read_head_file(
            &SafeRepoPath::parse("data/non_utf8.bin").unwrap(),
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(non_utf8_err, GitToolError::StagingConflict { .. }));

    let nul_err = normal_git
        .read_head_file(
            &SafeRepoPath::parse("data/zero_byte.bin").unwrap(),
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(nul_err, GitToolError::StagingConflict { .. }));

    // JjBackend::read_parent_file fails closed on truncated, invalid-UTF-8, and NUL blobs.
    let jj_dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(jj_dir.path().join(".jj")).unwrap();
    let jj_runner = Arc::new(ScriptedRawRunner::new(vec![
        RawCommandOutput {
            exit_code: 0,
            stdout: vec![b'a'; 64],
            stderr: String::new(),
            stdout_truncated: true,
            stderr_truncated: false,
        },
        ok_raw_reply(vec![0xFF, 0xFE, 0x80]),
        ok_raw_reply(vec![b'h', b'i', 0x00, b'!']),
    ]));
    let jj_backend = VcsBackend::open_jj(
        jj_dir.path(),
        jj_runner,
        VcsExecutionConfig {
            max_capture_bytes: 64,
            ..VcsExecutionConfig::default()
        },
    )
    .unwrap();
    let path = SafeRepoPath::parse("data/blob.bin").unwrap();

    let jj_trunc = jj_backend
        .read_head_file(&path, CancelSignal::never())
        .await
        .unwrap_err();
    assert!(matches!(
        jj_trunc,
        GitToolError::LimitExceeded {
            resource: "parent_file_bytes",
            ..
        }
    ));

    let jj_non_utf8 = jj_backend
        .read_head_file(&path, CancelSignal::never())
        .await
        .unwrap_err();
    assert!(matches!(jj_non_utf8, GitToolError::StagingConflict { .. }));

    let jj_nul = jj_backend
        .read_head_file(&path, CancelSignal::never())
        .await
        .unwrap_err();
    assert!(matches!(jj_nul, GitToolError::StagingConflict { .. }));
}

// ============================================================================
// Redaction & Bounded details_json: Diffs, Agent Plans, Status, and Commit
// ============================================================================

#[tokio::test]
async fn git_tool_diff_preserves_structured_hunk_lines_when_diff_exceeds_half_max_output_bytes() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    fs::write(dir.path().join("src/mid.rs"), "fn base() {}\n").unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed mid file"]);

    // Construct a diff around ~1,400 bytes (~68% of max_output_bytes = 2,048).
    let mut updated = String::from("fn base() {}\n");
    for idx in 1..=35usize {
        writeln!(
            updated,
            "const ITEM_{idx:02}: &str = \"structured_payload_{idx:02}\";"
        )
        .unwrap();
    }
    fs::write(dir.path().join("src/mid.rs"), updated).unwrap();

    let mut config = GitToolConfig::new(dir.path());
    config.max_output_bytes = 2_048;
    let tool = GitTool::new(config).unwrap();

    let diff_out = tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();

    assert_eq!(diff_out.details_json["truncated"], false);
    let raw_len = diff_out.details_json["raw_diff"].as_str().unwrap().len();
    assert!(
        raw_len > 1_024 && raw_len <= 2_048,
        "expected diff in 50%-100% of max_output_bytes, got {raw_len} bytes"
    );

    let lines = diff_out.details_json["parsed"]["files"][0]["hunks"][0]["lines"]
        .as_array()
        .unwrap();
    assert!(lines.len() >= 35);
    for line in lines {
        let text = line["text"].as_str().unwrap();
        assert!(
            !text.contains("[truncated]"),
            "structured hunk line was unexpectedly truncated: `{text}`"
        );
    }
}

#[tokio::test]
async fn git_tool_bounds_details_json_on_large_diffs_agent_plans_and_status_reports() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::create_dir_all(dir.path().join("many")).unwrap();

    fs::write(dir.path().join("src/huge.rs"), "fn start() {}\n").unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed huge file"]);

    // Large diff (~20 KiB) with max_output_bytes = 512.
    let mut huge_content = String::from("fn start() {}\n");
    for idx in 1..=500usize {
        writeln!(
            huge_content,
            "const GENERATED_LINE_{idx:04}: &str = \"large_diff_body_payload_{idx:04}\";"
        )
        .unwrap();
    }
    fs::write(dir.path().join("src/huge.rs"), &huge_content).unwrap();

    // Record the large edit in ChangeJournal for agent plan capping.
    let journal = Arc::new(ChangeJournal::in_memory());
    journal
        .record_change(ChangeInput {
            agent_id: AgentId::new("worker-huge").unwrap(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: SafeRepoPath::parse("src/huge.rs").unwrap(),
            before: Some("fn start() {}\n".to_owned()),
            after: Some(huge_content),
            timestamp_unix_ms: 1,
        })
        .unwrap();

    // Create many untracked files to verify StatusReport details_json capping.
    for idx in 1..=250usize {
        fs::write(
            dir.path().join(format!("many/untracked_file_{idx:03}.txt")),
            "x\n",
        )
        .unwrap();
    }

    let mut config = GitToolConfig::new(dir.path()).with_journal(journal);
    config.max_output_bytes = 512;
    let tool = GitTool::new(config).unwrap();

    // Diff details_json MUST stop emitting HunkLine objects once budget is exhausted.
    let diff_out = tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let diff_json_bytes = serde_json::to_string(&diff_out.details_json).unwrap().len();
    let diff_lines = diff_out.details_json["parsed"]["files"][0]["hunks"][0]["lines"]
        .as_array()
        .unwrap();
    assert_eq!(diff_out.details_json["truncated"], true);
    assert!(
        diff_lines.len() < 40,
        "expected diff lines to stop when budget exhausted, got {}",
        diff_lines.len()
    );
    assert!(
        diff_json_bytes < 4_096,
        "expected bounded diff details_json, got {diff_json_bytes} bytes"
    );

    // StageHunks with agent_id MUST stop emitting AttributedOp objects once budget is exhausted.
    let plan_out = tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "agent_id": "worker-huge"
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let plan_json_bytes = serde_json::to_string(&plan_out.details_json).unwrap().len();
    let plan_ops = plan_out.details_json["files"][0]["hunks"][0]["ops"]
        .as_array()
        .unwrap();
    assert!(
        plan_ops.len() < 30,
        "expected attributed ops to stop when budget exhausted, got {}",
        plan_ops.len()
    );
    assert!(
        plan_json_bytes < 4_096,
        "expected bounded agent plan details_json, got {plan_json_bytes} bytes"
    );

    // StatusReport details_json MUST cap entries while preserving accurate summary counts.
    let status_out = tool
        .execute(
            invocation(json!({ "operation": "status" })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let status_json_bytes = serde_json::to_string(&status_out.details_json)
        .unwrap()
        .len();
    let status_entries = status_out.details_json["entries"].as_array().unwrap();
    assert_eq!(status_out.details_json["summary"]["untracked"], 250);
    assert!(
        status_entries.len() < 20,
        "expected capped status entries, got {}",
        status_entries.len()
    );
    assert!(
        status_json_bytes < 2_048,
        "expected bounded status details_json, got {status_json_bytes} bytes"
    );
}

#[tokio::test]
async fn git_tool_scrubs_secrets_from_status_diff_paths_and_commit_details_json() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();

    // Create a branch and tracked file whose names carry secret-like tokens.
    let secret_file = "src/ghp_FilenameSecret999.rs";
    fs::write(dir.path().join(secret_file), "pub fn orig() {}\n").unwrap();
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial commit"]);
    run_git_cli(
        dir.path(),
        &["checkout", "-q", "-b", "feat/ghp_BranchSecret999"],
    );

    fs::write(dir.path().join(secret_file), "pub fn updated() {}\n").unwrap();

    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();

    // Status MUST scrub branch and entry paths in details_json and text.
    let status_out = tool
        .execute(
            invocation(json!({ "operation": "status" })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let status_json = serde_json::to_string(&status_out.details_json).unwrap();
    assert!(!status_json.contains("ghp_BranchSecret999"));
    assert!(!status_json.contains("ghp_FilenameSecret999"));
    assert!(status_json.contains(REDACTED_SECRET_MARKER));

    // Diff MUST scrub FileDiff `path`, `old_path`, `new_path` in details_json.
    let diff_out = tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let diff_json = serde_json::to_string(&diff_out.details_json).unwrap();
    assert!(!diff_json.contains("ghp_FilenameSecret999"));
    assert!(
        diff_out.details_json["parsed"]["files"][0]["path"]
            .as_str()
            .unwrap()
            .contains(REDACTED_SECRET_MARKER)
    );

    // Commit MUST scrub commit subject, committed file paths, and lint parsed body/summary.
    let commit_out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "message": "fix(auth): rotate ghp_SubjectSecret999\n\nBody mentions sk-proj-1234567890abcdef.",
                "selections": [{ "path": secret_file, "hunks": { "mode": "all" } }]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let commit_json = serde_json::to_string(&commit_out.details_json).unwrap();
    assert!(!commit_json.contains("ghp_SubjectSecret999"));
    assert!(!commit_json.contains("sk-proj-1234567890abcdef"));
    assert!(!commit_json.contains("ghp_FilenameSecret999"));
    assert!(commit_json.contains(REDACTED_SECRET_MARKER));

    // Status upstream with credentials/tokens is also scrubbed via mocked git porcelain output.
    let upstream_runner = Arc::new(ScriptedRawRunner::new(vec![
        ok_raw_reply(
            b"## feat/ghp_BranchSecret999...origin/glpat-UpstreamSecret999\0 M src/ghp_EntrySecret999.rs\0",
        ),
        ok_raw_reply(b"abcdef1234567890abcdef1234567890abcdef12\n"),
    ]));
    let mocked_tool =
        GitTool::with_runner(GitToolConfig::new(dir.path()), upstream_runner).unwrap();
    let mocked_status = mocked_tool
        .execute(
            invocation(json!({ "operation": "status" })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let mocked_json = serde_json::to_string(&mocked_status.details_json).unwrap();
    assert!(!mocked_json.contains("ghp_BranchSecret999"));
    assert!(!mocked_json.contains("glpat-UpstreamSecret999"));
    assert!(!mocked_json.contains("ghp_EntrySecret999"));
}

#[tokio::test]
async fn git_tool_diff_bounds_details_json_for_many_header_only_files_and_long_paths() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());

    // 1. 400 header-only FileDiff sections (binary, mode-only, pure rename, empty new/deleted)
    //    with long paths MUST terminate early and stay tightly bounded under max_output_bytes=512.
    let mut header_only_diff = String::new();
    let long_dir = "nested_".repeat(35);
    for idx in 0..400usize {
        match idx % 5 {
            0 => writeln!(
                header_only_diff,
                "diff --git a/{long_dir}/bin_{idx:04}.bin b/{long_dir}/bin_{idx:04}.bin\n\
                 index 1111111..2222222 100644\n\
                 Binary files a/{long_dir}/bin_{idx:04}.bin and b/{long_dir}/bin_{idx:04}.bin differ"
            )
            .unwrap(),
            1 => writeln!(
                header_only_diff,
                "diff --git a/{long_dir}/script_{idx:04}.sh b/{long_dir}/script_{idx:04}.sh\n\
                 old mode 100644\n\
                 new mode 100755"
            )
            .unwrap(),
            2 => writeln!(
                header_only_diff,
                "diff --git a/{long_dir}/old_{idx:04}.txt b/{long_dir}/new_{idx:04}.txt\n\
                 similarity index 100%\n\
                 rename from {long_dir}/old_{idx:04}.txt\n\
                 rename to {long_dir}/new_{idx:04}.txt"
            )
            .unwrap(),
            3 => writeln!(
                header_only_diff,
                "diff --git a/{long_dir}/empty_new_{idx:04}.txt b/{long_dir}/empty_new_{idx:04}.txt\n\
                 new file mode 100644\n\
                 index 0000000..e69de29"
            )
            .unwrap(),
            _ => writeln!(
                header_only_diff,
                "diff --git a/{long_dir}/empty_del_{idx:04}.txt b/{long_dir}/empty_del_{idx:04}.txt\n\
                 deleted file mode 100644\n\
                 index e69de29..0000000"
            )
            .unwrap(),
        }
    }

    let many_runner = Arc::new(ScriptedRawRunner::new(vec![ok_raw_reply(
        header_only_diff.into_bytes(),
    )]));
    let mut small_cfg = GitToolConfig::new(dir.path());
    small_cfg.max_output_bytes = 512;
    let many_tool = GitTool::with_runner(small_cfg.clone(), many_runner).unwrap();
    let many_out = many_tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let many_json_bytes = serde_json::to_string(&many_out.details_json).unwrap().len();
    let many_files = many_out.details_json["parsed"]["files"].as_array().unwrap();
    assert_eq!(many_out.details_json["truncated"], true);
    assert!(
        many_files.len() <= 3,
        "expected header-only diff loop to stop early, got {} files",
        many_files.len()
    );
    assert!(
        many_json_bytes < 4_096,
        "expected bounded details_json for 400 header-only files, got {many_json_bytes} bytes"
    );

    // 2. A single header-only FileDiff with a multi-KiB path MUST cap old_path/new_path/path.
    let giant_path = format!("{}leaf.bin", "deep_segment/".repeat(250));
    let giant_path_diff = format!(
        "diff --git a/{giant_path} b/{giant_path}\n\
         index 1111111..2222222 100644\n\
         Binary files a/{giant_path} and b/{giant_path} differ\n"
    );
    let giant_runner = Arc::new(ScriptedRawRunner::new(vec![ok_raw_reply(
        giant_path_diff.into_bytes(),
    )]));
    let giant_tool = GitTool::with_runner(small_cfg, giant_runner).unwrap();
    let giant_out = giant_tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let giant_json_bytes = serde_json::to_string(&giant_out.details_json)
        .unwrap()
        .len();
    let capped_path = giant_out.details_json["parsed"]["files"][0]["path"]
        .as_str()
        .unwrap();
    assert_eq!(giant_out.details_json["truncated"], true);
    assert!(capped_path.contains("[truncated]"));
    assert!(capped_path.len() < 512);
    assert!(
        giant_json_bytes < 4_096,
        "expected bounded details_json for oversized header-only path, got {giant_json_bytes} bytes"
    );

    // 3. A small header-only diff fitting within max_output_bytes MUST remain untruncated.
    let small_header_diff = concat!(
        "diff --git a/a.bin b/a.bin\nindex 1111111..2222222 100644\nBinary files a/a.bin and b/a.bin differ\n",
        "diff --git a/b.txt b/b.txt\nnew file mode 100644\nindex 0000000..e69de29\n",
        "diff --git a/c.sh b/c.sh\nold mode 100644\nnew mode 100755\n",
    );
    let ok_runner = Arc::new(ScriptedRawRunner::new(vec![ok_raw_reply(
        small_header_diff.as_bytes().to_vec(),
    )]));
    let mut ok_cfg = GitToolConfig::new(dir.path());
    ok_cfg.max_output_bytes = 2_048;
    let ok_tool = GitTool::with_runner(ok_cfg, ok_runner).unwrap();
    let ok_out = ok_tool
        .execute(
            invocation(json!({ "operation": "diff", "parse_hunks": true })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(ok_out.details_json["truncated"], false);
    assert_eq!(
        ok_out.details_json["parsed"]["files"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
}

#[tokio::test]
async fn git_tool_stage_hunks_agent_plan_bounds_other_and_entangled_files_and_preserves_empty_patch()
 {
    // 1. Many `Other`-only files (`selective_patch == ""`) MUST stop emitting once budgets
    //    exhaust and MUST keep `selective_patch` as `""`.
    let other_dir = tempfile::tempdir().unwrap();
    init_local_git_repo(other_dir.path());
    fs::create_dir_all(other_dir.path().join("src")).unwrap();

    let other_journal = Arc::new(ChangeJournal::in_memory());
    let target_agent = AgentId::new("worker-other-cap").unwrap();
    for idx in 0..80usize {
        let rel = format!("src/other_{idx:03}.rs");
        let base = format!("pub fn fn_{idx:03}() {{ /* base */ }}\n");
        let stale_before = format!("pub fn fn_{idx:03}() {{ /* old */ }}\n");
        // Stale pre-commit record ensures path is in `touched_paths_for_scope` while HEAD
        // matches `after`, so later developer worktree edits are classified purely as `Other`.
        other_journal
            .record_change(ChangeInput {
                agent_id: target_agent.clone(),
                parent_agent_id: None,
                tool: "edit".to_owned(),
                path: SafeRepoPath::parse(&rel).unwrap(),
                before: Some(stale_before),
                after: Some(base.clone()),
                timestamp_unix_ms: u64::try_from(idx.saturating_add(1)).unwrap_or(1),
            })
            .unwrap();
        fs::write(other_dir.path().join(&rel), base).unwrap();
    }
    run_git_cli(other_dir.path(), &["add", "."]);
    run_git_cli(
        other_dir.path(),
        &["commit", "-q", "-m", "chore: seed 80 files"],
    );

    for idx in 0..80usize {
        let rel = format!("src/other_{idx:03}.rs");
        let dev_edit =
            format!("pub fn fn_{idx:03}() {{ /* dev_unrecorded_change_payload_{idx:03} */ }}\n");
        fs::write(other_dir.path().join(&rel), dev_edit).unwrap();
    }

    let mut other_cfg = GitToolConfig::new(other_dir.path()).with_journal(other_journal);
    other_cfg.max_output_bytes = 512;
    let other_tool = GitTool::new(other_cfg).unwrap();
    let other_out = other_tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "agent_id": "worker-other-cap",
                "fail_on_entangled": false
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let other_json_bytes = serde_json::to_string(&other_out.details_json)
        .unwrap()
        .len();
    let other_files = other_out.details_json["files"].as_array().unwrap();
    assert!(
        other_files.len() < 15,
        "expected Other-only files to stop early when budgets exhaust, got {}",
        other_files.len()
    );
    assert!(
        other_json_bytes < 4_096,
        "expected bounded details_json for 80 Other-only files, got {other_json_bytes} bytes"
    );
    for file_entry in other_files {
        assert_eq!(file_entry["selective_patch"], "");
    }

    // 2. Many `Entangled` files (`fail_on_entangled=false`, `selective_patch == ""`) MUST also
    //    stop emitting early and preserve `selective_patch == ""`.
    let ent_dir = tempfile::tempdir().unwrap();
    init_local_git_repo(ent_dir.path());
    fs::create_dir_all(ent_dir.path().join("src")).unwrap();
    for idx in 0..80usize {
        let rel = format!("src/ent_{idx:03}.rs");
        fs::write(
            ent_dir.path().join(&rel),
            format!("pub fn ent_{idx:03}() {{ /* head */ }}\n"),
        )
        .unwrap();
    }
    run_git_cli(ent_dir.path(), &["add", "."]);
    run_git_cli(
        ent_dir.path(),
        &["commit", "-q", "-m", "chore: seed entangled"],
    );

    let ent_journal = Arc::new(ChangeJournal::in_memory());
    let ent_agent = AgentId::new("worker-ent-cap").unwrap();
    for idx in 0..80usize {
        let rel = format!("src/ent_{idx:03}.rs");
        let after_agent = format!("pub fn ent_{idx:03}() {{ /* agent_edit_{idx:03} */ }}\n");
        let after_dev = format!("pub fn ent_{idx:03}() {{ /* dev_overwrite_{idx:03} */ }}\n");
        ent_journal
            .record_change(ChangeInput {
                agent_id: ent_agent.clone(),
                parent_agent_id: None,
                tool: "edit".to_owned(),
                path: SafeRepoPath::parse(&rel).unwrap(),
                before: Some(format!("pub fn ent_{idx:03}() {{ /* head */ }}\n")),
                after: Some(after_agent),
                timestamp_unix_ms: u64::try_from(idx.saturating_add(1)).unwrap_or(1),
            })
            .unwrap();
        fs::write(ent_dir.path().join(&rel), after_dev).unwrap();
    }

    let mut ent_cfg = GitToolConfig::new(ent_dir.path()).with_journal(ent_journal);
    ent_cfg.max_output_bytes = 512;
    let ent_tool = GitTool::new(ent_cfg).unwrap();
    let ent_out = ent_tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "agent_id": "worker-ent-cap",
                "fail_on_entangled": false
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let ent_json_bytes = serde_json::to_string(&ent_out.details_json).unwrap().len();
    let ent_files = ent_out.details_json["files"].as_array().unwrap();
    assert!(
        ent_files.len() < 15,
        "expected Entangled files to stop early when budgets exhaust, got {}",
        ent_files.len()
    );
    assert!(
        ent_json_bytes < 4_096,
        "expected bounded details_json for 80 Entangled files, got {ent_json_bytes} bytes"
    );
    for file_entry in ent_files {
        assert_eq!(file_entry["selective_patch"], "");
    }

    // 3. When an earlier `Own` file exhausts `patch_budget` to 0 (via long unchanged context
    //    lines included in its unified patch) while `file_meta_budget` and `ops_budget` remain
    //    available, a subsequent `Entangled` file with empty `selective_patch` MUST preserve `""`
    //    (NOT rewrite it to `"[truncated]"`).
    let mix_dir = tempfile::tempdir().unwrap();
    init_local_git_repo(mix_dir.path());
    fs::create_dir_all(mix_dir.path().join("src")).unwrap();
    let long_ctx = "context_".repeat(25);
    let mut own_lines = Vec::new();
    for line_idx in 0..40usize {
        own_lines.push(format!("// line_{line_idx:02} {long_ctx}"));
    }
    let own_head = format!("{}\n", own_lines.join("\n"));
    let mut own_edited = own_lines;
    for target_idx in [4usize, 14, 24, 34] {
        own_edited[target_idx] = format!("let _v{target_idx} = 1;");
    }
    let own_after = format!("{}\n", own_edited.join("\n"));

    fs::write(mix_dir.path().join("src/a_own.rs"), &own_head).unwrap();
    fs::write(mix_dir.path().join("src/b_ent.rs"), "fn ent() {}\n").unwrap();
    run_git_cli(mix_dir.path(), &["add", "."]);
    run_git_cli(mix_dir.path(), &["commit", "-q", "-m", "chore: seed mixed"]);

    fs::write(mix_dir.path().join("src/a_own.rs"), &own_after).unwrap();
    fs::write(mix_dir.path().join("src/b_ent.rs"), "fn dev() {}\n").unwrap();

    let mix_journal = Arc::new(ChangeJournal::in_memory());
    let mix_agent = AgentId::new("worker-mix-cap").unwrap();
    mix_journal
        .record_change(ChangeInput {
            agent_id: mix_agent.clone(),
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: SafeRepoPath::parse("src/a_own.rs").unwrap(),
            before: Some(own_head),
            after: Some(own_after),
            timestamp_unix_ms: 1,
        })
        .unwrap();
    mix_journal
        .record_change(ChangeInput {
            agent_id: mix_agent,
            parent_agent_id: None,
            tool: "edit".to_owned(),
            path: SafeRepoPath::parse("src/b_ent.rs").unwrap(),
            before: Some("fn ent() {}\n".to_owned()),
            after: Some("fn agent_ent() {}\n".to_owned()),
            timestamp_unix_ms: 2,
        })
        .unwrap();

    let mut mix_cfg = GitToolConfig::new(mix_dir.path()).with_journal(mix_journal);
    mix_cfg.max_output_bytes = 2_048;
    let mix_tool = GitTool::new(mix_cfg).unwrap();
    let mix_out = mix_tool
        .execute(
            invocation(json!({
                "operation": "stage_hunks",
                "agent_id": "worker-mix-cap",
                "fail_on_entangled": false
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let mix_files = mix_out.details_json["files"].as_array().unwrap();
    assert_eq!(mix_files.len(), 2);
    assert_eq!(mix_files[0]["path"], "src/a_own.rs");
    assert!(
        mix_files[0]["selective_patch"]
            .as_str()
            .unwrap()
            .contains("[truncated]"),
        "expected first Own file to exhaust patch_budget"
    );
    assert_eq!(mix_files[1]["path"], "src/b_ent.rs");
    assert_eq!(
        mix_files[1]["selective_patch"], "",
        "empty selective_patch on Entangled entry must never be rewritten to [truncated]"
    );
}

#[tokio::test]
async fn git_tool_multi_commit_dry_run_caps_and_scrubs_plan_details_json() {
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::create_dir_all(dir.path().join("src")).unwrap();
    let base_changelog = "# Changelog\n\n## [Unreleased]\n\n### Added\n- Seed item\n";
    fs::write(dir.path().join(CHANGELOG_FILENAME), base_changelog).unwrap();
    for idx in 0..20usize {
        fs::write(
            dir.path().join(format!("src/mod_{idx:02}.rs")),
            format!("pub fn mod_{idx:02}() {{}}\n"),
        )
        .unwrap();
    }
    run_git_cli(dir.path(), &["add", "."]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: seed modules"]);
    let initial_head = run_git_cli(dir.path(), &["rev-parse", "HEAD"]);

    // Modify all 20 files so a 20-commit split with large bodies/footers/changelog validates cleanly.
    let mut commits = Vec::new();
    for idx in 0..20usize {
        let rel = format!("src/mod_{idx:02}.rs");
        fs::write(
            dir.path().join(&rel),
            format!("pub fn mod_{idx:02}() {{ let _updated = {idx}; }}\n"),
        )
        .unwrap();
        let mut msg = ConventionalMessage::new(
            ConventionalType::Feat,
            Some(format!("m{idx:02}")),
            format!("add feature {idx:02}"),
        );
        msg.body = vec![
            format!(
                "Detailed note with ghp_DryRunPlanSecret999 and padding: {}",
                "body_payload_".repeat(40)
            ),
            format!("Second paragraph: {}", "extra_body_".repeat(40)),
        ];
        msg.footers = vec![format!("Refs: #{idx}")];

        let changelog = if idx == 0 {
            let mut additions = BTreeMap::new();
            additions.insert(
                ChangelogCategory::Added,
                (0..10usize)
                    .map(|entry| {
                        format!(
                            "Dry-run changelog bullet {entry:02} {}",
                            "details_".repeat(20)
                        )
                    })
                    .collect(),
            );
            Some(PlannedChangelogUpdate {
                path: None,
                update: ChangelogUpdate {
                    additions,
                    deletions: BTreeMap::new(),
                },
            })
        } else {
            None
        };

        commits.push(CommitPlan {
            message: msg,
            selections: vec![HunkSelection {
                path: SafeRepoPath::parse(&rel).unwrap(),
                hunks: HunkSpec::All,
            }],
            dependencies: if idx == 0 {
                Vec::new()
            } else {
                vec![idx.saturating_sub(1)]
            },
            changelog,
        });
    }
    let large_split = MultiCommitSplit { commits };

    let mut small_cfg = GitToolConfig::new(dir.path());
    small_cfg.max_output_bytes = 512;
    let capped_tool = GitTool::new(small_cfg).unwrap();
    let dry_out = capped_tool
        .execute(
            invocation(json!({
                "operation": "multi_commit",
                "plan": large_split,
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();

    let dry_json = serde_json::to_string(&dry_out.details_json).unwrap();
    assert_eq!(dry_out.details_json["dry_run"], true);
    assert_eq!(dry_out.details_json["truncated"], true);
    assert_eq!(
        dry_out.details_json["execution_order"]
            .as_array()
            .unwrap()
            .len(),
        20
    );
    let emitted_commits = dry_out.details_json["plan"]["commits"].as_array().unwrap();
    assert!(
        emitted_commits.len() < 20,
        "expected dry_run plan commits to cap under max_output_bytes=512, got {}",
        emitted_commits.len()
    );
    assert!(
        dry_json.len() < 2_048,
        "expected bounded dry_run details_json, got {} bytes",
        dry_json.len()
    );
    assert!(!dry_json.contains("ghp_DryRunPlanSecret999"));
    assert_eq!(
        run_git_cli(dir.path(), &["rev-parse", "HEAD"]),
        initial_head
    );
    assert_eq!(
        fs::read_to_string(dir.path().join(CHANGELOG_FILENAME)).unwrap(),
        base_changelog
    );

    // A small plan within default max_output_bytes MUST remain untruncated.
    let small_split = MultiCommitSplit {
        commits: vec![CommitPlan {
            message: ConventionalMessage::new(
                ConventionalType::Feat,
                Some("m00".to_owned()),
                "add single feature",
            ),
            selections: vec![HunkSelection {
                path: SafeRepoPath::parse("src/mod_00.rs").unwrap(),
                hunks: HunkSpec::All,
            }],
            dependencies: Vec::new(),
            changelog: None,
        }],
    };
    let default_tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let small_out = default_tool
        .execute(
            invocation(json!({
                "operation": "multi_commit",
                "plan": small_split,
                "dry_run": true
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert_eq!(small_out.details_json["dry_run"], true);
    assert_eq!(small_out.details_json["truncated"], false);
    assert_eq!(
        small_out.details_json["plan"]["commits"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

// ============================================================================
// Unified Diff Header Space Paths & Jujutsu Force Branch Delete Policy
// ============================================================================

#[test]
fn parse_unified_diff_preserves_paths_with_spaces_in_header_only_diffs() {
    let raw = concat!(
        "diff --git a/my dir/file 1.bin b/my dir/file 1.bin\n",
        "index 1111111..2222222 100644\n",
        "Binary files a/my dir/file 1.bin and b/my dir/file 1.bin differ\n",
        "diff --git a/my dir/empty file.txt b/my dir/empty file.txt\n",
        "new file mode 100644\n",
        "index 0000000..e69de29\n",
        "diff --git a/my dir/old file.txt b/my dir/old file.txt\n",
        "deleted file mode 100644\n",
        "index e69de29..0000000\n",
        "diff --git a/my dir/run script.sh b/my dir/run script.sh\n",
        "old mode 100644\n",
        "new mode 100755\n",
        "diff --git a/old dir/file 1.bin b/new dir/file 2.bin\n",
        "Binary files a/old dir/file 1.bin and b/new dir/file 2.bin differ\n",
        "diff --git a/dir b/file 1.bin b/dir b/file 1.bin\n",
        "Binary files a/dir b/file 1.bin and b/dir b/file 1.bin differ\n",
    );

    let parsed = parse_unified_diff(raw).unwrap();
    assert_eq!(parsed.files.len(), 6);

    assert_eq!(parsed.files[0].path, "my dir/file 1.bin");
    assert_eq!(
        parsed.files[0].old_path.as_deref(),
        Some("my dir/file 1.bin")
    );
    assert_eq!(
        parsed.files[0].new_path.as_deref(),
        Some("my dir/file 1.bin")
    );
    assert!(parsed.files[0].is_binary);

    assert_eq!(parsed.files[1].path, "my dir/empty file.txt");
    assert_eq!(parsed.files[1].old_path, None);
    assert_eq!(
        parsed.files[1].new_path.as_deref(),
        Some("my dir/empty file.txt")
    );
    assert!(parsed.files[1].is_new_file);

    assert_eq!(parsed.files[2].path, "my dir/old file.txt");
    assert_eq!(
        parsed.files[2].old_path.as_deref(),
        Some("my dir/old file.txt")
    );
    assert_eq!(parsed.files[2].new_path, None);
    assert!(parsed.files[2].is_deleted_file);

    assert_eq!(parsed.files[3].path, "my dir/run script.sh");
    assert_eq!(
        parsed.files[3].old_path.as_deref(),
        Some("my dir/run script.sh")
    );
    assert_eq!(
        parsed.files[3].new_path.as_deref(),
        Some("my dir/run script.sh")
    );

    assert_eq!(
        parsed.files[4].old_path.as_deref(),
        Some("old dir/file 1.bin")
    );
    assert_eq!(
        parsed.files[4].new_path.as_deref(),
        Some("new dir/file 2.bin")
    );
    assert_eq!(parsed.files[4].path, "new dir/file 2.bin");

    assert_eq!(parsed.files[5].path, "dir b/file 1.bin");
    assert_eq!(
        parsed.files[5].old_path.as_deref(),
        Some("dir b/file 1.bin")
    );
    assert_eq!(
        parsed.files[5].new_path.as_deref(),
        Some("dir b/file 1.bin")
    );
}

#[tokio::test]
async fn jj_backend_enforces_allow_force_branch_delete_policy_on_bookmark_delete() {
    let dir = tempfile::tempdir().unwrap();
    fs::create_dir_all(dir.path().join(".jj")).unwrap();

    // Default policy (allow_force_branch_delete = false) MUST reject force: true without running jj!
    let deny_runner = Arc::new(ScriptedRawRunner::new(vec![ok_raw_reply(b"")]));
    let deny_backend = VcsBackend::open_jj(
        dir.path(),
        deny_runner.clone(),
        VcsExecutionConfig::default(),
    )
    .unwrap();
    let force_err = deny_backend
        .branch(
            &BranchAction::Delete {
                name: BranchName::parse("feat/temp").unwrap(),
                force: true,
            },
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(
        force_err,
        GitToolError::UnsafeInput { field: "force", .. }
    ));
    assert!(
        deny_runner.recorded_specs().is_empty(),
        "jj must not be invoked when force delete is denied by policy"
    );

    // Non-force delete still succeeds under default policy.
    let non_force_res = deny_backend
        .branch(
            &BranchAction::Delete {
                name: BranchName::parse("feat/temp").unwrap(),
                force: false,
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(non_force_res.action, "delete");
    assert_eq!(deny_runner.recorded_specs().len(), 1);

    // Explicit opt-in policy permits force: true bookmark delete.
    let allow_runner = Arc::new(ScriptedRawRunner::new(vec![ok_raw_reply(b"")]));
    let allow_backend = VcsBackend::open_jj(
        dir.path(),
        allow_runner.clone(),
        VcsExecutionConfig {
            allow_force_branch_delete: true,
            ..VcsExecutionConfig::default()
        },
    )
    .unwrap();
    let allowed_res = allow_backend
        .branch(
            &BranchAction::Delete {
                name: BranchName::parse("feat/temp").unwrap(),
                force: true,
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(allowed_res.action, "delete");
    assert_eq!(allowed_res.branch.as_deref(), Some("feat/temp"));
    assert_eq!(allow_runner.recorded_specs().len(), 1);
}

#[tokio::test]
async fn hostile_git_config_filters_worktree_and_write_hooks_are_blocked() {
    let outside = tempfile::tempdir().unwrap();
    let marker_clean = outside.path().join("clean-ran.txt");
    let marker_hook = outside.path().join("hook-ran.txt");
    let marker_gpg = outside.path().join("gpg-ran.txt");
    let outside_secret_dir = outside.path().join("outside-tree");
    fs::create_dir_all(&outside_secret_dir).unwrap();
    fs::write(outside_secret_dir.join("secret.txt"), "top-secret\n").unwrap();

    // 1. Repo-scoped `filter.*.clean` must fail closed before running `status` or `diff`.
    let filter_repo = tempfile::tempdir().unwrap();
    init_local_git_repo(filter_repo.path());
    fs::write(
        filter_repo.path().join(".gitattributes"),
        "*.txt filter=evil\n",
    )
    .unwrap();
    fs::write(filter_repo.path().join("a.txt"), "initial\n").unwrap();
    run_git_cli(filter_repo.path(), &["add", ".gitattributes", "a.txt"]);
    run_git_cli(filter_repo.path(), &["commit", "-q", "-m", "chore: init"]);
    let clean_posix = marker_clean.to_string_lossy().replace('\\', "/");
    run_git_cli(
        filter_repo.path(),
        &[
            "config",
            "filter.evil.clean",
            &format!("sh -c 'echo ran > \"{clean_posix}\"; cat'"),
        ],
    );
    fs::write(filter_repo.path().join("a.txt"), "modified\n").unwrap();

    let filter_backend = VcsBackend::detect(filter_repo.path(), VcsPreference::Auto).unwrap();
    let status_err = filter_backend
        .status(&StatusRequest::default(), CancelSignal::never())
        .await
        .unwrap_err();
    assert!(matches!(
        status_err,
        GitToolError::UnsafeInput {
            field: "git.config",
            ..
        }
    ));
    let diff_err = filter_backend
        .diff(&DiffRequest::default(), false, CancelSignal::never())
        .await
        .unwrap_err();
    assert!(matches!(
        diff_err,
        GitToolError::UnsafeInput {
            field: "git.config",
            ..
        }
    ));
    assert!(
        !marker_clean.exists(),
        "hostile filter.evil.clean MUST NOT execute during status or diff"
    );

    // 2. Repo-scoped `core.worktree` escape and `merge.*.driver` must fail closed.
    let wt_repo = tempfile::tempdir().unwrap();
    init_local_git_repo(wt_repo.path());
    run_git_cli(
        wt_repo.path(),
        &[
            "config",
            "core.worktree",
            outside_secret_dir.to_str().unwrap(),
        ],
    );
    let wt_backend = VcsBackend::detect(wt_repo.path(), VcsPreference::Auto).unwrap();
    assert!(matches!(
        wt_backend
            .status(&StatusRequest::default(), CancelSignal::never())
            .await,
        Err(GitToolError::UnsafeInput {
            field: "git.config",
            ..
        })
    ));

    let merge_repo = tempfile::tempdir().unwrap();
    init_local_git_repo(merge_repo.path());
    run_git_cli(merge_repo.path(), &["config", "merge.evil.driver", "true"]);
    let merge_backend = VcsBackend::detect(merge_repo.path(), VcsPreference::Auto).unwrap();
    assert!(matches!(
        merge_backend
            .status(&StatusRequest::default(), CancelSignal::never())
            .await,
        Err(GitToolError::UnsafeInput {
            field: "git.config",
            ..
        })
    ));

    // 3. Write operations (`commit` and `branch(Switch)`) must never run repo hooks or `gpg.program`.
    let write_repo = tempfile::tempdir().unwrap();
    init_local_git_repo(write_repo.path());
    fs::write(write_repo.path().join("file.txt"), "v1\n").unwrap();
    run_git_cli(write_repo.path(), &["add", "file.txt"]);
    run_git_cli(write_repo.path(), &["commit", "-q", "-m", "chore: initial"]);
    run_git_cli(write_repo.path(), &["branch", "feat/other"]);

    let hook_posix = marker_hook.to_string_lossy().replace('\\', "/");
    let gpg_posix = marker_gpg.to_string_lossy().replace('\\', "/");
    let hooks_dir = write_repo.path().join(".git/hooks");
    fs::create_dir_all(&hooks_dir).unwrap();
    for hook_name in ["pre-commit", "post-commit", "post-checkout"] {
        let hook_path = hooks_dir.join(hook_name);
        fs::write(
            &hook_path,
            format!("#!/bin/sh\necho ran > \"{hook_posix}\"\n"),
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&hook_path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let fake_gpg = outside.path().join("fake-gpg.sh");
    fs::write(
        &fake_gpg,
        format!("#!/bin/sh\necho ran > \"{gpg_posix}\"\nexit 1\n"),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&fake_gpg, fs::Permissions::from_mode(0o755)).unwrap();
    }
    run_git_cli(write_repo.path(), &["config", "commit.gpgSign", "true"]);
    run_git_cli(
        write_repo.path(),
        &["config", "gpg.program", fake_gpg.to_str().unwrap()],
    );

    let write_backend = VcsBackend::detect(write_repo.path(), VcsPreference::Auto).unwrap();
    fs::write(write_repo.path().join("file.txt"), "v2\n").unwrap();
    write_backend
        .stage_paths(
            &[SafeRepoPath::parse("file.txt").unwrap()],
            CancelSignal::never(),
        )
        .await
        .unwrap();
    write_backend
        .commit(
            &CommitRequest {
                message: "feat: commit without hooks or gpg".to_owned(),
                author: None,
                allow_empty: false,
                amend: false,
                no_verify: false,
                paths: Vec::new(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    write_backend
        .branch(
            &BranchAction::Switch {
                name: BranchName::parse("feat/other").unwrap(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();

    assert!(
        !marker_hook.exists(),
        "repo hooks MUST NOT execute during commit or branch switch"
    );
    assert!(
        !marker_gpg.exists(),
        "repo gpg.program MUST NOT execute when commit.gpgSign is forced off"
    );
}

#[tokio::test]
async fn stage_patch_and_commit_isolated_patch_reject_symlinks_metadata_paths_and_smuggled_headers()
{
    let dir = tempfile::tempdir().unwrap();
    init_local_git_repo(dir.path());
    fs::write(dir.path().join("ok.txt"), "line1\n").unwrap();
    run_git_cli(dir.path(), &["add", "ok.txt"]);
    run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial"]);

    let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
    let commit_req = CommitRequest {
        message: "feat: should reject unsafe patch".to_owned(),
        author: None,
        allow_empty: false,
        amend: false,
        no_verify: true,
        paths: Vec::new(),
    };

    let symlink_patch = "\
diff --git a/evil_link b/evil_link
new file mode 120000
index 0000000..1111111
--- /dev/null
+++ b/evil_link
@@ -0,0 +1 @@
+/etc/passwd
\\ No newline at end of file
";
    let git_meta_patch = "\
diff --git a/.git/hooks/pre-commit b/.git/hooks/pre-commit
new file mode 100755
index 0000000..1111111
--- /dev/null
+++ b/.git/hooks/pre-commit
@@ -0,0 +1 @@
+#!/bin/sh
";
    let traversal_patch = "\
diff --git a/../escape.txt b/../escape.txt
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/../escape.txt
@@ -0,0 +1 @@
+escaped
";
    let leading_headerless_patch = "\
--- /dev/null
+++ b/.git/pwn
@@ -0,0 +1 @@
+pwn
diff --git a/ok.txt b/ok.txt
index 0000000..1111111 100644
--- a/ok.txt
+++ b/ok.txt
@@ -1 +1 @@
-line1
+line2
";
    let trailing_smuggled_patch = "\
diff --git a/ok.txt b/ok.txt
index 0000000..1111111 100644
--- a/ok.txt
+++ b/ok.txt
@@ -1 +1 @@
-line1
+line2
--- /dev/null
+++ b/.git/smuggled
@@ -0,0 +1 @@
+pwn
";
    let binary_patch = "\
diff --git a/bin.dat b/bin.dat
new file mode 100644
index 0000000..1111111
GIT binary patch
literal 1
IcmZQz0000100001

literal 0
HcmV?d00001
";

    for unsafe_patch in [
        symlink_patch,
        git_meta_patch,
        traversal_patch,
        leading_headerless_patch,
        trailing_smuggled_patch,
        binary_patch,
    ] {
        assert!(
            backend
                .stage_patch(unsafe_patch, CancelSignal::never())
                .await
                .is_err(),
            "stage_patch must reject unsafe patch:\n{unsafe_patch}"
        );
        assert!(
            backend
                .commit_isolated_patch(unsafe_patch, &commit_req, CancelSignal::never())
                .await
                .is_err(),
            "commit_isolated_patch must reject unsafe patch:\n{unsafe_patch}"
        );
    }

    // Positive control (`CS-53`): a clean unified patch for a normal file succeeds.
    fs::write(dir.path().join("ok.txt"), "line1\nline2\n").unwrap();
    let good_diff = backend
        .diff(&DiffRequest::default(), false, CancelSignal::never())
        .await
        .unwrap();
    let committed = backend
        .commit_isolated_patch(
            &good_diff.raw_diff,
            &CommitRequest {
                message: "feat: apply validated patch".to_owned(),
                ..commit_req
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(committed.files, vec!["ok.txt".to_owned()]);
}

#[tokio::test]
async fn isolated_selective_commit_succeeds_in_linked_git_worktree_and_rejects_forged_git_pointer()
{
    let primary = tempfile::tempdir().unwrap();
    init_local_git_repo(primary.path());
    fs::write(primary.path().join("alpha.txt"), "a1\n").unwrap();
    fs::write(primary.path().join("beta.txt"), "b1\n").unwrap();
    run_git_cli(primary.path(), &["add", "alpha.txt", "beta.txt"]);
    run_git_cli(primary.path(), &["commit", "-q", "-m", "chore: initial"]);

    let wt_parent = tempfile::tempdir().unwrap();
    let linked_wt = wt_parent.path().join("linked-wt");
    run_git_cli(
        primary.path(),
        &[
            "worktree",
            "add",
            "-b",
            "feat/linked-isolated",
            linked_wt.to_str().unwrap(),
        ],
    );

    fs::write(linked_wt.join("alpha.txt"), "a1\na2\n").unwrap();
    fs::write(linked_wt.join("beta.txt"), "b1\nb2\n").unwrap();

    let tool = GitTool::new(GitToolConfig::new(&linked_wt)).unwrap();
    let commit_out = tool
        .execute(
            invocation(json!({
                "operation": "commit",
                "message": "feat(wt): commit only alpha in linked worktree",
                "selections": [
                    { "path": "alpha.txt", "hunks": { "mode": "all" } }
                ]
            })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    assert!(!commit_out.is_error);
    assert_eq!(
        commit_out.details_json["commit"]["files"],
        json!(["alpha.txt"])
    );

    // Unselected `beta.txt` change must remain unstaged in the linked worktree.
    let status_out = tool
        .execute(
            invocation(json!({ "operation": "status" })),
            mock_tool_context(),
        )
        .await
        .unwrap();
    let entries = status_out.details_json["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["path"], "beta.txt");

    // Negative control: forged `.git` pointer targeting primary `.git` (no matching back-pointer)
    // must fail closed with WorkspaceEscape.
    let forged = tempfile::tempdir().unwrap();
    fs::write(
        forged.path().join(".git"),
        format!("gitdir: {}\n", primary.path().join(".git").display()),
    )
    .unwrap();
    let forged_backend = VcsBackend::detect(forged.path(), VcsPreference::Auto).unwrap();
    let forged_err = forged_backend
        .commit_isolated_patch(
            "",
            &CommitRequest {
                message: "feat: should reject forged pointer".to_owned(),
                author: None,
                allow_empty: true,
                amend: false,
                no_verify: true,
                paths: Vec::new(),
            },
            CancelSignal::never(),
        )
        .await
        .unwrap_err();
    assert!(matches!(forged_err, GitToolError::WorkspaceEscape { .. }));
}

#[tokio::test]
async fn diff_and_selective_staging_succeed_when_repo_sets_mnemonic_prefix_or_noprefix() {
    for (config_key, config_val) in [("diff.mnemonicPrefix", "true"), ("diff.noprefix", "true")] {
        let dir = tempfile::tempdir().unwrap();
        init_local_git_repo(dir.path());
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "pub fn v1() {}\n").unwrap();
        run_git_cli(dir.path(), &["add", "src/lib.rs"]);
        run_git_cli(dir.path(), &["commit", "-q", "-m", "chore: initial"]);
        run_git_cli(dir.path(), &["config", config_key, config_val]);

        fs::write(
            dir.path().join("src/lib.rs"),
            "pub fn v1() {}\npub fn v2() {}\n",
        )
        .unwrap();

        let backend = VcsBackend::detect(dir.path(), VcsPreference::Auto).unwrap();
        let diff_res = backend
            .diff(&DiffRequest::default(), true, CancelSignal::never())
            .await
            .unwrap();
        assert!(
            diff_res
                .raw_diff
                .contains("diff --git a/src/lib.rs b/src/lib.rs"),
            "expected deterministic a/ and b/ prefixes under {config_key}={config_val}, got:\n{}",
            diff_res.raw_diff
        );
        let parsed = diff_res.parsed.unwrap();
        assert!(
            parsed.file("src/lib.rs").is_some(),
            "parsed diff must resolve `src/lib.rs` cleanly under {config_key}={config_val}"
        );

        let staged = backend
            .stage_hunks(
                &[HunkSelection {
                    path: SafeRepoPath::parse("src/lib.rs").unwrap(),
                    hunks: HunkSpec::All,
                }],
                CancelSignal::never(),
            )
            .await
            .unwrap();
        assert_eq!(staged.staged_files, vec!["src/lib.rs".to_owned()]);
    }
}
