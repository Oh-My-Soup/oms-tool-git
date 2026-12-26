//! Tests on real repositories: the user's own Git config applies, config of the repository cannot
//! run programs, selective commits keep unfinished operations and concurrent work intact, and the
//! tool schema offers only what works.

use std::{
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, ContentBlock, LogicalCallId, SessionId, ToolInvocation, ToolOutput, TurnId,
};
use oms_sdk::{
    CancelSignal, DenyAllHostCapProxy, EarlierSettled, ProgressReporter, Tool, ToolExecutionContext,
};
use oms_tool_git::{
    ChangeJournal, CommandOutput, CommandRunner, CommandSpec, CommitRequest, GitTool,
    GitToolConfig, GitToolError, HunkSelection, HunkSpec, LogRequest, RawCommandOutput,
    SafeRepoPath, StatusRequest, TokioCommandRunner, VcsBackend, VcsExecutionConfig, VcsPreference,
};
use serde_json::{Value, json};

// ============================================================================
// Helpers
// ============================================================================

type Hook = Box<dyn Fn(&CommandSpec) + Send + Sync>;

/// Runs real commands with `home` as the user's home directory, and calls `before` ahead of each.
struct HomeRunner {
    home: PathBuf,
    before: Hook,
}

impl std::fmt::Debug for HomeRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("HomeRunner").finish_non_exhaustive()
    }
}

impl HomeRunner {
    fn new(home: &Path, before: Hook) -> Arc<Self> {
        Arc::new(Self {
            home: home.to_path_buf(),
            before,
        })
    }

    fn prepare(&self, spec: CommandSpec) -> CommandSpec {
        (self.before)(&spec);
        let home = self.home.to_str().unwrap();
        spec.with_env("HOME", home)
            .with_env("USERPROFILE", home)
            .with_env("XDG_CONFIG_HOME", home)
    }
}

#[async_trait]
impl CommandRunner for HomeRunner {
    async fn run(
        &self,
        spec: CommandSpec,
        cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError> {
        TokioCommandRunner.run(self.prepare(spec), cancel).await
    }

    async fn run_raw(
        &self,
        spec: CommandSpec,
        cancel: CancelSignal,
    ) -> Result<RawCommandOutput, GitToolError> {
        TokioCommandRunner.run_raw(self.prepare(spec), cancel).await
    }
}

/// A repository and the home directory of its user, whose name is `Global User`.
struct Fixture {
    root: tempfile::TempDir,
}

impl Fixture {
    fn new(global_config: &str) -> Self {
        let fixture = Self {
            root: tempfile::tempdir().unwrap(),
        };
        fs::create_dir_all(fixture.repo()).unwrap();
        fs::create_dir_all(fixture.home()).unwrap();
        fs::write(
            fixture.home().join(".gitconfig"),
            format!("[user]\n\tname = Global User\n\temail = global@example.com\n{global_config}"),
        )
        .unwrap();
        fixture.git(&["init", "-q", "-b", "main"]);
        fixture
    }

    fn repo(&self) -> PathBuf {
        self.root.path().join("repo")
    }

    fn home(&self) -> PathBuf {
        self.root.path().join("home")
    }

    fn command(&self) -> Command {
        let mut command = Command::new("git");
        command
            .current_dir(self.repo())
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("HOME", self.home())
            .env("USERPROFILE", self.home())
            .env("XDG_CONFIG_HOME", self.home());
        command
    }

    fn git(&self, args: &[&str]) -> String {
        let output = self.command().args(args).output().unwrap();
        assert!(
            output.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    /// For commands that stop with a conflict.
    fn git_conflicting(&self, args: &[&str]) {
        let output = self.command().args(args).output().unwrap();
        assert!(!output.status.success(), "git {args:?} did not conflict");
    }

    fn write(&self, path: &str, content: &str) {
        fs::write(self.repo().join(path), content).unwrap();
    }

    fn commit_all(&self, message: &str) {
        self.git(&["add", "-A"]);
        self.git(&["commit", "-q", "-m", message]);
    }

    fn backend(&self) -> VcsBackend {
        self.backend_with(Box::new(|_| {}))
    }

    fn backend_with(&self, before: Hook) -> VcsBackend {
        VcsBackend::open_git(
            &self.repo(),
            HomeRunner::new(&self.home(), before),
            VcsExecutionConfig::default(),
        )
        .unwrap()
    }

    async fn call(&self, arguments_json: Value) -> ToolOutput {
        let tool = GitTool::with_runner(
            GitToolConfig::new(self.repo()),
            HomeRunner::new(&self.home(), Box::new(|_| {})),
        )
        .unwrap();
        tool.execute(
            ToolInvocation {
                logical_call_id: LogicalCallId::initial(),
                tool_id: "git".to_owned(),
                arguments_json,
                session_id: SessionId::initial(),
                branch_id: BranchId::initial(),
                turn_id: TurnId::initial(),
                binding: None,
                granted_capabilities: Vec::new(),
            },
            ToolExecutionContext {
                host_caps: Arc::new(DenyAllHostCapProxy::new("local")),
                progress: ProgressReporter::noop(LogicalCallId::initial()),
                cancel: CancelSignal::never(),
                earlier_settled: EarlierSettled::default(),
            },
        )
        .await
        .unwrap()
    }
}

fn request(message: &str) -> CommitRequest {
    CommitRequest {
        message: message.to_owned(),
        author: None,
        allow_empty: false,
        amend: false,
        no_verify: false,
        paths: Vec::new(),
    }
}

fn whole_file(path: &str) -> Vec<HunkSelection> {
    vec![HunkSelection {
        path: SafeRepoPath::parse(path).unwrap(),
        hunks: HunkSpec::All,
    }]
}

fn text_of(output: &ToolOutput) -> &str {
    match output.content_blocks.first() {
        Some(ContentBlock::Text { text }) => text,
        other => panic!("expected text, got {other:?}"),
    }
}

// ============================================================================
// Config of the user
// ============================================================================

#[tokio::test]
async fn commits_use_the_global_identity() {
    let fixture = Fixture::new("");
    let backend = fixture.backend();

    fixture.write("a.txt", "one\n");
    backend
        .commit_selections(
            &whole_file("a.txt"),
            &request("feat: selective"),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    fixture.write("a.txt", "two\n");
    fixture.git(&["add", "a.txt"]);
    backend
        .commit(&request("feat: plain"), CancelSignal::never())
        .await
        .unwrap();

    assert_eq!(
        fixture.git(&["log", "--format=%s|%an <%ae>|%cn <%ce>"]),
        "feat: plain|Global User <global@example.com>|Global User <global@example.com>\n\
         feat: selective|Global User <global@example.com>|Global User <global@example.com>\n"
    );
}

#[tokio::test]
async fn global_autocrlf_keeps_line_endings_out_of_commits() {
    let fixture = Fixture::new("[core]\n\tautocrlf = true\n");
    for path in ["staged.txt", "selected.txt"] {
        fixture.write(path, "one\r\ntwo\r\nthree\r\n");
    }
    fixture.commit_all("chore: initial");
    for path in ["staged.txt", "selected.txt"] {
        fixture.write(path, "one\r\nchanged\r\nthree\r\n");
    }

    let backend = fixture.backend();
    backend
        .commit_selections(
            &whole_file("selected.txt"),
            &request("fix: selected"),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    backend
        .stage_paths(
            &[SafeRepoPath::parse("staged.txt").unwrap()],
            CancelSignal::never(),
        )
        .await
        .unwrap();
    backend
        .commit(&request("fix: staged"), CancelSignal::never())
        .await
        .unwrap();

    for (revision, path) in [("HEAD~1", "selected.txt"), ("HEAD", "staged.txt")] {
        assert_eq!(
            fixture.git(&["show", &format!("{revision}:{path}")]),
            "one\nchanged\nthree\n"
        );
        assert_eq!(
            fixture.git(&["show", "--numstat", "--format=", revision]),
            format!("1\t1\t{path}\n")
        );
    }
    assert_eq!(fixture.git(&["status", "--porcelain"]), "");
}

#[tokio::test]
async fn global_ignore_file_and_filters_apply() {
    let fixture = Fixture::new("[filter \"shout\"]\n\tclean = tr a-z A-Z\n");
    fs::create_dir_all(fixture.home().join("git")).unwrap();
    fs::write(fixture.home().join("git/ignore"), "*.secret\n").unwrap();
    fixture.write("private.secret", "token\n");
    fixture.write(".gitattributes", "*.big filter=shout\n");
    fixture.write("model.big", "weights\n");

    let backend = fixture.backend();
    let status = backend
        .status(&StatusRequest::default(), CancelSignal::never())
        .await
        .unwrap();
    let paths: Vec<&str> = status
        .entries
        .iter()
        .map(|entry| entry.path.as_str())
        .collect();
    assert_eq!(paths, [".gitattributes", "model.big"]);

    backend
        .stage_paths(
            &[SafeRepoPath::parse("model.big").unwrap()],
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(
        fixture.git(&["cat-file", "blob", ":model.big"]),
        "WEIGHTS\n"
    );
}

#[tokio::test]
async fn output_settings_of_the_user_do_not_break_parsing() {
    let fixture = Fixture::new(
        "[column]\n\tui = always\n[color]\n\tui = always\n[diff]\n\tcontext = 0\n\tsrcPrefix = x/\n\tdstPrefix = y/\n",
    );
    fixture.write("a.txt", "one\ntwo\nthree\n");
    fixture.commit_all("chore: initial");
    fixture.git(&["branch", "other"]);
    fixture.write("a.txt", "one\nchanged\nthree\n");

    fixture
        .call(json!({
            "operation": "commit",
            "message": "fix: change",
            "selections": [{ "path": "a.txt", "hunks": { "mode": "indices", "indices": [1] } }]
        }))
        .await;
    let branches = fixture
        .call(json!({ "operation": "branch", "action": "list" }))
        .await;

    assert_eq!(
        fixture.git(&["show", "HEAD:a.txt"]),
        "one\nchanged\nthree\n"
    );
    assert_eq!(text_of(&branches), "* main\n  other");
}

// ============================================================================
// Config of the repository
// ============================================================================

#[tokio::test]
async fn log_does_not_run_the_signature_program_of_the_repository() {
    let fixture = Fixture::new("");
    fixture.write("a.txt", "one\n");
    fixture.commit_all("chore: initial");

    // A commit with a signature header, which makes Git start the checker.
    let commit = fixture.git(&["cat-file", "commit", "HEAD"]);
    let signed = commit.replacen(
        "\n\n",
        "\ngpgsig -----BEGIN PGP SIGNATURE-----\n \n AAAA\n -----END PGP SIGNATURE-----\n\n",
        1,
    );
    let mut hash_object = fixture
        .command()
        .args(["hash-object", "-t", "commit", "-w", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    hash_object
        .stdin
        .take()
        .unwrap()
        .write_all(signed.as_bytes())
        .unwrap();
    let object = hash_object.wait_with_output().unwrap();
    assert!(object.status.success());
    let object_id = String::from_utf8(object.stdout).unwrap();
    fixture.git(&["reset", "-q", "--hard", object_id.trim()]);

    let marker = fixture.root.path().join("checker-ran");
    let checker = fixture.root.path().join("checker.sh");
    fs::write(
        &checker,
        format!(
            "#!/bin/sh\necho ran > '{}'\nexit 1\n",
            marker.to_str().unwrap().replace('\\', "/")
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&checker, fs::Permissions::from_mode(0o755)).unwrap();
    }
    fixture.git(&["config", "log.showSignature", "true"]);
    fixture.git(&["config", "gpg.program", checker.to_str().unwrap()]);

    let entries = fixture
        .backend()
        .log(&LogRequest::default(), CancelSignal::never())
        .await
        .unwrap();
    assert_eq!(entries.len(), 1);
    assert!(!marker.exists(), "the checker ran");

    // Proof that this repository would run it without the override.
    fixture.git(&["log"]);
    assert!(marker.exists());
}

#[tokio::test]
async fn repository_config_that_names_programs_is_refused() {
    for key in [
        "hook.evil.command",
        "lfs.customtransfer.evil.path",
        "lfs.extension.evil.clean",
        "lfs.extension.evil.smudge",
    ] {
        let fixture = Fixture::new("");
        fixture.git(&["config", key, "evil"]);
        let refused = fixture
            .backend()
            .status(&StatusRequest::default(), CancelSignal::never())
            .await;
        assert!(
            matches!(
                refused,
                Err(GitToolError::UnsafeInput {
                    field: "git.config",
                    ..
                })
            ),
            "{key} was accepted"
        );
    }
}

#[tokio::test]
async fn result_names_the_hooks_and_signing_that_were_left_out() {
    let fixture = Fixture::new("[commit]\n\tgpgSign = true\n");
    fs::create_dir_all(fixture.repo().join(".git/hooks")).unwrap();
    for hook in ["pre-commit", "post-commit"] {
        fs::write(
            fixture.repo().join(".git/hooks").join(hook),
            "#!/bin/sh\nexit 1\n",
        )
        .unwrap();
    }

    fixture.write("a.txt", "one\n");
    let output = fixture
        .call(json!({
            "operation": "commit",
            "message": "feat: add a",
            "selections": [{ "path": "a.txt", "hunks": { "mode": "all" } }]
        }))
        .await;
    let text = text_of(&output);
    assert!(
        text.contains("Git hooks not run: pre-commit, post-commit"),
        "{text}"
    );
    assert!(text.contains("commit not signed"), "{text}");

    fixture.git(&["config", "commit.gpgSign", "false"]);
    fixture.write("a.txt", "two\n");
    let mut without_checks = request("fix: change a");
    without_checks.no_verify = true;
    let result = fixture
        .backend()
        .commit_selections(&whole_file("a.txt"), &without_checks, CancelSignal::never())
        .await
        .unwrap();
    assert_eq!(result.skipped, ["Git hooks not run: post-commit"]);
}

// ============================================================================
// Selective commits
// ============================================================================

/// `main` and `side` change `shared.txt` differently, and `free.txt` has an uncommitted change
/// after `operation` stopped with a conflict.
fn conflicted_fixture(operation: &[&str]) -> Fixture {
    let fixture = Fixture::new("");
    fixture.write("shared.txt", "base\n");
    fixture.write("free.txt", "base\n");
    fixture.commit_all("chore: initial");
    fixture.git(&["switch", "-q", "-c", "side"]);
    fixture.write("shared.txt", "side\n");
    fixture.commit_all("feat: side");
    fixture.git(&["switch", "-q", "main"]);
    fixture.write("shared.txt", "main\n");
    fixture.commit_all("feat: main");

    fixture.git_conflicting(operation);
    fixture.write("shared.txt", "resolved\n");
    fixture.git(&["add", "shared.txt"]);
    fixture.write("free.txt", "edited\n");
    fixture
}

#[tokio::test]
async fn selective_commit_is_refused_during_unfinished_operations() {
    for (operation, name) in [
        (["merge", "side"], "merge"),
        (["cherry-pick", "side"], "cherry-pick"),
        (["rebase", "side"], "rebase"),
    ] {
        let fixture = conflicted_fixture(&operation);
        let head = fixture.git(&["rev-parse", "HEAD"]);
        let status = fixture.git(&["status"]);

        let refused = fixture
            .backend()
            .commit_selections(
                &whole_file("free.txt"),
                &request("fix: free"),
                CancelSignal::never(),
            )
            .await
            .unwrap_err();

        assert!(
            matches!(&refused, GitToolError::StagingConflict { message } if message.contains(name)),
            "{name}: {refused}"
        );
        assert_eq!(fixture.git(&["rev-parse", "HEAD"]), head, "{name}");
        assert_eq!(fixture.git(&["status"]), status, "{name}");
    }
}

#[tokio::test]
async fn whole_commit_still_concludes_a_merge() {
    let fixture = conflicted_fixture(&["merge", "side"]);
    fixture
        .backend()
        .commit(&request("chore: merge side"), CancelSignal::never())
        .await
        .unwrap();
    let parents = fixture.git(&["log", "-1", "--format=%P"]);
    assert_eq!(parents.split_whitespace().count(), 2);
}

#[tokio::test]
async fn cancelling_while_the_branch_moves_leaves_no_staged_revert() {
    let fixture = Fixture::new("");
    fixture.write("a.txt", "one\n");
    fixture.commit_all("chore: initial");
    fixture.write("a.txt", "two\n");

    let (cancel_sender, cancel) = CancelSignal::channel();
    let backend = fixture.backend_with(Box::new(move |spec| {
        if spec.args.iter().any(|arg| arg == "update-ref") {
            cancel_sender.send_replace(true);
        }
    }));
    backend
        .commit_selections(&whole_file("a.txt"), &request("fix: change a"), cancel)
        .await
        .unwrap();

    assert_eq!(fixture.git(&["show", "HEAD:a.txt"]), "two\n");
    assert_eq!(fixture.git(&["status", "--porcelain"]), "");
}

#[tokio::test]
async fn selective_commit_does_not_revert_a_commit_made_meanwhile() {
    let fixture = Arc::new(Fixture::new(""));
    fixture.write("a.txt", "one\n");
    fixture.write("b.txt", "one\n");
    fixture.commit_all("chore: initial");
    fixture.write("a.txt", "two\n");

    let other = Arc::clone(&fixture);
    let backend = fixture.backend_with(Box::new(move |spec| {
        if spec.args.iter().any(|arg| arg == "commit-tree") {
            other.write("b.txt", "from someone else\n");
            other.git(&["commit", "-q", "-m", "fix: b", "--", "b.txt"]);
        }
    }));
    let refused = backend
        .commit_selections(
            &whole_file("a.txt"),
            &request("fix: change a"),
            CancelSignal::never(),
        )
        .await
        .unwrap_err();

    assert!(matches!(refused, GitToolError::StagingConflict { .. }));
    assert_eq!(fixture.git(&["log", "-1", "--format=%s"]), "fix: b\n");
    assert_eq!(fixture.git(&["status", "--porcelain"]), " M a.txt\n");
}

#[tokio::test]
async fn amending_selected_changes_keeps_author_and_parent() {
    let fixture = Fixture::new("");
    fixture.write("a.txt", "one\n");
    fixture.write("b.txt", "one\n");
    fixture.commit_all("chore: initial");
    fixture.write("a.txt", "two\n");
    fixture.git(&["add", "a.txt"]);
    fixture.git(&[
        "commit",
        "-q",
        "-m",
        "fix: a",
        "--author=First Author <first@example.com>",
        "--date=2020-01-02T03:04:05+0200",
    ]);
    fixture.write("b.txt", "two\n");

    let mut amend = request("fix: a and b\n\n\n\nMore.");
    amend.amend = true;
    fixture
        .backend()
        .commit_selections(&whole_file("b.txt"), &amend, CancelSignal::never())
        .await
        .unwrap();

    assert_eq!(
        fixture.git(&["log", "--format=%an|%aI|%cn|%B"]),
        "First Author|2020-01-02T03:04:05+02:00|Global User|fix: a and b\n\nMore.\n\n".to_owned()
            + &fixture.git(&["log", "-1", "--format=%an|%aI|%cn|%B", "HEAD~1"])
    );
    assert_eq!(
        fixture.git(&["show", "--name-only", "--format="]),
        "a.txt\nb.txt\n"
    );
}

#[tokio::test]
async fn amending_a_commit_into_nothing_is_refused() {
    let fixture = Fixture::new("");
    fixture.write("a.txt", "one\n");
    fixture.commit_all("chore: initial");
    fixture.write("a.txt", "two\n");
    fixture.commit_all("fix: a");
    fixture.write("a.txt", "one\n");
    let head = fixture.git(&["rev-parse", "HEAD"]);

    let mut amend = request("fix: a");
    amend.amend = true;
    let refused = fixture
        .backend()
        .commit_selections(&whole_file("a.txt"), &amend, CancelSignal::never())
        .await
        .unwrap_err();

    assert!(matches!(refused, GitToolError::PatchError { .. }));
    assert_eq!(fixture.git(&["rev-parse", "HEAD"]), head);
    assert_eq!(fixture.git(&["status", "--porcelain"]), " M a.txt\n");
}

// ============================================================================
// Tool schema
// ============================================================================

fn assert_schema_is_portable(path: &str, schema: &Value) {
    let Some(object) = schema.as_object() else {
        return;
    };
    if object.get("type") == Some(&json!("array")) {
        assert!(object.contains_key("items"), "{path} has no `items`");
    }
    if let Some(items) = object.get("items") {
        assert_schema_is_portable(&format!("{path}[]"), items);
    }

    let properties = object.get("properties").and_then(Value::as_object);
    for (name, property) in properties.into_iter().flatten() {
        assert!(
            name.bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_'),
            "{path}.{name} is not accepted as a property name by every provider"
        );
        assert_schema_is_portable(&format!("{path}.{name}"), property);
    }
}

#[test]
fn schema_describes_every_array_and_offers_agent_scope_only_with_a_journal() {
    let dir = tempfile::tempdir().unwrap();
    let plain = GitTool::new(GitToolConfig::new(dir.path()))
        .unwrap()
        .descriptor();
    let with_journal = GitTool::new(
        GitToolConfig::new(dir.path()).with_journal(Arc::new(ChangeJournal::in_memory())),
    )
    .unwrap()
    .descriptor();

    assert_schema_is_portable("git", &plain.input_schema_json);
    for field in ["agent_id", "include_subagents", "fail_on_entangled"] {
        assert!(plain.input_schema_json["properties"].get(field).is_none());
        assert!(
            with_journal.input_schema_json["properties"]
                .get(field)
                .is_some()
        );
    }
    assert!(!plain.description.contains("per-agent"));
    assert!(with_journal.description.contains("per-agent"));
}

#[test]
fn input_that_follows_the_schema_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let tool = GitTool::new(GitToolConfig::new(dir.path())).unwrap();
    let selections = json!([
        { "path": "a.txt", "hunks": { "mode": "all" } },
        { "path": "b.txt", "hunks": { "mode": "indices", "indices": [1, 2] } },
        { "path": "c.txt", "hunks": { "mode": "line_range", "start": 1, "end": 9 } }
    ]);
    let entries = json!({ "breaking_changes": ["x"], "added": ["y"] });

    for arguments in [
        json!({ "operation": "stage_hunks", "selections": selections }),
        json!({ "operation": "changelog", "entries": entries, "deletions": entries }),
        json!({
            "operation": "multi_commit",
            "plan": { "commits": [{
                "message": {
                    "commit_type": "feat",
                    "scope": "core",
                    "summary": "add y",
                    "body": ["why"],
                    "footers": ["Fixes #1"]
                },
                "selections": selections,
                "dependencies": [0],
                "changelog": {
                    "path": "CHANGELOG.md",
                    "update": { "additions": entries, "deletions": entries }
                }
            }] }
        }),
    ] {
        tool.invocation_capabilities(&arguments).unwrap();
    }
}

#[tokio::test]
async fn planted_jj_directory_does_not_hide_the_git_repository() {
    let fixture = Fixture::new("");
    fs::create_dir_all(fixture.repo().join("sub/.jj/repo")).unwrap();
    fixture.write("sub/a.txt", "one\n");

    let backend = VcsBackend::detect_with_runner(
        &fixture.repo(),
        &fixture.repo().join("sub"),
        VcsPreference::Auto,
        HomeRunner::new(&fixture.home(), Box::new(|_| {})),
        VcsExecutionConfig::default(),
    )
    .unwrap();
    let status = backend
        .status(&StatusRequest::default(), CancelSignal::never())
        .await
        .unwrap();
    assert_eq!(status.entries.first().unwrap().path, "sub/a.txt");
}
