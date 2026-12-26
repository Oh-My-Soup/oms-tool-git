//! Hardened, bounded, non-interactive subprocess runner for Git and Jujutsu (`CS-19`, `CS-37`,
//! `CS-54`, `R13`, `R19`).
//!
//! - Spawns every subprocess via [`oms_confinement::spawn_clean_env`] (`env_clear()` + minimal
//!   non-secret allowlist) so ambient API keys, tokens, and dangerous `GIT_*` override variables
//!   never leak into child processes (`CS-54`, `R19`).
//! - Resolves bare VCS executables (`git`/`jj`) strictly from safe absolute `PATH` directories
//!   outside the untrusted workspace (`R13`).
//! - Pins `LC_MESSAGES=C`, `GIT_TERMINAL_PROMPT=0`, `GIT_ASKPASS=true`, `GIT_EDITOR=true`,
//!   `GIT_OPTIONAL_LOCKS=0`, `GIT_ALLOW_PROTOCOL=none`, `GIT_NO_LAZY_FETCH=1`, and
//!   `SSH_ASKPASS=false` so subprocesses never block on TTY prompts or initiate network access.
//! - Leaves the user's global and system Git config active: identity, line endings, LFS filters,
//!   and the ignore file live there, and a commit made without them is wrong.
//! - Caps captured stdout/stderr bytes before allocating unbounded buffers (`CS-37`).
//! - Enforces hard timeouts, cooperative [`CancelSignal`] cancellation, and whole process-tree
//!   termination via [`oms_confinement::ProcessTree`] (`CS-19`).

use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    time::Duration,
};

use async_trait::async_trait;
use oms_confinement::{CHILD_LOCALE, StdioConfig, default_search_path, spawn_clean_env};
use oms_sdk::CancelSignal;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

use crate::error::GitToolError;

/// Default subprocess timeout (30 seconds).
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard upper bound for a single local VCS command timeout (5 minutes, `CS-37`).
pub const MAX_COMMAND_TIMEOUT: Duration = Duration::from_secs(300);

/// Default maximum bytes captured per stream (`stdout` / `stderr`, `CS-37`).
pub const DEFAULT_MAX_CAPTURE_BYTES: usize = 2 * 1024 * 1024;

/// Hard maximum bytes captured per stream (`CS-37`).
pub const HARD_MAX_CAPTURE_BYTES: usize = 8 * 1024 * 1024;

/// Dangerous ambient environment variables guaranteed never to be inherited by VCS subprocesses.
///
/// [`TokioCommandRunner`] clears the entire ambient environment via
/// [`oms_confinement::spawn_clean_env`] and passes only an explicit non-secret allowlist.
pub const STRIPPED_AMBIENT_ENV_VARS: &[&str] = &[
    "GIT_DIR",
    "GIT_COMMON_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_LITERAL_PATHSPECS",
    "GIT_GLOB_PATHSPECS",
    "GIT_NOGLOB_PATHSPECS",
    "GIT_ICASE_PATHSPECS",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_SSH_COMMAND",
    "GIT_SSH",
    "GIT_EXEC_PATH",
    "GIT_EXTERNAL_DIFF",
    "GIT_TEMPLATE_DIR",
    "GIT_PAGER",
    "LC_ALL",
];

/// Non-interactive, no-network environment defaults applied to every VCS subprocess.
pub const NON_INTERACTIVE_ENV_VARS: &[(&str, &str)] = &[
    ("LC_MESSAGES", "C"),
    ("GIT_OPTIONAL_LOCKS", "0"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_ASKPASS", "true"),
    ("GIT_EDITOR", "true"),
    ("GIT_NO_LAZY_FETCH", "1"),
    ("GIT_ALLOW_PROTOCOL", "none"),
    ("SSH_ASKPASS", "false"),
    ("NO_COLOR", "1"),
];

/// Safe non-secret host environment variables forwarded for temp/user directory discovery.
///
/// Git for Windows looks for the global config in `HOMEDRIVE` + `HOMEPATH` before `USERPROFILE`.
const SAFE_PASSTHROUGH_ENV_VARS: &[&str] = &[
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "XDG_CONFIG_HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
];

/// Concrete invocation specification passed to a [`CommandRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    /// Executable name (`"git"` or `"jj"`).
    pub program: String,
    /// Ordered CLI arguments (never shell-interpolated).
    pub args: Vec<String>,
    /// Confined working directory for the subprocess.
    pub cwd: PathBuf,
    /// Optional bytes written to `stdin` before closing it.
    pub stdin: Option<Vec<u8>>,
    /// Extra environment pairs applied after ambient stripping (e.g. `GIT_INDEX_FILE`, `GIT_AUTHOR_*`).
    pub extra_env: Vec<(String, String)>,
    /// Per-command execution deadline.
    pub timeout: Duration,
    /// Maximum bytes retained per output stream (`stdout` / `stderr`).
    pub max_capture_bytes: usize,
}

impl CommandSpec {
    /// Construct a new [`CommandSpec`] with safe defaults.
    pub fn new(program: impl Into<String>, cwd: PathBuf, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            args,
            cwd,
            stdin: None,
            extra_env: Vec::new(),
            timeout: DEFAULT_COMMAND_TIMEOUT,
            max_capture_bytes: DEFAULT_MAX_CAPTURE_BYTES,
        }
    }

    /// Attach raw stdin payload bytes.
    pub fn with_stdin(mut self, stdin: Vec<u8>) -> Self {
        self.stdin = Some(stdin);
        self
    }

    /// Append an explicit subprocess environment override.
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_env.push((key.into(), value.into()));
        self
    }

    /// Override the command timeout, clamped to [`MAX_COMMAND_TIMEOUT`].
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.min(MAX_COMMAND_TIMEOUT);
        self
    }

    /// Override the per-stream byte cap, clamped to [`HARD_MAX_CAPTURE_BYTES`].
    pub fn with_max_capture_bytes(mut self, max_bytes: usize) -> Self {
        self.max_capture_bytes = max_bytes.min(HARD_MAX_CAPTURE_BYTES);
        self
    }
}

/// Captured subprocess output with explicit truncation flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// Exit status code (`-1` when killed by signal).
    pub exit_code: i32,
    /// UTF-8 decoded `stdout`.
    pub stdout: String,
    /// UTF-8 decoded `stderr`.
    pub stderr: String,
    /// `true` when `stdout` exceeded `max_capture_bytes`.
    pub stdout_truncated: bool,
    /// `true` when `stderr` exceeded `max_capture_bytes`.
    pub stderr_truncated: bool,
}

impl CommandOutput {
    /// Convert a non-zero exit code into a scrubbed [`GitToolError::CommandFailed`].
    pub fn into_checked(self, program: &str) -> Result<Self, GitToolError> {
        if self.exit_code == 0 {
            return Ok(self);
        }
        Err(GitToolError::command_failed(
            program,
            self.exit_code,
            &self.stdout,
            &self.stderr,
        ))
    }
}

/// Captured subprocess output preserving raw `stdout` bytes alongside truncation flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawCommandOutput {
    /// Exit status code (`-1` when killed by signal).
    pub exit_code: i32,
    /// Exact raw `stdout` bytes (not lossily decoded).
    pub stdout: Vec<u8>,
    /// UTF-8 decoded `stderr`.
    pub stderr: String,
    /// `true` when `stdout` exceeded `max_capture_bytes`.
    pub stdout_truncated: bool,
    /// `true` when `stderr` exceeded `max_capture_bytes`.
    pub stderr_truncated: bool,
}

/// Async abstraction for spawning VCS commands, allowing deterministic offline mocking in tests.
#[async_trait]
pub trait CommandRunner: Send + Sync + std::fmt::Debug {
    /// Execute `spec` with cooperative cancellation, returning UTF-8 decoded output.
    async fn run(
        &self,
        spec: CommandSpec,
        cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError>;

    /// Execute `spec` with cooperative cancellation, preserving raw `stdout` bytes without
    /// lossy UTF-8 replacement so callers reading baseline file blobs can fail closed on binary
    /// or non-UTF-8 content.
    async fn run_raw(
        &self,
        spec: CommandSpec,
        cancel: CancelSignal,
    ) -> Result<RawCommandOutput, GitToolError> {
        let output = self.run(spec, cancel).await?;
        Ok(RawCommandOutput {
            exit_code: output.exit_code,
            stdout: output.stdout.into_bytes(),
            stderr: output.stderr,
            stdout_truncated: output.stdout_truncated,
            stderr_truncated: output.stderr_truncated,
        })
    }
}

/// Production [`CommandRunner`] backed by [`oms_confinement::spawn_clean_env`] and
/// [`oms_confinement::ProcessTree`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioCommandRunner;

#[async_trait]
impl CommandRunner for TokioCommandRunner {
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
        mut cancel: CancelSignal,
    ) -> Result<RawCommandOutput, GitToolError> {
        if cancel.is_cancelled() {
            return Err(GitToolError::Cancelled);
        }
        let max_bytes = spec.max_capture_bytes.min(HARD_MAX_CAPTURE_BYTES);
        let timeout = spec.timeout.min(MAX_COMMAND_TIMEOUT);

        let (program_path, search_path) = resolve_clean_program(&spec.program, &spec.cwd);
        let env_pairs = build_clean_env(&search_path, &spec.extra_env);
        let stdio = if spec.stdin.is_some() {
            StdioConfig::Piped
        } else {
            StdioConfig::NullStdinPipedOutputs
        };

        let mut tree = spawn_clean_env(
            &program_path,
            &spec.args,
            Some(&spec.cwd),
            &env_pairs,
            stdio,
        )
        .map_err(|error| GitToolError::io("spawning VCS subprocess", &error))?;

        let stdin_task = spec.stdin.and_then(|payload| {
            tree.take_stdin().map(|mut stdin_pipe| {
                // Spawn stdin feeding so a child that emits large stdout before reading stdin
                // cannot deadlock against bounded OS pipe buffers.
                tokio::spawn(async move {
                    let _write_res = stdin_pipe.write_all(&payload).await;
                    let _shutdown_res = stdin_pipe.shutdown().await;
                })
            })
        });

        let stdout_pipe = tree
            .take_stdout()
            .ok_or_else(|| GitToolError::io("capturing stdout", &"stdout pipe missing"))?;
        let stderr_pipe = tree
            .take_stderr()
            .ok_or_else(|| GitToolError::io("capturing stderr", &"stderr pipe missing"))?;

        let mut stdout_task = tokio::spawn(drain_bounded(stdout_pipe, max_bytes));
        let mut stderr_task = tokio::spawn(drain_bounded(stderr_pipe, max_bytes));

        let wait_result = tokio::select! {
            timed = tokio::time::timeout(timeout, tree.wait()) => {
                match timed {
                    Ok(status_res) => status_res.map_err(|error| GitToolError::io("waiting for VCS subprocess", &error))?,
                    Err(_elapsed) => {
                        let _kill_res = tree.kill().await;
                        if let Some(handle) = stdin_task {
                            handle.abort();
                        }
                        stdout_task.abort();
                        stderr_task.abort();
                        let timeout_ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
                        return Err(GitToolError::CommandTimedOut {
                            program: spec.program,
                            timeout_ms,
                        });
                    }
                }
            }
            () = cancel.cancelled() => {
                let _kill_res = tree.kill().await;
                if let Some(handle) = stdin_task {
                    handle.abort();
                }
                stdout_task.abort();
                stderr_task.abort();
                return Err(GitToolError::Cancelled);
            }
        };

        if let Some(handle) = stdin_task {
            handle.abort();
        }

        let drain_grace = Duration::from_secs(2);
        let (stdout_bytes, stdout_truncated) =
            match tokio::time::timeout(drain_grace, &mut stdout_task).await {
                Ok(Ok(Ok(captured))) => captured,
                Ok(Ok(Err(error))) => return Err(GitToolError::io("reading stdout", &error)),
                Ok(Err(join_err)) => {
                    return Err(GitToolError::io("joining stdout task", &join_err));
                }
                Err(_elapsed) => {
                    stdout_task.abort();
                    (Vec::new(), true)
                }
            };
        let (stderr_bytes, stderr_truncated) =
            match tokio::time::timeout(drain_grace, &mut stderr_task).await {
                Ok(Ok(Ok(captured))) => captured,
                Ok(Ok(Err(error))) => return Err(GitToolError::io("reading stderr", &error)),
                Ok(Err(join_err)) => {
                    return Err(GitToolError::io("joining stderr task", &join_err));
                }
                Err(_elapsed) => {
                    stderr_task.abort();
                    (Vec::new(), true)
                }
            };

        Ok(RawCommandOutput {
            exit_code: wait_result.code().unwrap_or(-1),
            stdout: stdout_bytes,
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            stdout_truncated,
            stderr_truncated,
        })
    }
}

/// Resolve a safe `PATH` excluding relative directories and the untrusted `cwd`, and resolve
/// bare executable names (`"git"`, `"jj"`) against that safe `PATH`.
fn resolve_clean_program(program: &str, excluded_cwd: &Path) -> (PathBuf, String) {
    let canonical_excluded = std::fs::canonicalize(excluded_cwd).ok();
    let is_outside_cwd = |candidate: &Path| {
        let Some(ref excluded) = canonical_excluded else {
            return !candidate.starts_with(excluded_cwd);
        };
        std::fs::canonicalize(candidate).map_or_else(
            |_| !candidate.starts_with(excluded_cwd),
            |real| !real.starts_with(excluded),
        )
    };

    let host_path = env::var_os("PATH").unwrap_or_else(|| OsString::from(default_search_path()));
    let safe_folders: Vec<PathBuf> = env::split_paths(&host_path)
        .filter(|folder| folder.is_absolute() && is_outside_cwd(folder))
        .collect();

    let search_path = env::join_paths(&safe_folders)
        .ok()
        .and_then(|joined| joined.into_string().ok())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(default_search_path);

    let program_as_path = Path::new(program);
    if program_as_path.is_absolute() || program.contains('/') || program.contains('\\') {
        return (program_as_path.to_path_buf(), search_path);
    }

    let binary_candidates: Vec<String> =
        if cfg!(windows) && !program.to_ascii_lowercase().ends_with(".exe") {
            vec![format!("{program}.exe"), program.to_owned()]
        } else {
            vec![program.to_owned()]
        };

    for folder in safe_folders
        .iter()
        .cloned()
        .chain(env::split_paths(&default_search_path()))
    {
        for candidate_name in &binary_candidates {
            let candidate = folder.join(candidate_name);
            if candidate.is_file() && is_outside_cwd(&candidate) {
                return (candidate, search_path);
            }
        }
    }

    (program_as_path.to_path_buf(), search_path)
}

/// Build an allowlist-only clean environment for VCS subprocesses (`CS-54`, `R19`).
fn build_clean_env(search_path: &str, extra_env: &[(String, String)]) -> Vec<(String, String)> {
    let mut env_pairs = Vec::with_capacity(
        SAFE_PASSTHROUGH_ENV_VARS
            .len()
            .saturating_add(NON_INTERACTIVE_ENV_VARS.len())
            .saturating_add(extra_env.len())
            .saturating_add(2),
    );
    env_pairs.push(("PATH".to_owned(), search_path.to_owned()));
    env_pairs.push(("LANG".to_owned(), CHILD_LOCALE.to_owned()));

    for var_name in SAFE_PASSTHROUGH_ENV_VARS {
        if let Ok(value) = env::var(var_name) {
            env_pairs.push(((*var_name).to_owned(), value));
        }
    }
    for (env_key, env_value) in NON_INTERACTIVE_ENV_VARS {
        env_pairs.push(((*env_key).to_owned(), (*env_value).to_owned()));
    }
    for (env_key, env_value) in extra_env {
        env_pairs.push((env_key.clone(), env_value.clone()));
    }
    env_pairs
}

/// Drain an async pipe completely while retaining at most `max_bytes` in memory (`CS-37`).
async fn drain_bounded<Reader>(
    mut reader: Reader,
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, bool)>
where
    Reader: AsyncRead + Unpin,
{
    let initial_cap = max_bytes.min(8 * 1024);
    let mut retained = Vec::with_capacity(initial_cap);
    let mut truncated = false;
    let mut chunk = [0u8; 8 * 1024];
    loop {
        let bytes_read = reader.read(&mut chunk).await?;
        if bytes_read == 0 {
            break;
        }
        let Some(slice) = chunk.get(..bytes_read) else {
            break;
        };
        if !truncated {
            let remaining = max_bytes.saturating_sub(retained.len());
            let keep = slice.len().min(remaining);
            if let Some(kept_slice) = slice.get(..keep) {
                retained.extend_from_slice(kept_slice);
            }
            if keep < slice.len() {
                truncated = true;
            }
        }
    }
    Ok((retained, truncated))
}
