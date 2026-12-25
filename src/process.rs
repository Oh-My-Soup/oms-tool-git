//! Hardened, bounded, non-interactive subprocess runner for Git and Jujutsu (`CS-37`, `R13`).
//!
//! - Strips ambient `GIT_DIR`, `GIT_COMMON_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`,
//!   `GIT_OBJECT_DIRECTORY`, `GIT_ALTERNATE_OBJECT_DIRECTORIES`, `GIT_*_PATHSPECS`, and `LC_ALL`.
//! - Pins `LC_MESSAGES=C`, `GIT_TERMINAL_PROMPT=0`, `GIT_ASKPASS=true`, `GIT_EDITOR=true`,
//!   `GIT_OPTIONAL_LOCKS=0`, and `SSH_ASKPASS=false` so subprocesses never block on TTY prompts.
//! - Caps captured stdout/stderr bytes before allocating unbounded buffers (`CS-37`).
//! - Enforces hard timeouts, `kill_on_drop(true)`, and cooperative [`CancelSignal`] cancellation.

use std::{path::PathBuf, process::Stdio, time::Duration};

use async_trait::async_trait;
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

/// Ambient environment variables stripped from every VCS subprocess so caller environment
/// cannot redirect repository resolution, pathspec matching, or localized messages.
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
    "LC_ALL",
];

/// Non-interactive environment defaults applied to every VCS subprocess.
pub const NON_INTERACTIVE_ENV_VARS: &[(&str, &str)] = &[
    ("LC_MESSAGES", "C"),
    ("GIT_OPTIONAL_LOCKS", "0"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_ASKPASS", "true"),
    ("GIT_EDITOR", "true"),
    ("SSH_ASKPASS", "false"),
    ("NO_COLOR", "1"),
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

/// Async abstraction for spawning VCS commands, allowing deterministic offline mocking in tests.
#[async_trait]
pub trait CommandRunner: Send + Sync + std::fmt::Debug {
    /// Execute `spec` with cooperative cancellation.
    async fn run(
        &self,
        spec: CommandSpec,
        cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError>;
}

/// Production [`CommandRunner`] backed by [`tokio::process::Command`].
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioCommandRunner;

#[async_trait]
impl CommandRunner for TokioCommandRunner {
    async fn run(
        &self,
        spec: CommandSpec,
        mut cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError> {
        if cancel.is_cancelled() {
            return Err(GitToolError::Cancelled);
        }
        let max_bytes = spec.max_capture_bytes.min(HARD_MAX_CAPTURE_BYTES);
        let timeout = spec.timeout.min(MAX_COMMAND_TIMEOUT);

        let mut command = tokio::process::Command::new(&spec.program);
        command
            .args(&spec.args)
            .current_dir(&spec.cwd)
            .stdin(if spec.stdin.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        for env_name in STRIPPED_AMBIENT_ENV_VARS {
            command.env_remove(env_name);
        }
        for (env_key, env_value) in NON_INTERACTIVE_ENV_VARS {
            command.env(env_key, env_value);
        }
        for (env_key, env_value) in &spec.extra_env {
            command.env(env_key, env_value);
        }

        let mut child = command
            .spawn()
            .map_err(|error| GitToolError::io("spawning VCS subprocess", &error))?;

        if let Some(payload) = spec.stdin {
            if let Some(mut stdin_pipe) = child.stdin.take() {
                // Spawn stdin feeding so a child that emits large stdout before reading stdin
                // cannot deadlock against bounded OS pipe buffers.
                tokio::spawn(async move {
                    let _write_res = stdin_pipe.write_all(&payload).await;
                    let _shutdown_res = stdin_pipe.shutdown().await;
                });
            }
        }

        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| GitToolError::io("capturing stdout", &"stdout pipe missing"))?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| GitToolError::io("capturing stderr", &"stderr pipe missing"))?;

        let mut stdout_task = tokio::spawn(drain_bounded(stdout_pipe, max_bytes));
        let mut stderr_task = tokio::spawn(drain_bounded(stderr_pipe, max_bytes));

        let wait_result = tokio::select! {
            timed = tokio::time::timeout(timeout, child.wait()) => {
                match timed {
                    Ok(status_res) => status_res.map_err(|error| GitToolError::io("waiting for VCS subprocess", &error))?,
                    Err(_elapsed) => {
                        let _kill_res = child.kill().await;
                        let _reap_res = child.wait().await;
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
                let _kill_res = child.kill().await;
                let _reap_res = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                return Err(GitToolError::Cancelled);
            }
        };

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

        Ok(CommandOutput {
            exit_code: wait_result.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
            stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
            stdout_truncated,
            stderr_truncated,
        })
    }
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
