//! Unified error types and fail-closed secret redaction (`CS-54`, `CS-56`, `R19`).

use std::fmt;

use oms_contracts::ContractError;
use oms_platform_fs_safe::WorkspacePathError;
use oms_sdk::SdkError;
use thiserror::Error;

/// Redaction placeholder substituted whenever secret-like material is scrubbed.
pub const REDACTED_SECRET_MARKER: &str = "[REDACTED]";

/// Maximum byte length of a captured subprocess diagnostic snippet embedded in an error.
pub const MAX_ERROR_DIAGNOSTIC_BYTES: usize = 4_096;

/// Unified error type returned by `oms-tool-git` operations.
#[derive(Debug, Error)]
pub enum GitToolError {
    /// Input failed `R13` flag-injection, control-character, or identifier validation.
    #[error("rejected unsafe VCS input ({field}): {reason}")]
    UnsafeInput {
        /// Logical field or argument name.
        field: &'static str,
        /// Redacted human-readable reason.
        reason: String,
    },

    /// Path attempted to escape the configured workspace boundary (`R13`).
    #[error("path escapes workspace boundary: {reason}")]
    WorkspaceEscape {
        /// Redacted containment failure reason.
        reason: String,
    },

    /// No `.git` or `.jj` repository was found inside the workspace.
    #[error("no Git or Jujutsu repository found in workspace")]
    NotARepository,

    /// Operation is unsupported on the detected VCS backend.
    #[error("operation `{operation}` is not supported on {backend} repositories")]
    UnsupportedOperation {
        /// Operation name.
        operation: &'static str,
        /// Backend name (`"git"` or `"jj"`).
        backend: &'static str,
    },

    /// Unified diff or patch could not be parsed or applied cleanly.
    #[error("patch error: {message}")]
    PatchError {
        /// Redacted failure description.
        message: String,
    },

    /// Selected hunks or agent edits are entangled with unrelated changes (`CS-34`).
    #[error("selective staging conflict: {message}")]
    StagingConflict {
        /// Redacted conflict summary.
        message: String,
    },

    /// Commit message or multi-commit split plan failed `CS-60` or DAG validation.
    #[error("commit plan validation failed: {message}")]
    InvalidCommitPlan {
        /// Detailed lint or DAG error.
        message: String,
    },

    /// `CHANGELOG.md` failed Keep-a-Changelog parsing or update validation.
    #[error("changelog error: {message}")]
    ChangelogError {
        /// Redacted failure reason.
        message: String,
    },

    /// Change journal read, write, or replay failed.
    #[error("change journal error: {message}")]
    JournalError {
        /// Redacted failure reason.
        message: String,
    },

    /// Explicit resource limit was exceeded (`CS-37`).
    #[error("limit exceeded for {resource}: {actual} exceeds max {limit}")]
    LimitExceeded {
        /// Bounded resource label.
        resource: &'static str,
        /// Observed size or count.
        actual: usize,
        /// Enforced maximum.
        limit: usize,
    },

    /// Checked arithmetic overflowed (`CS-36`).
    #[error("arithmetic overflow while computing {context}")]
    ArithmeticOverflow {
        /// Operation label.
        context: &'static str,
    },

    /// VCS subprocess returned a non-zero exit status.
    #[error("VCS command `{program}` failed (exit {exit_code}): {diagnostic}")]
    CommandFailed {
        /// Program name (`"git"` or `"jj"`).
        program: String,
        /// Process exit code (`-1` when terminated by signal).
        exit_code: i32,
        /// Secret-scrubbed stderr/stdout summary.
        diagnostic: String,
    },

    /// VCS subprocess exceeded its configured deadline (`CS-37`).
    #[error("VCS command `{program}` timed out after {timeout_ms}ms")]
    CommandTimedOut {
        /// Program name.
        program: String,
        /// Configured deadline in milliseconds.
        timeout_ms: u64,
    },

    /// Operation was cooperatively cancelled.
    #[error("VCS operation cancelled")]
    Cancelled,

    /// Subprocess could not be spawned or local filesystem I/O failed.
    #[error("I/O error during {context}: {message}")]
    Io {
        /// Operation label.
        context: &'static str,
        /// Scrubbed error message.
        message: String,
    },
}

impl GitToolError {
    /// Construct an [`Self::UnsafeInput`] error with a secret-scrubbed reason.
    pub fn unsafe_input(field: &'static str, reason: impl Into<String>) -> Self {
        Self::UnsafeInput {
            field,
            reason: scrub_secrets(&reason.into()),
        }
    }

    /// Construct a [`Self::WorkspaceEscape`] error with a secret-scrubbed reason.
    pub fn workspace_escape(reason: impl Into<String>) -> Self {
        Self::WorkspaceEscape {
            reason: scrub_secrets(&reason.into()),
        }
    }

    /// Construct a [`Self::CommandFailed`] error with bounded, secret-scrubbed diagnostics.
    pub fn command_failed(
        program: impl Into<String>,
        exit_code: i32,
        stdout: &str,
        stderr: &str,
    ) -> Self {
        let raw = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        let scrubbed = scrub_secrets(raw);
        let diagnostic = truncate_utf8_bytes(&scrubbed, MAX_ERROR_DIAGNOSTIC_BYTES);
        Self::CommandFailed {
            program: program.into(),
            exit_code,
            diagnostic: if diagnostic.is_empty() {
                format!("exited with status {exit_code}")
            } else {
                diagnostic
            },
        }
    }

    /// Construct an [`Self::Io`] error with a scrubbed message.
    pub fn io(context: &'static str, error: &impl fmt::Display) -> Self {
        Self::Io {
            context,
            message: scrub_secrets(&error.to_string()),
        }
    }

    /// Map this error into [`SdkError`] for [`oms_sdk::Tool::execute`] boundaries.
    pub fn into_sdk_error(self) -> SdkError {
        match self {
            Self::UnsafeInput { .. }
            | Self::InvalidCommitPlan { .. }
            | Self::PatchError { .. }
            | Self::ChangelogError { .. }
            | Self::LimitExceeded { .. }
            | Self::ArithmeticOverflow { .. } => SdkError::InvalidArgument(self.to_string()),
            Self::WorkspaceEscape { .. } => SdkError::CapabilityDenied(self.to_string()),
            Self::NotARepository => SdkError::NotFound(self.to_string()),
            Self::Cancelled => SdkError::Cancelled(self.to_string()),
            Self::CommandTimedOut { .. } => SdkError::TimedOut(self.to_string()),
            Self::UnsupportedOperation { .. }
            | Self::StagingConflict { .. }
            | Self::JournalError { .. }
            | Self::CommandFailed { .. }
            | Self::Io { .. } => SdkError::Internal(self.to_string()),
        }
    }
}

impl From<ContractError> for GitToolError {
    fn from(error: ContractError) -> Self {
        Self::UnsafeInput {
            field: "contract",
            reason: scrub_secrets(&error.to_string()),
        }
    }
}

impl From<WorkspacePathError> for GitToolError {
    fn from(error: WorkspacePathError) -> Self {
        Self::WorkspaceEscape {
            reason: scrub_secrets(&error.to_string()),
        }
    }
}

/// Scrub URL userinfo credentials, authorization headers, and common VCS tokens from `input`.
///
/// Guarantees that sensitive tokens echoed in subprocess stderr, git remote URLs, or error
/// payloads never leak into `Display`, `Debug`, or tool responses (`CS-54`, `CS-56`, `R19`).
pub fn scrub_secrets(input: &str) -> String {
    let without_urls = scrub_url_userinfo(input);
    let without_headers = scrub_auth_headers(&without_urls);
    scrub_known_token_prefixes(&without_headers)
}

/// Truncate a UTF-8 string cleanly at a char boundary not exceeding `max_bytes`.
pub(crate) fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = 0usize;
    for (byte_idx, character) in text.char_indices() {
        let next_end = byte_idx.saturating_add(character.len_utf8());
        if next_end > max_bytes {
            break;
        }
        end = next_end;
    }
    text.get(..end).unwrap_or_default().to_owned()
}

/// Replace `scheme://user:secret@host` credentials with `scheme://[REDACTED]@host`.
fn scrub_url_userinfo(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut cursor = input;
    while let Some(scheme_pos) = cursor.find("://") {
        let after_scheme_idx = scheme_pos.saturating_add(3);
        let Some(prefix) = cursor.get(..after_scheme_idx) else {
            break;
        };
        output.push_str(prefix);
        let Some(rest) = cursor.get(after_scheme_idx..) else {
            cursor = "";
            break;
        };
        let authority_end = rest
            .find(|character: char| {
                character.is_whitespace() || matches!(character, '/' | '?' | '#' | '\'' | '"' | '>')
            })
            .unwrap_or(rest.len());
        let authority = rest.get(..authority_end).unwrap_or_default();
        if let Some(at_pos) = authority.rfind('@') {
            output.push_str(REDACTED_SECRET_MARKER);
            let host_start = at_pos;
            output.push_str(authority.get(host_start..).unwrap_or_default());
        } else {
            output.push_str(authority);
        }
        cursor = rest.get(authority_end..).unwrap_or_default();
    }
    output.push_str(cursor);
    output
}

/// Replace `Bearer <token>` and `Basic <token>` header values with `[REDACTED]`.
fn scrub_auth_headers(input: &str) -> String {
    let mut current = input.to_owned();
    for scheme in ["Bearer ", "bearer ", "Basic ", "basic ", "token ", "Token "] {
        current = replace_prefixed_token(&current, scheme, true);
    }
    current
}

/// Replace well-known personal access token / API secret prefixes with `[REDACTED]`.
fn scrub_known_token_prefixes(input: &str) -> String {
    let mut current = input.to_owned();
    for prefix in [
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "glpat-",
        "sk-",
        "AKIA",
        "x-access-token:",
    ] {
        current = replace_prefixed_token(&current, prefix, false);
    }
    current
}

fn replace_prefixed_token(input: &str, prefix: &str, keep_prefix: bool) -> String {
    let mut output = String::with_capacity(input.len());
    let mut cursor = input;
    while let Some(found_idx) = cursor.find(prefix) {
        output.push_str(cursor.get(..found_idx).unwrap_or_default());
        let after_prefix_idx = found_idx.saturating_add(prefix.len());
        let rest = cursor.get(after_prefix_idx..).unwrap_or_default();
        let token_len = rest
            .find(|character: char| {
                character.is_whitespace()
                    || matches!(
                        character,
                        '\'' | '"' | ',' | ';' | ')' | ']' | '}' | '>' | '@'
                    )
            })
            .unwrap_or(rest.len());
        if token_len >= 4 {
            if keep_prefix {
                output.push_str(prefix);
            }
            output.push_str(REDACTED_SECRET_MARKER);
            cursor = rest.get(token_len..).unwrap_or_default();
        } else {
            output.push_str(prefix);
            cursor = rest;
        }
    }
    output.push_str(cursor);
    output
}
