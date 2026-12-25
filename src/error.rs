//! Unified error types and fail-closed secret redaction (`CS-54`, `CS-56`, `R19`).

use std::fmt;

use oms_contracts::ContractError;
use oms_platform_fs_safe::{FsSafeError, WorkspacePathError};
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

impl From<FsSafeError> for GitToolError {
    fn from(error: FsSafeError) -> Self {
        match error {
            FsSafeError::SymlinkBlocked { .. }
            | FsSafeError::PathEscape { .. }
            | FsSafeError::PathTraversal { .. }
            | FsSafeError::AbsolutePathNotAllowed { .. }
            | FsSafeError::ReservedMetadataPath { .. } => Self::WorkspaceEscape {
                reason: scrub_secrets(&error.to_string()),
            },
            FsSafeError::InvalidPath { .. } => Self::UnsafeInput {
                field: "path",
                reason: scrub_secrets(&error.to_string()),
            },
            other => Self::Io {
                context: "confined filesystem access",
                message: scrub_secrets(&other.to_string()),
            },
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
        let has_valid_scheme = cursor
            .get(..scheme_pos)
            .and_then(|before| {
                before
                    .rsplit(|character: char| {
                        !(character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.'))
                    })
                    .next()
            })
            .is_some_and(|scheme| {
                !scheme.is_empty()
                    && scheme
                        .chars()
                        .next()
                        .is_some_and(|first| first.is_ascii_alphabetic())
            });
        output.push_str(prefix);
        let Some(rest) = cursor.get(after_scheme_idx..) else {
            cursor = "";
            break;
        };
        if !has_valid_scheme {
            cursor = rest;
            continue;
        }
        let authority_end = rest
            .find(|character: char| {
                character.is_whitespace()
                    || matches!(
                        character,
                        '/' | '?' | '#' | '\'' | '"' | '>' | ')' | ']' | '}'
                    )
            })
            .unwrap_or(rest.len());
        let authority = rest.get(..authority_end).unwrap_or_default();
        if let Some(at_pos) = authority.rfind('@') {
            if at_pos > 0 {
                output.push_str(REDACTED_SECRET_MARKER);
                output.push_str(authority.get(at_pos..).unwrap_or_default());
            } else {
                output.push_str(authority);
            }
        } else {
            output.push_str(authority);
        }
        cursor = rest.get(authority_end..).unwrap_or_default();
    }
    output.push_str(cursor);
    output
}

/// Returns `true` when `preceding` (the byte immediately before a candidate match, if any)
/// forms a clean token boundary rather than the middle of an identifier or hyphenated word.
fn is_preceding_boundary(preceding: Option<char>) -> bool {
    match preceding {
        None => true,
        Some(character) => !(character.is_ascii_alphanumeric() || matches!(character, '_' | '-')),
    }
}

/// Returns `true` when `following` (the char immediately after a candidate match, if any)
/// ends the token rather than continuing an identifier.
fn is_following_boundary(following: Option<char>) -> bool {
    match following {
        None => true,
        Some(character) => !(character.is_ascii_alphanumeric() || character == '_'),
    }
}

fn token_end_index(text: &str) -> usize {
    text.find(|character: char| {
        character.is_whitespace()
            || matches!(
                character,
                '\'' | '"' | ',' | ';' | ')' | ']' | '}' | '>' | '@'
            )
    })
    .unwrap_or(text.len())
}

fn looks_like_bearer_secret(token: &str) -> bool {
    if token.len() < 8 {
        return false;
    }
    if !token.bytes().all(|byte| {
        byte.is_ascii_alphanumeric()
            || matches!(byte, b'.' | b'_' | b'-' | b'~' | b'+' | b'/' | b'=')
    }) {
        return false;
    }
    let has_digit = token.bytes().any(|byte| byte.is_ascii_digit());
    let has_strong_punct = token
        .bytes()
        .any(|byte| matches!(byte, b'.' | b'_' | b'+' | b'/' | b'='));
    let has_non_initial_upper = token.bytes().skip(1).any(|byte| byte.is_ascii_uppercase());
    has_digit || has_strong_punct || has_non_initial_upper || token.len() >= 20
}

fn looks_like_basic_base64_secret(token: &str) -> bool {
    if token.len() < 8 {
        return false;
    }
    if !token.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=' | b'-' | b'_')
    }) {
        return false;
    }
    let has_digit = token.bytes().any(|byte| byte.is_ascii_digit());
    let has_b64_punct = token.bytes().any(|byte| matches!(byte, b'+' | b'/' | b'='));
    let has_non_initial_upper = token.bytes().skip(1).any(|byte| byte.is_ascii_uppercase());
    has_digit || has_b64_punct || has_non_initial_upper
}

/// Replace `Authorization:` / `Proxy-Authorization:` header credentials and standalone
/// `Bearer`/`Basic` secret tokens at strict word boundaries (`CS-55`).
fn scrub_auth_headers(input: &str) -> String {
    let after_header_lines = scrub_authorization_header_values(input);
    let after_bearer =
        scrub_standalone_scheme(&after_header_lines, "bearer", looks_like_bearer_secret);
    scrub_standalone_scheme(&after_bearer, "basic", looks_like_basic_base64_secret)
}

fn scrub_authorization_header_values(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let lower = input.to_ascii_lowercase();
    let mut byte_pos = 0usize;

    while byte_pos < input.len() {
        let Some(lower_rest) = lower.get(byte_pos..) else {
            break;
        };
        let next_proxy = lower_rest.find("proxy-authorization:");
        let next_auth = lower_rest.find("authorization:");
        let chosen = match (next_proxy, next_auth) {
            (Some(proxy_off), Some(auth_off)) if proxy_off <= auth_off => {
                Some((proxy_off, "proxy-authorization:".len()))
            }
            (Some(proxy_off), None) => Some((proxy_off, "proxy-authorization:".len())),
            (_, Some(auth_off)) => Some((auth_off, "authorization:".len())),
            (None, None) => None,
        };
        let Some((rel_offset, header_len)) = chosen else {
            output.push_str(input.get(byte_pos..).unwrap_or_default());
            break;
        };

        let abs_start = byte_pos.saturating_add(rel_offset);
        let preceding = input
            .get(..abs_start)
            .and_then(|before| before.chars().next_back());
        let after_colon = abs_start.saturating_add(header_len);

        if !is_preceding_boundary(preceding) {
            output.push_str(input.get(byte_pos..after_colon).unwrap_or_default());
            byte_pos = after_colon;
            continue;
        }

        let after_colon_slice = input.get(after_colon..).unwrap_or_default();
        let ws_len = after_colon_slice
            .bytes()
            .take_while(|byte| matches!(byte, b' ' | b'\t'))
            .count();
        let scheme_start = after_colon.saturating_add(ws_len);
        let lower_after_ws = lower.get(scheme_start..).unwrap_or_default();

        let matched_scheme_len = ["bearer", "basic", "token"].iter().find_map(|scheme| {
            lower_after_ws
                .strip_prefix(scheme)
                .filter(|tail| tail.starts_with(' ') || tail.starts_with('\t'))
                .map(|_| scheme.len())
        });

        if let Some(scheme_len) = matched_scheme_len {
            let after_scheme = scheme_start.saturating_add(scheme_len);
            let after_scheme_slice = input.get(after_scheme..).unwrap_or_default();
            let gap_len = after_scheme_slice
                .bytes()
                .take_while(|byte| matches!(byte, b' ' | b'\t'))
                .count();
            let token_start = after_scheme.saturating_add(gap_len);
            let token_slice = input.get(token_start..).unwrap_or_default();
            let tok_len = token_end_index(token_slice);
            if tok_len >= 4 {
                output.push_str(input.get(byte_pos..token_start).unwrap_or_default());
                output.push_str(REDACTED_SECRET_MARKER);
                byte_pos = token_start.saturating_add(tok_len);
                continue;
            }
        }

        output.push_str(input.get(byte_pos..after_colon).unwrap_or_default());
        byte_pos = after_colon;
    }

    output
}

fn scrub_standalone_scheme(input: &str, scheme_lower: &str, predicate: fn(&str) -> bool) -> String {
    let mut output = String::with_capacity(input.len());
    let lower = input.to_ascii_lowercase();
    let mut byte_pos = 0usize;

    while byte_pos < input.len() {
        let Some(lower_rest) = lower.get(byte_pos..) else {
            break;
        };
        let Some(rel_idx) = lower_rest.find(scheme_lower) else {
            output.push_str(input.get(byte_pos..).unwrap_or_default());
            break;
        };
        let abs_start = byte_pos.saturating_add(rel_idx);
        let after_scheme = abs_start.saturating_add(scheme_lower.len());
        let preceding = input
            .get(..abs_start)
            .and_then(|before| before.chars().next_back());
        let after_slice = input.get(after_scheme..).unwrap_or_default();

        if is_preceding_boundary(preceding) && after_slice.starts_with(' ') {
            let token_start = after_scheme.saturating_add(1);
            let token_slice = input.get(token_start..).unwrap_or_default();
            let tok_len = token_end_index(token_slice);
            let candidate = token_slice.get(..tok_len).unwrap_or_default();
            if candidate != REDACTED_SECRET_MARKER && predicate(candidate) {
                output.push_str(input.get(byte_pos..token_start).unwrap_or_default());
                output.push_str(REDACTED_SECRET_MARKER);
                byte_pos = token_start.saturating_add(tok_len);
                continue;
            }
        }

        output.push_str(input.get(byte_pos..after_scheme).unwrap_or_default());
        byte_pos = after_scheme;
    }

    output
}

/// Replace well-known personal access token / API secret prefixes with `[REDACTED]`
/// only when anchored at a token boundary and matching realistic secret syntax (`CS-55`).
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
        "xoxb-",
        "xoxp-",
        "x-access-token:",
    ] {
        current = replace_bounded_prefixed_token(&current, prefix, is_standard_pat_payload);
    }
    current = replace_bounded_prefixed_token(&current, "sk-", is_sk_secret_payload);
    for aws_prefix in ["AKIA", "ASIA"] {
        current = replace_bounded_aws_key(&current, aws_prefix);
    }
    current
}

fn is_standard_pat_payload(payload: &str) -> bool {
    payload.len() >= 8
        && payload
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

fn is_sk_secret_payload(payload: &str) -> bool {
    if payload.len() < 12 {
        return false;
    }
    if !payload
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return false;
    }
    let has_digit = payload.bytes().any(|byte| byte.is_ascii_digit());
    has_digit || payload.len() >= 20
}

fn replace_bounded_prefixed_token(
    input: &str,
    prefix: &str,
    payload_matches: fn(&str) -> bool,
) -> String {
    let mut output = String::with_capacity(input.len());
    let mut byte_pos = 0usize;

    while byte_pos < input.len() {
        let Some(rest) = input.get(byte_pos..) else {
            break;
        };
        let Some(rel_idx) = rest.find(prefix) else {
            output.push_str(rest);
            break;
        };
        let abs_start = byte_pos.saturating_add(rel_idx);
        let after_prefix = abs_start.saturating_add(prefix.len());
        let preceding = input
            .get(..abs_start)
            .and_then(|before| before.chars().next_back());

        if is_preceding_boundary(preceding) {
            let payload_slice = input.get(after_prefix..).unwrap_or_default();
            let payload_len = token_end_index(payload_slice);
            let payload = payload_slice.get(..payload_len).unwrap_or_default();
            if payload_matches(payload) {
                output.push_str(input.get(byte_pos..abs_start).unwrap_or_default());
                output.push_str(REDACTED_SECRET_MARKER);
                byte_pos = after_prefix.saturating_add(payload_len);
                continue;
            }
        }

        output.push_str(input.get(byte_pos..after_prefix).unwrap_or_default());
        byte_pos = after_prefix;
    }

    output
}

fn replace_bounded_aws_key(input: &str, prefix: &str) -> String {
    const AWS_KEY_SUFFIX_LEN: usize = 16;

    let mut output = String::with_capacity(input.len());
    let mut byte_pos = 0usize;

    while byte_pos < input.len() {
        let Some(rest) = input.get(byte_pos..) else {
            break;
        };
        let Some(rel_idx) = rest.find(prefix) else {
            output.push_str(rest);
            break;
        };
        let abs_start = byte_pos.saturating_add(rel_idx);
        let after_prefix = abs_start.saturating_add(prefix.len());
        let preceding = input
            .get(..abs_start)
            .and_then(|before| before.chars().next_back());

        if is_preceding_boundary(preceding) {
            let suffix_end = after_prefix.saturating_add(AWS_KEY_SUFFIX_LEN);
            if let Some(suffix) = input.get(after_prefix..suffix_end) {
                let following = input.get(suffix_end..).and_then(|tail| tail.chars().next());
                if suffix.len() == AWS_KEY_SUFFIX_LEN
                    && suffix
                        .bytes()
                        .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit())
                    && is_following_boundary(following)
                {
                    output.push_str(input.get(byte_pos..abs_start).unwrap_or_default());
                    output.push_str(REDACTED_SECRET_MARKER);
                    byte_pos = suffix_end;
                    continue;
                }
            }
        }

        output.push_str(input.get(byte_pos..after_prefix).unwrap_or_default());
        byte_pos = after_prefix;
    }

    output
}
