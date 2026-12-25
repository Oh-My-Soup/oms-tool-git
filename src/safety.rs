//! `R13` strict input validation and typed domain identifiers (`CS-27`, `CS-34`, `CS-37`).
//!
//! Every untrusted path, revision spec, branch name, author identity, agent identifier,
//! and commit OID MUST be validated here before reaching any VCS command builder or
//! filesystem call. Leading `-` arguments (flag injection), workspace escapes, symlink
//! escapes, NUL/control bytes, Unicode bidi overrides, and `.git`/`.jj` internal metadata
//! mutations are rejected fail-closed.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{
    ConfinedRoot, ContainedPath, DirEntryInfo, FsSafeError, WorkspaceBoundary, check_path_text,
    names::{is_git_dir_name, name_key},
    validate_relative_path,
};
use oms_sdk::is_bidi_control;
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::GitToolError;

/// Maximum byte length of a validated revision spec (`CS-37`).
pub const MAX_REVISION_SPEC_LEN: usize = 256;

/// Maximum byte length of a validated branch or bookmark name (`CS-37`).
pub const MAX_BRANCH_NAME_LEN: usize = 255;

/// Maximum byte length of a validated agent identifier (`CS-37`).
pub const MAX_AGENT_ID_LEN: usize = 128;

/// Maximum byte length of an author name or email field (`CS-37`).
pub const MAX_AUTHOR_FIELD_LEN: usize = 256;

/// Maximum byte length of a commit or change identifier (`CS-37`).
pub const MAX_OID_LEN: usize = 64;

/// Maximum byte length of a validated commit message (`CS-37`).
pub const MAX_COMMIT_MESSAGE_BYTES: usize = 64 * 1024;

/// Reject empty text, leading `-` flag injection, control characters, and bidi overrides.
pub fn validate_non_flag_token(
    field: &'static str,
    value: &str,
    max_len: usize,
) -> Result<(), GitToolError> {
    if value.is_empty() {
        return Err(GitToolError::unsafe_input(field, "must not be empty"));
    }
    if value.len() > max_len {
        return Err(GitToolError::LimitExceeded {
            resource: field,
            actual: value.len(),
            limit: max_len,
        });
    }
    if value.starts_with('-') {
        return Err(GitToolError::unsafe_input(
            field,
            "leading `-` is forbidden to prevent CLI flag injection",
        ));
    }
    if contains_forbidden_control(value) {
        return Err(GitToolError::unsafe_input(
            field,
            "control characters, NUL bytes, and Unicode bidi controls are forbidden",
        ));
    }
    Ok(())
}

/// Returns `true` when `text` contains NUL, C0/C1 control characters, DEL, or Unicode bidi overrides.
pub(crate) fn contains_forbidden_control(text: &str) -> bool {
    text.chars().any(|character| {
        let code = u32::from(character);
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code) || is_bidi_control(character)
    })
}

/// Returns `true` when `text` contains disallowed control bytes other than LF (`\n`) and HT (`\t`).
pub(crate) fn contains_forbidden_multiline_control(text: &str) -> bool {
    text.chars().any(|character| {
        if matches!(character, '\n' | '\t') {
            return false;
        }
        let code = u32::from(character);
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code) || is_bidi_control(character)
    })
}

/// Lexically validated, slash-separated, non-flag repository path scoped inside a workspace (`R13`).
///
/// Enforces:
/// - All [`RelativeResourcePath`] invariants (no leading `/`, no `\`, no `..`, no `.`, no NUL,
///   no Windows drive prefixes or reserved stream names).
/// - No leading `-` on the path or its first component (flag-injection refusal).
/// - No ASCII control or Unicode bidi override characters.
/// - No targeting of `.git` or `.jj` internal repository metadata directories.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct SafeRepoPath(RelativeResourcePath);

impl SafeRepoPath {
    /// Parse and validate a workspace-relative repository path without filesystem I/O.
    pub fn parse(raw: impl AsRef<str>) -> Result<Self, GitToolError> {
        let raw_str = raw.as_ref();
        if raw_str.is_empty() {
            return Err(GitToolError::unsafe_input(
                "path",
                "repository path must not be empty",
            ));
        }
        if raw_str.starts_with('-') {
            return Err(GitToolError::unsafe_input(
                "path",
                "leading `-` in path is forbidden to prevent CLI flag injection",
            ));
        }
        if raw_str.starts_with('~') {
            return Err(GitToolError::workspace_escape(
                "home-directory tilde paths are outside workspace",
            ));
        }
        if contains_forbidden_control(raw_str) {
            return Err(GitToolError::unsafe_input(
                "path",
                "control characters and Unicode bidi overrides are forbidden in paths",
            ));
        }
        check_path_text(raw_str)?;
        // Reject cross-platform VCS metadata directory aliases across all platforms before
        // platform-specific lexical normalization so `.git.`, `.git `, `.git::$INDEX_ALLOCATION`,
        // `GIT~1`, and HFS+ invisible-Unicode spellings always fail closed as WorkspaceEscape.
        if raw_str.split('/').any(is_vcs_metadata_segment) {
            return Err(GitToolError::workspace_escape(
                "access to internal VCS metadata directory (`.git`/`.jj`) is forbidden",
            ));
        }
        let relative = RelativeResourcePath::parse(raw_str)?;
        if relative.is_root() {
            return Err(GitToolError::unsafe_input(
                "path",
                "repository path must name a file or subdirectory",
            ));
        }
        let _validated_segments = validate_relative_path(relative.as_str())?;
        for segment in relative.segments() {
            if segment.starts_with('-') {
                return Err(GitToolError::unsafe_input(
                    "path",
                    "path segments starting with `-` are forbidden to prevent flag injection",
                ));
            }
            if is_vcs_metadata_segment(segment) {
                return Err(GitToolError::workspace_escape(
                    "access to internal VCS metadata directory (`.git`/`.jj`) is forbidden",
                ));
            }
            if segment.contains(':') {
                return Err(GitToolError::unsafe_input(
                    "path",
                    "colon `:` is forbidden in repository paths to prevent ADS and magic pathspecs",
                ));
            }
        }
        Ok(Self(relative))
    }

    /// Validate `raw` lexically AND resolve it through [`WorkspaceBoundary`] to defeat symlink escapes.
    pub fn resolve_in_workspace(
        boundary: &WorkspaceBoundary,
        raw: impl AsRef<str>,
    ) -> Result<(Self, ContainedPath), GitToolError> {
        let safe = Self::parse(raw)?;
        let contained = boundary.resolve(Path::new(safe.as_str()))?;
        Ok((safe, contained))
    }

    /// Convert a validated [`SafeRepoPath`] into its underlying [`RelativeResourcePath`].
    pub const fn as_relative(&self) -> &RelativeResourcePath {
        &self.0
    }

    /// Borrow the normalized slash-separated path text.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// Join this validated path onto a trusted workspace root path.
    pub fn join_onto(&self, root: &Path) -> PathBuf {
        let mut target = root.to_path_buf();
        for segment in self.0.segments() {
            target.push(segment);
        }
        target
    }
}

impl<'de> Deserialize<'de> for SafeRepoPath {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for SafeRepoPath {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Validate an optional workspace-relative working subdirectory (empty/root allowed).
pub fn resolve_workspace_subdir(
    boundary: &WorkspaceBoundary,
    raw: Option<&str>,
) -> Result<PathBuf, GitToolError> {
    let Some(subdir_text) = raw else {
        return Ok(boundary.as_path().to_path_buf());
    };
    if subdir_text.is_empty() || subdir_text == "." {
        return Ok(boundary.as_path().to_path_buf());
    }
    let (_, contained) = SafeRepoPath::resolve_in_workspace(boundary, subdir_text)?;
    if !contained.absolute.is_dir() {
        return Err(GitToolError::workspace_escape(
            "working_subdir does not exist or is not a directory inside workspace",
        ));
    }
    Ok(contained.absolute)
}

fn is_vcs_metadata_segment(segment: &str) -> bool {
    is_git_dir_name(segment) || is_jj_dir_name(segment)
}

fn is_jj_dir_name(segment: &str) -> bool {
    let stripped = segment
        .split(':')
        .next()
        .unwrap_or(segment)
        .trim_end_matches(['.', ' ']);
    let key = name_key(stripped);
    key == ".jj"
        || key.strip_prefix("jj~").is_some_and(|number| {
            !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
        })
}

/// Validated non-flag Git/Jujutsu revision specification (e.g. `HEAD`, `main`, `HEAD~1`, `a..b`, `@-`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct RevisionSpec(String);

impl RevisionSpec {
    /// Validate a Git or Jujutsu revision specification, strictly rejecting flag injection (`R13`).
    pub fn parse(raw: impl AsRef<str>) -> Result<Self, GitToolError> {
        let value = raw.as_ref();
        validate_non_flag_token("revision", value, MAX_REVISION_SPEC_LEN)?;
        if value.chars().any(|character| {
            character.is_whitespace()
                || matches!(
                    character,
                    ';' | '|' | '&' | '$' | '`' | '<' | '>' | '\'' | '"' | '*' | '?' | '[' | ']'
                )
        }) {
            return Err(GitToolError::unsafe_input(
                "revision",
                "whitespace, shell, or glob metacharacters are forbidden in revision specs",
            ));
        }

        let valid_endpoints = if let Some((left, right)) = value.split_once("...") {
            is_valid_revision_endpoint(left) && is_valid_revision_endpoint(right)
        } else if let Some((left, right)) = value.split_once("..") {
            is_valid_revision_endpoint(left) && is_valid_revision_endpoint(right)
        } else {
            is_valid_revision_endpoint(value)
        };
        if !valid_endpoints {
            return Err(GitToolError::unsafe_input(
                "revision",
                "malformed path traversal or separator in revision spec",
            ));
        }
        Ok(Self(value.to_owned()))
    }

    /// Borrow the validated revision spec string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for RevisionSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for RevisionSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Validated non-flag Git branch name or Jujutsu bookmark name (`R13`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct BranchName(String);

impl BranchName {
    /// Validate a Git branch / Jujutsu bookmark name following `git check-ref-format` + `R13`.
    pub fn parse(raw: impl AsRef<str>) -> Result<Self, GitToolError> {
        let value = raw.as_ref();
        validate_non_flag_token("branch", value, MAX_BRANCH_NAME_LEN)?;
        if value == "@"
            || value.starts_with('/')
            || value.ends_with('/')
            || value.starts_with('.')
            || value.ends_with('.')
            || value.contains("//")
            || value.contains("..")
            || value.contains("@{")
            || value.contains("/.")
            || value.contains("./")
            || Path::new(value)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
        {
            return Err(GitToolError::unsafe_input(
                "branch",
                "invalid Git ref / Jujutsu bookmark syntax",
            ));
        }
        if value.chars().any(|character| {
            character.is_whitespace()
                || matches!(
                    character,
                    '~' | '^' | ':' | '?' | '*' | '[' | '\\' | ';' | '|' | '&' | '$' | '`'
                )
        }) {
            return Err(GitToolError::unsafe_input(
                "branch",
                "forbidden character in branch/bookmark name",
            ));
        }
        for segment in value.split('/') {
            if segment.is_empty()
                || segment.starts_with('-')
                || Path::new(segment)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
            {
                return Err(GitToolError::unsafe_input(
                    "branch",
                    "branch segment must be non-empty and must not start with `-` or end with `.lock`",
                ));
            }
        }
        Ok(Self(value.to_owned()))
    }

    /// Borrow the validated branch/bookmark name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for BranchName {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for BranchName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Validated commit author identity (`name` + `email`), refusing flag and header injection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AuthorIdentity {
    /// Display name (e.g. `"OMS"`).
    pub name: String,
    /// Email address (e.g. `"25227303+pickpocket@users.noreply.github.com"`).
    pub email: String,
}

impl AuthorIdentity {
    /// Validate and construct a safe [`AuthorIdentity`].
    pub fn new(name: impl Into<String>, email: impl Into<String>) -> Result<Self, GitToolError> {
        let name = name.into();
        let email = email.into();
        if name.len() > MAX_AUTHOR_FIELD_LEN {
            return Err(GitToolError::LimitExceeded {
                resource: "author.name",
                actual: name.len(),
                limit: MAX_AUTHOR_FIELD_LEN,
            });
        }
        if email.len() > MAX_AUTHOR_FIELD_LEN {
            return Err(GitToolError::LimitExceeded {
                resource: "author.email",
                actual: email.len(),
                limit: MAX_AUTHOR_FIELD_LEN,
            });
        }
        if contains_forbidden_control(&name) {
            return Err(GitToolError::unsafe_input(
                "author.name",
                "control characters, NUL bytes, and Unicode bidi controls are forbidden",
            ));
        }
        if contains_forbidden_control(&email) {
            return Err(GitToolError::unsafe_input(
                "author.email",
                "control characters, NUL bytes, and Unicode bidi controls are forbidden",
            ));
        }
        let trimmed_name = name.trim();
        let trimmed_email = email.trim();
        validate_non_flag_token("author.name", trimmed_name, MAX_AUTHOR_FIELD_LEN)?;
        validate_non_flag_token("author.email", trimmed_email, MAX_AUTHOR_FIELD_LEN)?;
        if trimmed_name.contains('<') || trimmed_name.contains('>') {
            return Err(GitToolError::unsafe_input(
                "author.name",
                "angle brackets `<` and `>` are forbidden in author name",
            ));
        }
        if trimmed_email.contains('<')
            || trimmed_email.contains('>')
            || trimmed_email.chars().any(char::is_whitespace)
            || !trimmed_email.contains('@')
        {
            return Err(GitToolError::unsafe_input(
                "author.email",
                "author email must be a valid single-token address without `<`/`>`",
            ));
        }
        Ok(Self {
            name: trimmed_name.to_owned(),
            email: trimmed_email.to_owned(),
        })
    }

    /// Validate fields after construction or mutation.
    pub fn validate(&self) -> Result<(), GitToolError> {
        let _ = Self::new(self.name.clone(), self.email.clone())?;
        Ok(())
    }

    /// Format as Git's `Name <email>` author string.
    pub fn format_git_author(&self) -> String {
        format!("{} <{}>", self.name, self.email)
    }
}

impl<'de> Deserialize<'de> for AuthorIdentity {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct RawAuthorIdentity {
            name: String,
            email: String,
        }

        let raw = RawAuthorIdentity::deserialize(deserializer)?;
        Self::new(raw.name, raw.email).map_err(serde::de::Error::custom)
    }
}

/// Typed identifier for an agent recorded in [`crate::ChangeJournal`] (`CS-27`).
///
/// Leading `~` is reserved for internal pseudo-actors (`~head`, `~pre`, `~gap`, `~tail`, `~unrecorded`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct AgentId(String);

impl AgentId {
    /// Validate and construct an [`AgentId`].
    pub fn new(raw: impl Into<String>) -> Result<Self, GitToolError> {
        let value = raw.into();
        validate_non_flag_token("agent_id", &value, MAX_AGENT_ID_LEN)?;
        if value.trim() != value {
            return Err(GitToolError::unsafe_input(
                "agent_id",
                "must not have leading or trailing whitespace",
            ));
        }
        if value.starts_with('~') {
            return Err(GitToolError::unsafe_input(
                "agent_id",
                "leading `~` is reserved for internal attribution actors",
            ));
        }
        Ok(Self(value))
    }

    /// Borrow the agent identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for AgentId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for AgentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Typed commit object identifier (Git SHA-1/SHA-256 hex or Jujutsu commit/change ID).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct CommitOid(String);

impl CommitOid {
    /// Validate and construct a [`CommitOid`].
    pub fn parse(raw: impl AsRef<str>) -> Result<Self, GitToolError> {
        let value = raw.as_ref().trim();
        validate_non_flag_token("commit_oid", value, MAX_OID_LEN)?;
        if value.len() < 4 || !value.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
            return Err(GitToolError::unsafe_input(
                "commit_oid",
                "commit identifier must be 4..=64 ASCII alphanumeric characters",
            ));
        }
        Ok(Self(value.to_owned()))
    }

    /// Borrow the full commit identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Return a short display prefix (up to 12 characters).
    pub fn short(&self) -> &str {
        let len = self.0.len().min(12);
        self.0.get(..len).unwrap_or(&self.0)
    }
}

impl<'de> Deserialize<'de> for CommitOid {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for CommitOid {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// Validate a multi-line commit message body/header for size and forbidden control bytes.
pub fn validate_commit_message_bytes(message: &str) -> Result<(), GitToolError> {
    if message.trim().is_empty() {
        return Err(GitToolError::InvalidCommitPlan {
            message: "commit message must not be empty".to_owned(),
        });
    }
    if message.len() > MAX_COMMIT_MESSAGE_BYTES {
        return Err(GitToolError::LimitExceeded {
            resource: "commit_message",
            actual: message.len(),
            limit: MAX_COMMIT_MESSAGE_BYTES,
        });
    }
    if contains_forbidden_multiline_control(message) {
        return Err(GitToolError::unsafe_input(
            "commit_message",
            "NUL, control characters, and Unicode bidi overrides are forbidden in commit messages",
        ));
    }
    Ok(())
}

fn is_valid_revision_endpoint(endpoint: &str) -> bool {
    !(endpoint.is_empty()
        || endpoint.starts_with('-')
        || endpoint.starts_with('/')
        || endpoint.ends_with('/')
        || endpoint.starts_with('.')
        || endpoint.ends_with('.')
        || endpoint.contains("//")
        || endpoint.contains("..")
        || endpoint.contains("/.")
        || endpoint.contains("./")
        || endpoint.contains('\\')
        || endpoint.contains(':'))
}

/// Stat an entry relative to `root` via [`ConfinedRoot`] without following symlinks (`RFC-0002 §4.4.2`).
pub(crate) fn stat_confined_entry(
    root: &Path,
    path: &SafeRepoPath,
) -> Result<Option<DirEntryInfo>, GitToolError> {
    let confined = ConfinedRoot::open(root)?;
    match confined.stat_entry(path.as_str()) {
        Ok(entry) => Ok(Some(entry)),
        Err(FsSafeError::NotFound { .. }) => Ok(None),
        Err(other) => Err(other.into()),
    }
}

/// Read raw bytes from a regular file strictly beneath `root` via [`ConfinedRoot`], enforcing
/// `max_bytes` without following symlinks (`RFC-0002 §4.4.2`, `CS-37`).
pub(crate) fn read_confined_bytes(
    root: &Path,
    path: &SafeRepoPath,
    max_bytes: usize,
    resource: &'static str,
) -> Result<Vec<u8>, GitToolError> {
    let confined = ConfinedRoot::open(root)?;
    let read = confined.read_file_bounded(path.as_str(), max_bytes)?;
    if read.truncated {
        return Err(GitToolError::LimitExceeded {
            resource,
            actual: usize::try_from(read.total_size_bytes).unwrap_or(usize::MAX),
            limit: max_bytes,
        });
    }
    Ok(read.bytes)
}

/// Read a UTF-8 regular file strictly beneath `root` via [`ConfinedRoot`] with an explicit byte cap.
pub(crate) fn read_confined_utf8(
    root: &Path,
    path: &SafeRepoPath,
    max_bytes: usize,
    resource: &'static str,
) -> Result<String, GitToolError> {
    let bytes = read_confined_bytes(root, path, max_bytes, resource)?;
    String::from_utf8(bytes).map_err(|_| GitToolError::PatchError {
        message: format!("file `{path}` is not valid UTF-8 text"),
    })
}

/// Atomically write a regular file strictly beneath `root` via [`ConfinedRoot`] (`RFC-0002 §4.4.2`).
pub(crate) fn write_confined_atomic(
    root: &Path,
    path: &SafeRepoPath,
    content: &[u8],
    create_parents: bool,
) -> Result<(), GitToolError> {
    let confined = ConfinedRoot::open(root)?;
    confined.write_file_atomic(path.as_str(), content, create_parents, true)?;
    Ok(())
}
