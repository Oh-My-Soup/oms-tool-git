//! RFC-0002 `CS-60` Conventional Commit message formatting and linting.
//!
//! Enforces:
//! > The subject of a commit MUST have the form `type: summary` or `type(scope): summary`, with
//! > one of the types `feat`, `fix`, `perf`, `refactor`, `style`, `docs`, `test`, `ci`, `build`
//! > or `chore`.
//!
//! Multi-commit planning, topological dependency sorting, and execution are re-exported from
//! this module ([`CommitPlan`], [`MultiCommitSplit`], [`execute_multi_commit`]).

mod execute;
mod planner;

use std::fmt;

use serde::{Deserialize, Serialize};

pub(crate) use self::execute::build_multi_commit_preflight_diff;
pub use self::{
    execute::execute_multi_commit,
    planner::{
        CommitPlan, MAX_SPLIT_COMMITS, MultiCommitResult, MultiCommitSplit, PlannedChangelogUpdate,
        compute_dependency_order,
    },
};
use crate::{
    error::GitToolError,
    safety::{contains_forbidden_control, validate_commit_message_bytes},
};

/// Default maximum commit subject length recommended by RFC-0003 `GV-08`.
pub const MAX_SUBJECT_CHARS: usize = 72;

/// Hard maximum commit subject length tolerated even in relaxed lint mode (`CS-37`).
pub const HARD_MAX_SUBJECT_CHARS: usize = 120;

/// Maximum byte length of a Conventional Commit scope (`CS-37`).
pub const MAX_SCOPE_CHARS: usize = 64;

const FILLER_WORDS: &[&str] = &[
    "comprehensive",
    "various",
    "several",
    "improved",
    "enhanced",
    "better",
];

const META_PHRASES: &[&str] = &[
    "this commit",
    "this change",
    "updated code",
    "modified files",
];

/// The exact 10 Conventional Commit types permitted by RFC-0002 `CS-60`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConventionalType {
    /// New feature or user-visible capability.
    Feat,
    /// Bug fix.
    Fix,
    /// Performance improvement.
    Perf,
    /// Code restructuring without behavior change.
    Refactor,
    /// Formatting or stylistic change without behavior change.
    Style,
    /// Documentation changes.
    Docs,
    /// Test additions or updates.
    Test,
    /// CI workflow or automation changes.
    Ci,
    /// Build system or dependency changes.
    Build,
    /// Maintenance and repository chores.
    Chore,
}

impl ConventionalType {
    /// Canonical lowercase `CS-60` string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Feat => "feat",
            Self::Fix => "fix",
            Self::Perf => "perf",
            Self::Refactor => "refactor",
            Self::Style => "style",
            Self::Docs => "docs",
            Self::Test => "test",
            Self::Ci => "ci",
            Self::Build => "build",
            Self::Chore => "chore",
        }
    }

    /// Parse an exact lowercase `CS-60` commit type token.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "feat" => Some(Self::Feat),
            "fix" => Some(Self::Fix),
            "perf" => Some(Self::Perf),
            "refactor" => Some(Self::Refactor),
            "style" => Some(Self::Style),
            "docs" => Some(Self::Docs),
            "test" => Some(Self::Test),
            "ci" => Some(Self::Ci),
            "build" => Some(Self::Build),
            "chore" => Some(Self::Chore),
            _ => None,
        }
    }
}

impl fmt::Display for ConventionalType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Structured Conventional Commit message adhering to `CS-60`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConventionalMessage {
    /// Mandatory `CS-60` commit type.
    pub commit_type: ConventionalType,
    /// Optional scope inside parentheses (`type(scope): summary`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    /// Concise single-line summary following `: `.
    pub summary: String,
    /// Optional body paragraphs/lines separated from the subject by a blank line.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body: Vec<String>,
    /// Optional commit trailers/footers (e.g. `Fixes #42`, `BREAKING CHANGE: ...`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub footers: Vec<String>,
}

impl ConventionalMessage {
    /// Construct a minimal single-line [`ConventionalMessage`].
    pub fn new(
        commit_type: ConventionalType,
        scope: Option<String>,
        summary: impl Into<String>,
    ) -> Self {
        Self {
            commit_type,
            scope,
            summary: summary.into(),
            body: Vec::new(),
            footers: Vec::new(),
        }
    }

    /// Render the canonical `CS-60` subject line (`type: summary` or `type(scope): summary`).
    pub fn subject(&self) -> String {
        match self
            .scope
            .as_deref()
            .map(str::trim)
            .filter(|val| !val.is_empty())
        {
            Some(scope) => format!("{}({scope}): {}", self.commit_type, self.summary.trim()),
            None => format!("{}: {}", self.commit_type, self.summary.trim()),
        }
    }

    /// Render the full multi-line commit message (subject + optional body + optional footers).
    pub fn format(&self) -> String {
        let mut sections = vec![self.subject()];
        let body_text = self
            .body
            .iter()
            .map(|line| line.trim_end())
            .collect::<Vec<_>>()
            .join("\n");
        if !body_text.trim().is_empty() {
            sections.push(body_text);
        }
        let footer_text = self
            .footers
            .iter()
            .map(|line| line.trim())
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        if !footer_text.is_empty() {
            sections.push(footer_text);
        }
        let mut rendered = sections.join("\n\n");
        rendered.push('\n');
        rendered
    }
}

/// Severity of a [`CommitLintIssue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintSeverity {
    /// Hard rule violation (rejects the commit under `CS-60`).
    Error,
    /// Advisory quality warning.
    Warning,
}

/// One diagnostic produced by [`lint_commit_message`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitLintIssue {
    /// Rule severity.
    pub severity: LintSeverity,
    /// Stable rule code (e.g. `"cs60.subject_format"`, `"cs60.subject_length"`).
    pub code: String,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Policy knobs for [`lint_commit_message_with_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitLintPolicy {
    /// Maximum subject character count before reporting an error (`72` by default).
    pub max_subject_chars: usize,
    /// Report trailing period in commit subject as a warning (`true` by default).
    pub warn_trailing_period: bool,
    /// Reject `!` breaking marker in header under strict RFC-0003 D.2 matching (`true` by default).
    pub strict_cs60_header: bool,
}

impl Default for CommitLintPolicy {
    fn default() -> Self {
        Self {
            max_subject_chars: MAX_SUBJECT_CHARS,
            warn_trailing_period: true,
            strict_cs60_header: true,
        }
    }
}

/// Structured outcome of linting a Conventional Commit message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitLintReport {
    /// `true` when zero [`LintSeverity::Error`] issues were found.
    pub valid: bool,
    /// Parsed [`ConventionalMessage`] when the header matched `CS-60`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parsed: Option<ConventionalMessage>,
    /// Ordered lint errors and warnings.
    pub issues: Vec<CommitLintIssue>,
}

impl CommitLintReport {
    /// Return all hard error diagnostics.
    pub fn errors(&self) -> Vec<&CommitLintIssue> {
        self.issues
            .iter()
            .filter(|issue| issue.severity == LintSeverity::Error)
            .collect()
    }

    /// Fail closed with [`GitToolError::InvalidCommitPlan`] when `self.valid` is `false`.
    pub fn into_result(self) -> Result<Self, GitToolError> {
        if self.valid {
            return Ok(self);
        }
        let summary = self
            .errors()
            .into_iter()
            .map(|issue| format!("[{}] {}", issue.code, issue.message))
            .collect::<Vec<_>>()
            .join("; ");
        Err(GitToolError::InvalidCommitPlan { message: summary })
    }
}

/// Parse and lint a commit message strictly against RFC-0002 `CS-60`.
pub fn lint_commit_message(message: &str) -> CommitLintReport {
    lint_commit_message_with_policy(message, CommitLintPolicy::default(), &[])
}

/// Parse and lint a commit message with custom [`CommitLintPolicy`] and optional changed file list.
pub fn lint_commit_message_with_policy(
    message: &str,
    policy: CommitLintPolicy,
    changed_files: &[String],
) -> CommitLintReport {
    let mut issues = Vec::new();
    if let Err(error) = validate_commit_message_bytes(message) {
        issues.push(CommitLintIssue {
            severity: LintSeverity::Error,
            code: "cs60.message_bytes".to_owned(),
            message: error.to_string(),
        });
        return CommitLintReport {
            valid: false,
            parsed: None,
            issues,
        };
    }

    let lines: Vec<&str> = message.lines().collect();
    let subject = lines
        .first()
        .copied()
        .unwrap_or_default()
        .trim_end_matches('\r');

    if subject.is_empty() {
        issues.push(CommitLintIssue {
            severity: LintSeverity::Error,
            code: "cs60.empty_subject".to_owned(),
            message: "commit subject line must not be empty".to_owned(),
        });
        return CommitLintReport {
            valid: false,
            parsed: None,
            issues,
        };
    }

    if subject.starts_with("Merge ") || subject.starts_with("Revert \"Merge") {
        issues.push(CommitLintIssue {
            severity: LintSeverity::Error,
            code: "cs60.merge_subject".to_owned(),
            message: "merge-style commit subjects are forbidden under CS-60".to_owned(),
        });
    }

    let subject_chars = subject.chars().count();
    let max_chars = policy.max_subject_chars.min(HARD_MAX_SUBJECT_CHARS);
    if subject_chars > max_chars {
        issues.push(CommitLintIssue {
            severity: LintSeverity::Error,
            code: "cs60.subject_length".to_owned(),
            message: format!(
                "commit subject is {subject_chars} chars, exceeding max {max_chars} chars"
            ),
        });
    }

    if let Some(second_line) = lines.get(1).copied() {
        if !second_line.trim().is_empty() {
            issues.push(CommitLintIssue {
                severity: LintSeverity::Error,
                code: "cs60.blank_line".to_owned(),
                message: "line 2 must be blank separating subject from commit body".to_owned(),
            });
        }
    }

    let parsed = match parse_subject_header(subject, policy.strict_cs60_header) {
        Ok((commit_type, scope, summary)) => {
            if policy.warn_trailing_period && summary.ends_with('.') {
                issues.push(CommitLintIssue {
                    severity: LintSeverity::Warning,
                    code: "cs60.trailing_period".to_owned(),
                    message: "avoid ending the commit summary with a period".to_owned(),
                });
            }
            let lower_summary = summary.to_ascii_lowercase();
            for filler in FILLER_WORDS {
                if contains_word(&lower_summary, filler) {
                    issues.push(CommitLintIssue {
                        severity: LintSeverity::Warning,
                        code: "cs60.filler_word".to_owned(),
                        message: format!("avoid vague filler word `{filler}` in commit summary"),
                    });
                }
            }
            for phrase in META_PHRASES {
                if lower_summary.contains(phrase) {
                    issues.push(CommitLintIssue {
                        severity: LintSeverity::Warning,
                        code: "cs60.meta_phrase".to_owned(),
                        message: format!("avoid meta phrase `{phrase}` in commit summary"),
                    });
                }
            }
            if !changed_files.is_empty() {
                check_type_file_consistency(commit_type, changed_files, &mut issues);
            }

            let body = lines
                .get(2..)
                .unwrap_or_default()
                .iter()
                .map(|line| (*line).trim_end_matches('\r').to_owned())
                .collect();
            Some(ConventionalMessage {
                commit_type,
                scope,
                summary,
                body,
                footers: Vec::new(),
            })
        }
        Err(reason) => {
            issues.push(CommitLintIssue {
                severity: LintSeverity::Error,
                code: "cs60.subject_format".to_owned(),
                message: reason,
            });
            None
        }
    };

    let valid = !issues
        .iter()
        .any(|issue| issue.severity == LintSeverity::Error);
    CommitLintReport {
        valid,
        parsed,
        issues,
    }
}

fn parse_subject_header(
    subject: &str,
    strict_cs60_header: bool,
) -> Result<(ConventionalType, Option<String>, String), String> {
    let (prefix, summary_raw) = subject.split_once(": ").ok_or_else(|| {
        "subject must match `type: summary` or `type(scope): summary` (CS-60)".to_owned()
    })?;
    let summary = summary_raw.trim();
    if summary.is_empty() {
        return Err("commit summary after `: ` must not be empty (CS-60)".to_owned());
    }
    if contains_forbidden_control(summary) {
        return Err("commit summary contains forbidden control characters".to_owned());
    }

    let clean_prefix = if let Some(stripped) = prefix.strip_suffix('!') {
        if strict_cs60_header {
            return Err(
                "strict CS-60 header rejects `!` suffix; describe breaking changes in body/footer"
                    .to_owned(),
            );
        }
        stripped
    } else {
        prefix
    };

    let (type_part, scope) = if let Some(open_idx) = clean_prefix.find('(') {
        let Some(after_open) = clean_prefix.get(open_idx.saturating_add(1)..) else {
            return Err("malformed scope in commit subject".to_owned());
        };
        let Some(scope_raw) = after_open.strip_suffix(')') else {
            return Err(
                "scope in commit subject must end with `)` immediately before `: `".to_owned(),
            );
        };
        if scope_raw.is_empty()
            || scope_raw.contains('(')
            || scope_raw.contains(')')
            || scope_raw.chars().any(char::is_whitespace)
            || scope_raw.chars().count() > MAX_SCOPE_CHARS
            || contains_forbidden_control(scope_raw)
        {
            return Err(
                "commit scope must be non-empty, <= 64 chars, with no parentheses or whitespace"
                    .to_owned(),
            );
        }
        let type_slice = clean_prefix.get(..open_idx).unwrap_or_default();
        (type_slice, Some(scope_raw.to_owned()))
    } else {
        (clean_prefix, None)
    };

    let commit_type = ConventionalType::parse(type_part).ok_or_else(|| {
        format!(
            "unsupported commit type `{type_part}`; CS-60 allows only feat, fix, perf, refactor, style, docs, test, ci, build, chore"
        )
    })?;

    Ok((commit_type, scope, summary.to_owned()))
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    haystack
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|word| word == needle)
}

fn check_type_file_consistency(
    commit_type: ConventionalType,
    files: &[String],
    issues: &mut Vec<CommitLintIssue>,
) {
    let lower_files: Vec<String> = files.iter().map(|path| path.to_ascii_lowercase()).collect();
    let has_docs = lower_files.iter().any(|path| {
        std::path::Path::new(path).extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("md")
                || ext.eq_ignore_ascii_case("mdx")
                || ext.eq_ignore_ascii_case("rst")
                || ext.eq_ignore_ascii_case("adoc")
        }) || path.starts_with("docs/")
    });
    let has_tests = lower_files.iter().any(|path| {
        path.starts_with("tests/")
            || path.contains("/tests/")
            || path.contains("_test.")
            || path.contains(".test.")
            || path.contains(".spec.")
    });
    let has_ci = lower_files
        .iter()
        .any(|path| path.starts_with(".github/workflows/") || path.starts_with(".gitlab-ci"));
    let has_build = lower_files.iter().any(|path| {
        path.ends_with("cargo.toml")
            || path.ends_with("cargo.lock")
            || path.ends_with("package.json")
            || path.ends_with("makefile")
            || path.ends_with("build.rs")
    });

    match commit_type {
        ConventionalType::Docs if !has_docs => issues.push(CommitLintIssue {
            severity: LintSeverity::Warning,
            code: "cs60.type_files_mismatch".to_owned(),
            message: "docs commit does not modify documentation files".to_owned(),
        }),
        ConventionalType::Test if !has_tests => issues.push(CommitLintIssue {
            severity: LintSeverity::Warning,
            code: "cs60.type_files_mismatch".to_owned(),
            message: "test commit does not modify test files".to_owned(),
        }),
        ConventionalType::Ci if !has_ci => issues.push(CommitLintIssue {
            severity: LintSeverity::Warning,
            code: "cs60.type_files_mismatch".to_owned(),
            message: "ci commit does not modify CI workflow files".to_owned(),
        }),
        ConventionalType::Build if !has_build => issues.push(CommitLintIssue {
            severity: LintSeverity::Warning,
            code: "cs60.type_files_mismatch".to_owned(),
            message: "build commit does not modify build configuration files".to_owned(),
        }),
        _ => {}
    }
}
