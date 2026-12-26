//! Pure-Rust unified diff parser and selective hunk matching.
//!
//! Parses `git diff` / `jj diff --git` output into typed files and 1-based hunks, selects exact
//! subsets (`HunkSpec::All`, `HunkSpec::Indices`, `HunkSpec::LineRange`), and exposes selective
//! patch reconstruction ([`build_selective_patch`]) and whole-snapshot diffing
//! ([`format_text_patch`]).

mod patch;

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

pub(crate) use self::patch::build_selective_patch_with_applied;
pub use self::patch::{
    DEFAULT_PATCH_CONTEXT_LINES, DiffRegion, MAX_LCS_CELL_BUDGET, build_selective_patch,
    compute_changed_regions, format_text_patch, join_patches,
};
use crate::{error::GitToolError, safety::SafeRepoPath};

/// Maximum unified diff bytes parsed in one call (`CS-37`).
pub const MAX_PARSED_DIFF_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of file sections accepted in one parsed diff (`CS-37`).
pub const MAX_DIFF_FILES: usize = 1_024;

/// Maximum number of hunks accepted per file section (`CS-37`).
pub const MAX_HUNKS_PER_FILE: usize = 2_048;

pub(super) const NO_NEWLINE_MARKER: &str = "\\ No newline at end of file";

/// Kind of a single line inside a unified diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HunkLineKind {
    /// Unchanged context line (` `).
    Context,
    /// Added line (`+`).
    Added,
    /// Removed line (`-`).
    Removed,
    /// Metadata marker (`\ No newline at end of file`).
    NoNewline,
}

/// One parsed line inside a [`DiffHunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HunkLine {
    /// Classification of the line.
    pub kind: HunkLineKind,
    /// Line payload without its leading diff prefix (` `, `+`, `-`) or trailing `\n`.
    pub text: String,
}

/// One parsed unified diff hunk (`@@ -old_start,old_count +new_start,new_count @@`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    /// 1-based hunk index within its [`FileDiff`].
    pub index: usize,
    /// Exact original `@@ ... @@` header line (without trailing `\n`).
    pub header: String,
    /// Optional function/section context after the closing `@@`.
    pub section_heading: String,
    /// 1-based start line in the old file (`0` when empty).
    pub old_start: usize,
    /// Number of lines covered in the old file.
    pub old_count: usize,
    /// 1-based start line in the new file (`0` when empty).
    pub new_start: usize,
    /// Number of lines covered in the new file.
    pub new_count: usize,
    /// Structured lines inside this hunk.
    pub lines: Vec<HunkLine>,
    /// Count of `+` lines in this hunk.
    pub additions: usize,
    /// Count of `-` lines in this hunk.
    pub deletions: usize,
    /// Raw hunk body lines (excluding the `@@ ... @@` header, with original line endings).
    pub body: String,
}

impl DiffHunk {
    /// Returns `true` when this hunk touches any line in the inclusive 1-based new-file range
    /// `start..=end`.
    pub fn overlaps_new_line_range(&self, start: usize, end: usize) -> bool {
        if start == 0 || end < start {
            return false;
        }
        if self.new_count == 0 {
            return self.new_start >= start && self.new_start <= end;
        }
        let hunk_end = self
            .new_start
            .saturating_add(self.new_count)
            .saturating_sub(1);
        self.new_start <= end && hunk_end >= start
    }
}

/// One file section parsed from a unified Git diff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDiff {
    /// Old repository-relative path (`None` for newly created files).
    pub old_path: Option<String>,
    /// New repository-relative path (`None` for deleted files).
    pub new_path: Option<String>,
    /// Canonical display path (`new_path`, falling back to `old_path`).
    pub path: String,
    /// `true` when the file is newly created (`new file mode` or `--- /dev/null`).
    pub is_new_file: bool,
    /// `true` when the file is deleted (`deleted file mode` or `+++ /dev/null`).
    pub is_deleted_file: bool,
    /// `true` when the diff represents a binary file.
    pub is_binary: bool,
    /// Raw file header lines (`diff --git ...` up to, not including, the first `@@` line).
    pub header: String,
    /// Parsed unified hunks for this file.
    pub hunks: Vec<DiffHunk>,
    /// Total added lines across all hunks.
    pub additions: usize,
    /// Total removed lines across all hunks.
    pub deletions: usize,
    /// Complete raw diff section for this file.
    pub raw: String,
}

/// Complete parsed unified diff containing all file sections.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDiff {
    /// Ordered list of changed file sections.
    pub files: Vec<FileDiff>,
}

impl ParsedDiff {
    /// Look up a file section by repository-relative path.
    pub fn file(&self, path: &str) -> Option<&FileDiff> {
        self.files
            .iter()
            .find(|file| file.path == path || file.old_path.as_deref() == Some(path))
    }

    /// Total number of added lines across all parsed files.
    pub fn total_additions(&self) -> usize {
        self.files
            .iter()
            .fold(0usize, |acc, file| acc.saturating_add(file.additions))
    }

    /// Total number of deleted lines across all parsed files.
    pub fn total_deletions(&self) -> usize {
        self.files
            .iter()
            .fold(0usize, |acc, file| acc.saturating_add(file.deletions))
    }
}

/// Which hunks of a changed file should be selected for staging or committing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HunkSpec {
    /// Select the entire file diff (all hunks or full binary/mode change).
    All,
    /// Select specific 1-based hunk indices within the file diff.
    Indices {
        /// 1-based hunk indices (duplicates are normalized; out-of-range fails closed).
        indices: Vec<usize>,
    },
    /// Select all hunks overlapping an inclusive 1-based line range in the new file.
    LineRange {
        /// First 1-based line (inclusive).
        start: usize,
        /// Last 1-based line (inclusive).
        end: usize,
    },
}

/// Selective hunk staging specification for a single validated repository path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HunkSelection {
    /// Validated workspace-relative file path.
    pub path: SafeRepoPath,
    /// Which hunks of `path` to include.
    pub hunks: HunkSpec,
}

/// Validation failure reported for a [`HunkSelection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HunkSelectionError {
    /// Path of the offending selection.
    pub path: String,
    /// Human-readable reason the selection was rejected.
    pub reason: String,
}

/// Parse a unified Git diff (`git diff` or `jj diff --git`) into structured files and hunks.
pub fn parse_unified_diff(raw_diff: &str) -> Result<ParsedDiff, GitToolError> {
    if raw_diff.len() > MAX_PARSED_DIFF_BYTES {
        return Err(GitToolError::LimitExceeded {
            resource: "diff_bytes",
            actual: raw_diff.len(),
            limit: MAX_PARSED_DIFF_BYTES,
        });
    }
    if raw_diff.trim().is_empty() {
        return Ok(ParsedDiff::default());
    }

    let bytes = raw_diff.as_bytes();
    let mut section_starts = Vec::new();
    for (match_idx, _) in raw_diff.match_indices("diff --git ") {
        let is_line_start = match_idx == 0
            || match_idx
                .checked_sub(1)
                .and_then(|prev| bytes.get(prev))
                .copied()
                == Some(b'\n');
        if is_line_start {
            section_starts.push(match_idx);
        }
    }

    if section_starts.is_empty() {
        return Err(GitToolError::PatchError {
            message: "diff contains no `diff --git` file headers".to_owned(),
        });
    }
    if section_starts.len() > MAX_DIFF_FILES {
        return Err(GitToolError::LimitExceeded {
            resource: "diff_files",
            actual: section_starts.len(),
            limit: MAX_DIFF_FILES,
        });
    }

    let mut files = Vec::with_capacity(section_starts.len());
    for (section_pos, start_idx) in section_starts.iter().copied().enumerate() {
        let end_idx = section_starts
            .get(section_pos.saturating_add(1))
            .copied()
            .unwrap_or(raw_diff.len());
        let section = raw_diff
            .get(start_idx..end_idx)
            .ok_or_else(|| GitToolError::PatchError {
                message: "invalid UTF-8 boundary while slicing diff section".to_owned(),
            })?;
        files.push(parse_file_section(section)?);
    }

    Ok(ParsedDiff { files })
}

fn parse_file_section(section: &str) -> Result<FileDiff, GitToolError> {
    let raw_lines: Vec<&str> = section.split_inclusive('\n').collect();
    let first_line = raw_lines
        .first()
        .copied()
        .ok_or_else(|| GitToolError::PatchError {
            message: "empty file diff section".to_owned(),
        })?
        .trim_end_matches(['\r', '\n']);

    let header_rest =
        first_line
            .strip_prefix("diff --git ")
            .ok_or_else(|| GitToolError::PatchError {
                message: "missing `diff --git ` prefix".to_owned(),
            })?;
    let (parsed_old, parsed_new) = split_git_diff_header_paths(header_rest)?;

    let mut old_path = Some(parsed_old);
    let mut new_path = Some(parsed_new);
    let mut is_new_file = false;
    let mut is_deleted_file = false;
    let mut is_binary = false;
    let mut header_buf = String::new();
    let mut hunks = Vec::new();
    let mut line_cursor = 0usize;

    while let Some(raw_line) = raw_lines.get(line_cursor).copied() {
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);
        if trimmed.starts_with("@@ ") {
            break;
        }
        header_buf.push_str(raw_line);
        if trimmed.starts_with("new file mode ") {
            is_new_file = true;
            old_path = None;
        } else if trimmed.starts_with("deleted file mode ") {
            is_deleted_file = true;
            new_path = None;
        } else if let Some(rename_src) = trimmed.strip_prefix("rename from ") {
            old_path = Some(unquote_git_path(rename_src)?);
        } else if let Some(rename_dst) = trimmed.strip_prefix("rename to ") {
            new_path = Some(unquote_git_path(rename_dst)?);
        } else if let Some(marker) = trimmed.strip_prefix("--- ") {
            old_path = parse_marker_path(marker, "a/")?;
            if old_path.is_none() {
                is_new_file = true;
            }
        } else if let Some(marker) = trimmed.strip_prefix("+++ ") {
            new_path = parse_marker_path(marker, "b/")?;
            if new_path.is_none() {
                is_deleted_file = true;
            }
        } else if trimmed == "GIT binary patch"
            || (trimmed.starts_with("Binary files ") && trimmed.ends_with(" differ"))
        {
            is_binary = true;
        }
        line_cursor = line_cursor.saturating_add(1);
    }

    while let Some(raw_line) = raw_lines.get(line_cursor).copied() {
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);
        if !trimmed.starts_with("@@ ") {
            line_cursor = line_cursor.saturating_add(1);
            continue;
        }
        if hunks.len() >= MAX_HUNKS_PER_FILE {
            return Err(GitToolError::LimitExceeded {
                resource: "hunks_per_file",
                actual: hunks.len().saturating_add(1),
                limit: MAX_HUNKS_PER_FILE,
            });
        }
        let next_index = hunks
            .len()
            .checked_add(1)
            .ok_or(GitToolError::ArithmeticOverflow {
                context: "hunk index",
            })?;
        let (hunk, next_cursor) = parse_hunk(&raw_lines, line_cursor, next_index)?;
        hunks.push(hunk);
        line_cursor = next_cursor;
    }

    let additions = hunks
        .iter()
        .fold(0usize, |acc, hunk| acc.saturating_add(hunk.additions));
    let deletions = hunks
        .iter()
        .fold(0usize, |acc, hunk| acc.saturating_add(hunk.deletions));
    let canonical_path = new_path
        .clone()
        .or_else(|| old_path.clone())
        .ok_or_else(|| GitToolError::PatchError {
            message: "diff file section carries neither old nor new path".to_owned(),
        })?;

    Ok(FileDiff {
        old_path,
        new_path,
        path: canonical_path,
        is_new_file,
        is_deleted_file,
        is_binary,
        header: header_buf,
        hunks,
        additions,
        deletions,
        raw: section.to_owned(),
    })
}

fn parse_hunk(
    raw_lines: &[&str],
    header_idx: usize,
    hunk_index: usize,
) -> Result<(DiffHunk, usize), GitToolError> {
    let header_raw =
        raw_lines
            .get(header_idx)
            .copied()
            .ok_or_else(|| GitToolError::PatchError {
                message: "missing hunk header".to_owned(),
            })?;
    let header = header_raw.trim_end_matches(['\r', '\n']);
    let (old_start, old_count, new_start, new_count, section_heading) = parse_hunk_header(header)?;

    let mut lines = Vec::new();
    let mut body = String::new();
    let mut additions = 0usize;
    let mut deletions = 0usize;
    let mut cursor = header_idx.saturating_add(1);

    while let Some(raw_line) = raw_lines.get(cursor).copied() {
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);
        if trimmed.starts_with("@@ ") || trimmed.starts_with("diff --git ") {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix('+') {
            additions = additions.saturating_add(1);
            lines.push(HunkLine {
                kind: HunkLineKind::Added,
                text: rest.to_owned(),
            });
            body.push_str(raw_line);
        } else if let Some(rest) = trimmed.strip_prefix('-') {
            deletions = deletions.saturating_add(1);
            lines.push(HunkLine {
                kind: HunkLineKind::Removed,
                text: rest.to_owned(),
            });
            body.push_str(raw_line);
        } else if let Some(rest) = trimmed.strip_prefix(' ') {
            lines.push(HunkLine {
                kind: HunkLineKind::Context,
                text: rest.to_owned(),
            });
            body.push_str(raw_line);
        } else if trimmed == NO_NEWLINE_MARKER {
            lines.push(HunkLine {
                kind: HunkLineKind::NoNewline,
                text: trimmed.to_owned(),
            });
            body.push_str(raw_line);
        } else if trimmed.is_empty() {
            lines.push(HunkLine {
                kind: HunkLineKind::Context,
                text: String::new(),
            });
            body.push_str(raw_line);
        } else {
            break;
        }
        cursor = cursor.saturating_add(1);
    }

    Ok((
        DiffHunk {
            index: hunk_index,
            header: header.to_owned(),
            section_heading,
            old_start,
            old_count,
            new_start,
            new_count,
            lines,
            additions,
            deletions,
            body,
        },
        cursor,
    ))
}

pub(crate) fn parse_hunk_header(
    header: &str,
) -> Result<(usize, usize, usize, usize, String), GitToolError> {
    let after_open = header
        .strip_prefix("@@ ")
        .ok_or_else(|| GitToolError::PatchError {
            message: format!("malformed hunk header `{header}`"),
        })?;
    let (ranges_part, heading_raw) =
        after_open
            .split_once(" @@")
            .ok_or_else(|| GitToolError::PatchError {
                message: format!("unterminated hunk header `{header}`"),
            })?;
    let mut parts = ranges_part.split_whitespace();
    let old_token = parts.next().ok_or_else(|| GitToolError::PatchError {
        message: format!("missing old range in hunk header `{header}`"),
    })?;
    let new_token = parts.next().ok_or_else(|| GitToolError::PatchError {
        message: format!("missing new range in hunk header `{header}`"),
    })?;
    let old_range = old_token
        .strip_prefix('-')
        .ok_or_else(|| GitToolError::PatchError {
            message: format!("old range must start with `-` in `{header}`"),
        })?;
    let new_range = new_token
        .strip_prefix('+')
        .ok_or_else(|| GitToolError::PatchError {
            message: format!("new range must start with `+` in `{header}`"),
        })?;
    let (old_start, old_count) = parse_range_pair(old_range, header)?;
    let (new_start, new_count) = parse_range_pair(new_range, header)?;
    let section_heading = heading_raw.trim_start().to_owned();
    Ok((old_start, old_count, new_start, new_count, section_heading))
}

fn parse_range_pair(range: &str, header: &str) -> Result<(usize, usize), GitToolError> {
    if let Some((start_str, count_str)) = range.split_once(',') {
        let start = start_str
            .parse::<usize>()
            .map_err(|_| GitToolError::PatchError {
                message: format!("invalid line number in `{header}`"),
            })?;
        let count = count_str
            .parse::<usize>()
            .map_err(|_| GitToolError::PatchError {
                message: format!("invalid line count in `{header}`"),
            })?;
        Ok((start, count))
    } else {
        let start = range
            .parse::<usize>()
            .map_err(|_| GitToolError::PatchError {
                message: format!("invalid line number in `{header}`"),
            })?;
        Ok((start, 1))
    }
}

pub(crate) fn split_git_diff_header_paths(rest: &str) -> Result<(String, String), GitToolError> {
    // Fast exact match for unquoted identical old/new paths (`a/<path> b/<path>`), including
    // paths containing spaces or even `" b/"`.
    if !rest.starts_with('"') && rest.len() >= 5 && rest.len().saturating_sub(1).is_multiple_of(2) {
        let mid = rest.len().saturating_sub(1) / 2;
        if rest.as_bytes().get(mid) == Some(&b' ') {
            if let (Some(left), Some(right)) = (rest.get(..mid), rest.get(mid.saturating_add(1)..))
            {
                if let (Some(left_path), Some(right_path)) =
                    (left.strip_prefix("a/"), right.strip_prefix("b/"))
                {
                    if left_path == right_path {
                        return Ok((left_path.to_owned(), right_path.to_owned()));
                    }
                }
            }
        }
    }

    let (first_token, remainder) = take_first_diff_path_token(rest)?;
    let trimmed_rem = remainder.trim_start();
    let second_token = parse_trailing_diff_path_token(trimmed_rem)?;
    let old_path = strip_git_prefix(&first_token, "a/");
    let new_path = strip_git_prefix(&second_token, "b/");
    Ok((old_path, new_path))
}

fn take_first_diff_path_token(input: &str) -> Result<(String, &str), GitToolError> {
    if input.starts_with('"') {
        return take_quoted_diff_path_token(input);
    }
    if let Some((token, _tail)) = input.split_once(" \"b/") {
        return Ok((
            token.to_owned(),
            input.get(token.len()..).unwrap_or_default(),
        ));
    }
    if let Some((token, _tail)) = input.split_once(" b/") {
        return Ok((
            token.to_owned(),
            input.get(token.len()..).unwrap_or_default(),
        ));
    }
    if let Some((token, tail)) = input.split_once(' ') {
        return Ok((token.to_owned(), tail));
    }
    Ok((input.to_owned(), ""))
}

fn parse_trailing_diff_path_token(input: &str) -> Result<String, GitToolError> {
    if input.starts_with('"') {
        let (decoded, _) = take_quoted_diff_path_token(input)?;
        return Ok(decoded);
    }
    // The second token extends to the end of the `diff --git` line so unquoted paths containing
    // spaces (such as `b/my dir/file 1.bin` in binary/mode-only/empty-file diffs) stay intact.
    Ok(input.to_owned())
}

fn take_quoted_diff_path_token(input: &str) -> Result<(String, &str), GitToolError> {
    let mut escaped = false;
    let mut closing_idx = None;
    for (byte_idx, character) in input.char_indices().skip(1) {
        if escaped {
            escaped = false;
            continue;
        }
        if character == '\\' {
            escaped = true;
        } else if character == '"' {
            closing_idx = Some(byte_idx);
            break;
        }
    }
    let close = closing_idx.ok_or_else(|| GitToolError::PatchError {
        message: "unterminated quoted path in diff header".to_owned(),
    })?;
    let end_with_quote = close.saturating_add(1);
    let quoted = input
        .get(..end_with_quote)
        .ok_or_else(|| GitToolError::PatchError {
            message: "invalid quoted path slice".to_owned(),
        })?;
    let tail = input.get(end_with_quote..).unwrap_or_default();
    Ok((unquote_git_path(quoted)?, tail))
}

fn parse_marker_path(raw: &str, prefix: &str) -> Result<Option<String>, GitToolError> {
    let stripped_tab = raw.split('\t').next().unwrap_or(raw).trim();
    if stripped_tab == "/dev/null" {
        return Ok(None);
    }
    let decoded = unquote_git_path(stripped_tab)?;
    Ok(Some(strip_git_prefix(&decoded, prefix)))
}

fn strip_git_prefix(path: &str, prefix: &str) -> String {
    path.strip_prefix(prefix).unwrap_or(path).to_owned()
}

pub(crate) fn unquote_git_path(raw: &str) -> Result<String, GitToolError> {
    let Some(inner) = raw
        .strip_prefix('"')
        .and_then(|text| text.strip_suffix('"'))
    else {
        return Ok(raw.to_owned());
    };
    let mut output = Vec::with_capacity(inner.len());
    let bytes = inner.as_bytes();
    let mut idx = 0usize;
    while let Some(&byte) = bytes.get(idx) {
        if byte != b'\\' {
            output.push(byte);
            idx = idx.saturating_add(1);
            continue;
        }
        idx = idx.saturating_add(1);
        let Some(&next) = bytes.get(idx) else {
            return Err(GitToolError::PatchError {
                message: "dangling escape in quoted git path".to_owned(),
            });
        };
        match next {
            b'\\' => output.push(b'\\'),
            b'"' => output.push(b'"'),
            b'n' => output.push(b'\n'),
            b'r' => output.push(b'\r'),
            b't' => output.push(b'\t'),
            b'0'..=b'7' => {
                let mut value = u32::from(next - b'0');
                for _step in 0..2 {
                    if let Some(&octal_byte) = bytes.get(idx.saturating_add(1)) {
                        if (b'0'..=b'7').contains(&octal_byte) {
                            idx = idx.saturating_add(1);
                            value = value
                                .saturating_mul(8)
                                .saturating_add(u32::from(octal_byte - b'0'));
                        } else {
                            break;
                        }
                    }
                }
                let decoded_byte = u8::try_from(value).map_err(|_| GitToolError::PatchError {
                    message: "octal escape out of byte range in quoted git path".to_owned(),
                })?;
                output.push(decoded_byte);
            }
            other => output.push(other),
        }
        idx = idx.saturating_add(1);
    }
    String::from_utf8(output).map_err(|_| GitToolError::PatchError {
        message: "quoted git path is not valid UTF-8".to_owned(),
    })
}

/// Select matching hunks from `file` according to `spec`.
pub fn select_file_hunks<'file>(
    file: &'file FileDiff,
    spec: &HunkSpec,
) -> Result<Vec<&'file DiffHunk>, GitToolError> {
    match spec {
        HunkSpec::All => Ok(file.hunks.iter().collect()),
        HunkSpec::Indices { indices } => {
            if indices.is_empty() {
                return Err(GitToolError::PatchError {
                    message: format!("empty hunk index selection for `{}`", file.path),
                });
            }
            if file.is_binary {
                return Err(GitToolError::PatchError {
                    message: format!(
                        "cannot select individual hunks for binary file `{}`",
                        file.path
                    ),
                });
            }
            let unique: BTreeSet<usize> = indices.iter().copied().collect();
            let mut chosen = Vec::with_capacity(unique.len());
            for wanted in unique {
                if wanted == 0 || wanted > file.hunks.len() {
                    return Err(GitToolError::PatchError {
                        message: format!(
                            "hunk index {wanted} out of range 1..={} for `{}`",
                            file.hunks.len(),
                            file.path
                        ),
                    });
                }
                if let Some(hunk) = file.hunks.get(wanted.saturating_sub(1)) {
                    chosen.push(hunk);
                }
            }
            Ok(chosen)
        }
        HunkSpec::LineRange { start, end } => {
            if *start == 0 || *end < *start {
                return Err(GitToolError::PatchError {
                    message: format!(
                        "invalid line range {start}..={end} for `{}` (must be 1-based with start <= end)",
                        file.path
                    ),
                });
            }
            if file.is_binary {
                return Err(GitToolError::PatchError {
                    message: format!("cannot select line ranges for binary file `{}`", file.path),
                });
            }
            let chosen: Vec<&DiffHunk> = file
                .hunks
                .iter()
                .filter(|hunk| hunk.overlaps_new_line_range(*start, *end))
                .collect();
            if chosen.is_empty() {
                return Err(GitToolError::PatchError {
                    message: format!(
                        "no diff hunks overlap lines {start}..={end} in `{}`",
                        file.path
                    ),
                });
            }
            Ok(chosen)
        }
    }
}

/// Validate all [`HunkSelection`] entries against `diff`, returning every rejected selection.
pub fn validate_hunk_selections(
    diff: &ParsedDiff,
    selections: &[HunkSelection],
) -> Vec<HunkSelectionError> {
    let mut errors = Vec::new();
    for selection in selections {
        let Some(file) = diff.file(selection.path.as_str()) else {
            errors.push(HunkSelectionError {
                path: selection.path.as_str().to_owned(),
                reason: "file has no uncommitted diff".to_owned(),
            });
            continue;
        };
        if let Err(error) = select_file_hunks(file, &selection.hunks) {
            errors.push(HunkSelectionError {
                path: selection.path.as_str().to_owned(),
                reason: error.to_string(),
            });
        }
    }
    errors
}
