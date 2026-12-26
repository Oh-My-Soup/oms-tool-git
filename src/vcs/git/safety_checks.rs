//! Hostile `.git/config` preflight guards, verified linked-worktree `--git-dir` resolution,
//! and strict unified-patch safety validation for [`GitBackend`] (`R13`, `CS-34`, `CS-37`).

use std::{
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

use oms_platform_fs_safe::WorkspaceBoundary;
#[cfg(any(windows, test))]
use oms_platform_fs_safe::names::is_portable_name;
#[cfg(windows)]
use oms_platform_fs_safe::normalize_without_parent;
use oms_sdk::CancelSignal;

use super::{GitBackend, SAFE_GIT_READ_ARGS};
use crate::{
    diff::{
        MAX_PARSED_DIFF_BYTES, parse_hunk_header, parse_unified_diff, split_git_diff_header_paths,
        unquote_git_path,
    },
    error::GitToolError,
    process::{CommandRunner, CommandSpec, TokioCommandRunner},
    safety::SafeRepoPath,
};

/// Regex matching repo- or worktree-scoped Git config keys capable of code execution or working
/// tree redirection (`CS-34`).
///
/// `hook.<name>.command` runs without a file in the hooks directory since Git 2.54, so
/// `core.hooksPath` does not stop it. The `lfs` keys name programs that the user's own LFS filter
/// would start.
const UNSAFE_GIT_CONFIG_REGEX: &str = r"^(filter\.|merge\..+\.driver$|core\.worktree$|hook\..+\.command$|lfs\..+\.(path|clean|smudge)$)";

/// Maximum bytes read from a `.git` pointer file or linked-worktree `gitdir` back-pointer (`CS-37`).
const MAX_GITDIR_POINTER_BYTES: u64 = 4_096;

/// Marker line emitted by Git when a hunk line lacks a trailing newline.
const NO_NEWLINE_MARKER: &str = "\\ No newline at end of file";

impl GitBackend {
    /// Fail closed if the repository's local or worktree Git configuration defines executable
    /// `filter.*`, `merge.*.driver`, `hook.*.command`, or LFS programs, or overrides
    /// `core.worktree` to redirect Git operations outside the confined workspace boundary.
    pub(super) async fn ensure_no_unsafe_repo_config(
        &self,
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        let mut args = Vec::with_capacity(SAFE_GIT_READ_ARGS.len().saturating_add(7));
        for setting in SAFE_GIT_READ_ARGS {
            args.push((*setting).to_owned());
        }
        args.extend([
            "config".to_owned(),
            "--includes".to_owned(),
            "--show-scope".to_owned(),
            "--null".to_owned(),
            "--name-only".to_owned(),
            "--get-regexp".to_owned(),
            UNSAFE_GIT_CONFIG_REGEX.to_owned(),
        ]);

        let spec = CommandSpec::new("git", self.boundary.as_path().to_path_buf(), args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(self.config.max_capture_bytes);
        let output = TokioCommandRunner.run(spec, cancel).await?;

        match output.exit_code {
            1 => Ok(()),
            0 => check_unsafe_config_matches(&output.stdout),
            other => {
                let lowered = output.stderr.to_ascii_lowercase();
                if lowered.contains("not in a git directory")
                    && !self.boundary.as_path().join(".git").exists()
                {
                    return Ok(());
                }
                Err(GitToolError::command_failed(
                    "git",
                    other,
                    &output.stdout,
                    &output.stderr,
                ))
            }
        }
    }

    /// Resolve and verify the `--git-dir` reported by Git for isolated temporary-index commits.
    ///
    /// - For normal repositories, `--git-dir` must resolve to a real non-symlink directory inside
    ///   [`WorkspaceBoundary`].
    /// - For linked Git worktrees (where `.git` is a regular non-symlink pointer file referencing
    ///   `<primary>/.git/worktrees/<name>`), verifies both forward (`<worktree>/.git` ->
    ///   `<git_dir>`) and reverse (`<git_dir>/gitdir` -> `<worktree>/.git`) ownership along with
    ///   `<git_dir>/commondir` before allowing a temporary index inside `<git_dir>`.
    pub(super) fn resolve_verified_git_dir(
        &self,
        raw_git_dir: &str,
    ) -> Result<PathBuf, GitToolError> {
        let git_dir_candidate = if Path::new(raw_git_dir).is_absolute() {
            PathBuf::from(raw_git_dir)
        } else {
            self.boundary.as_path().join(raw_git_dir)
        };

        if let Ok(contained_git_dir) = self.boundary.resolve(&git_dir_candidate) {
            let meta = fs::symlink_metadata(&contained_git_dir.absolute)
                .map_err(|error| GitToolError::io("inspecting git directory", &error))?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(GitToolError::workspace_escape(
                    "resolved git directory is not a real directory inside workspace boundary",
                ));
            }
            return Ok(strip_windows_verbatim_prefix(&contained_git_dir.absolute));
        }

        verify_linked_worktree_git_dir(self.boundary.as_path(), &git_dir_candidate)
    }

    /// Strictly validate a unified Git patch BEFORE piping it to `git apply --cached` (`R13`).
    ///
    /// Rejects NUL bytes, leading non-git-diff headers, binary patches, non-regular file modes
    /// (including `120000` symlinks and `160000` gitlinks), existing symlink targets, `.git`/`.jj`
    /// or `..` paths, and smuggled inter-hunk or trailing patch headers.
    pub(super) fn validate_unified_patch_safety(
        &self,
        patch_text: &str,
    ) -> Result<(), GitToolError> {
        if patch_text.len() > MAX_PARSED_DIFF_BYTES {
            return Err(GitToolError::LimitExceeded {
                resource: "diff_bytes",
                actual: patch_text.len(),
                limit: MAX_PARSED_DIFF_BYTES,
            });
        }
        if patch_text.bytes().any(|byte| byte == 0) {
            return Err(GitToolError::PatchError {
                message: "patch must not contain NUL bytes".to_owned(),
            });
        }
        let trimmed_start = patch_text.trim_start();
        if trimmed_start.is_empty() {
            return Ok(());
        }
        if !trimmed_start.starts_with("diff --git ") {
            return Err(GitToolError::PatchError {
                message: "patch must begin with a `diff --git` file header".to_owned(),
            });
        }

        let parsed = parse_unified_diff(patch_text)?;
        if parsed.files.is_empty() {
            return Err(GitToolError::PatchError {
                message: "patch contains no file diff sections".to_owned(),
            });
        }

        for file in &parsed.files {
            if file.is_binary {
                return Err(GitToolError::PatchError {
                    message: format!(
                        "binary unified patch for `{}` is not permitted in text patch staging; stage whole file via paths",
                        file.path
                    ),
                });
            }
            validate_patch_path(&self.boundary, &file.path)?;
            if let Some(old_path) = &file.old_path {
                validate_patch_path(&self.boundary, old_path)?;
            }
            validate_file_section_lines(&self.boundary, &file.raw)?;
        }

        Ok(())
    }
}

fn check_unsafe_config_matches(stdout: &str) -> Result<(), GitToolError> {
    let trimmed = stdout.strip_suffix('\0').unwrap_or(stdout);
    let mut fields = trimmed.split('\0');
    while let Some(scope) = fields.next() {
        if scope.is_empty() {
            break;
        }
        let key_name = fields.next().unwrap_or("<unknown>");
        if !matches!(scope, "global" | "system" | "command") {
            return Err(GitToolError::unsafe_input(
                "git.config",
                format!(
                    "repository defines unsafe `{key_name}` in `{scope}` config scope; \
                     repo-defined filters, merge drivers, hooks, LFS programs, and core.worktree overrides are blocked"
                ),
            ));
        }
    }
    Ok(())
}

fn verify_linked_worktree_git_dir(
    workspace_root: &Path,
    git_dir_candidate: &Path,
) -> Result<PathBuf, GitToolError> {
    let dot_git = workspace_root.join(".git");
    let dot_git_meta = fs::symlink_metadata(&dot_git).map_err(|_| {
        GitToolError::workspace_escape(
            "resolved git directory lies outside workspace boundary without a linked worktree `.git` file",
        )
    })?;
    if dot_git_meta.file_type().is_symlink() || !dot_git_meta.is_file() {
        return Err(GitToolError::workspace_escape(
            "resolved git directory lies outside workspace boundary and `.git` is not a regular pointer file",
        ));
    }

    let raw_pointer = read_bounded_utf8_file(&dot_git, "reading `.git` worktree pointer")?;
    let pointer_target = raw_pointer
        .trim()
        .strip_prefix("gitdir:")
        .map(str::trim)
        .filter(|target| !target.is_empty())
        .ok_or_else(|| {
            GitToolError::workspace_escape(
                "linked worktree `.git` pointer file is malformed (missing `gitdir:`)",
            )
        })?;

    let resolved_pointer = if Path::new(pointer_target).is_absolute() {
        PathBuf::from(pointer_target)
    } else {
        workspace_root.join(pointer_target)
    };
    let pointer_meta = fs::symlink_metadata(&resolved_pointer).map_err(|_| {
        GitToolError::workspace_escape("linked worktree gitdir target does not exist")
    })?;
    if pointer_meta.file_type().is_symlink() || !pointer_meta.is_dir() {
        return Err(GitToolError::workspace_escape(
            "linked worktree gitdir target must be a real non-symlink directory",
        ));
    }

    let canonical_pointer = fs::canonicalize(&resolved_pointer)
        .map_err(|error| GitToolError::io("canonicalizing linked worktree gitdir", &error))?;
    let canonical_candidate = fs::canonicalize(git_dir_candidate)
        .map_err(|error| GitToolError::io("canonicalizing reported git directory", &error))?;
    if canonical_candidate != canonical_pointer {
        return Err(GitToolError::workspace_escape(
            "reported `--git-dir` does not match workspace `.git` linked worktree pointer",
        ));
    }

    let commondir_path = canonical_pointer.join("commondir");
    let commondir_meta = fs::symlink_metadata(&commondir_path).map_err(|_| {
        GitToolError::workspace_escape(
            "linked worktree admin directory is missing `commondir` metadata",
        )
    })?;
    if commondir_meta.file_type().is_symlink() || !commondir_meta.is_file() {
        return Err(GitToolError::workspace_escape(
            "linked worktree `commondir` entry must be a regular file",
        ));
    }

    let back_pointer_path = canonical_pointer.join("gitdir");
    let back_meta = fs::symlink_metadata(&back_pointer_path).map_err(|_| {
        GitToolError::workspace_escape(
            "linked worktree admin directory is missing `gitdir` back-pointer",
        )
    })?;
    if back_meta.file_type().is_symlink() || !back_meta.is_file() {
        return Err(GitToolError::workspace_escape(
            "linked worktree `gitdir` back-pointer must be a regular file",
        ));
    }

    let back_raw = read_bounded_utf8_file(&back_pointer_path, "reading worktree back-pointer")?;
    let back_trimmed = back_raw.trim();
    if back_trimmed.is_empty() {
        return Err(GitToolError::workspace_escape(
            "linked worktree `gitdir` back-pointer is empty",
        ));
    }
    let back_resolved = if Path::new(back_trimmed).is_absolute() {
        PathBuf::from(back_trimmed)
    } else {
        canonical_pointer.join(back_trimmed)
    };
    let canonical_back = fs::canonicalize(&back_resolved)
        .map_err(|_| GitToolError::workspace_escape("worktree back-pointer target missing"))?;
    let canonical_dot_git = fs::canonicalize(&dot_git)
        .map_err(|error| GitToolError::io("canonicalizing `.git` pointer", &error))?;
    if canonical_back != canonical_dot_git {
        return Err(GitToolError::workspace_escape(
            "linked worktree admin directory does not point back to this workspace",
        ));
    }

    Ok(strip_windows_verbatim_prefix(&canonical_pointer))
}

fn read_bounded_utf8_file(path: &Path, context: &'static str) -> Result<String, GitToolError> {
    let file = File::open(path).map_err(|error| GitToolError::io(context, &error))?;
    let mut bytes = Vec::new();
    let mut limited = file.take(MAX_GITDIR_POINTER_BYTES.saturating_add(1));
    limited
        .read_to_end(&mut bytes)
        .map_err(|error| GitToolError::io(context, &error))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_GITDIR_POINTER_BYTES {
        return Err(GitToolError::workspace_escape(
            "gitdir pointer file exceeds maximum allowed size",
        ));
    }
    String::from_utf8(bytes)
        .map_err(|_| GitToolError::workspace_escape("gitdir pointer file is not valid UTF-8"))
}

fn validate_patch_path(boundary: &WorkspaceBoundary, raw_path: &str) -> Result<(), GitToolError> {
    let safe_path = SafeRepoPath::parse(raw_path)?;
    let contained = boundary.resolve(Path::new(safe_path.as_str()))?;
    if let Ok(meta) = fs::symlink_metadata(&contained.absolute) {
        if meta.file_type().is_symlink() {
            return Err(GitToolError::PatchError {
                message: format!(
                    "patch target `{}` is a symlink; symlink mutations are forbidden",
                    safe_path.as_str()
                ),
            });
        }
    }
    Ok(())
}

fn is_allowed_regular_mode(mode: &str) -> bool {
    matches!(mode.trim(), "100644" | "100755")
}

fn validate_header_marker_path(
    boundary: &WorkspaceBoundary,
    marker_rest: &str,
    expected_prefix: &str,
) -> Result<(), GitToolError> {
    let path_part = marker_rest.split('\t').next().unwrap_or(marker_rest).trim();
    if path_part == "/dev/null" {
        return Ok(());
    }
    let decoded = unquote_git_path(path_part)?;
    let stripped =
        decoded
            .strip_prefix(expected_prefix)
            .ok_or_else(|| GitToolError::PatchError {
                message: format!(
                    "patch marker path `{decoded}` must use standard `{expected_prefix}` prefix"
                ),
            })?;
    validate_patch_path(boundary, stripped)
}

fn validate_file_section_lines(
    boundary: &WorkspaceBoundary,
    section: &str,
) -> Result<(), GitToolError> {
    let mut in_hunks = false;
    let mut rem_old: usize = 0;
    let mut rem_new: usize = 0;
    let mut saw_hunk_content = false;

    for raw_line in section.split_inclusive('\n') {
        let line = raw_line.trim_end_matches(['\r', '\n']);

        if !in_hunks {
            if line.starts_with("@@ ") {
                let (_, old_count, _, new_count, _) = parse_hunk_header(line)?;
                in_hunks = true;
                rem_old = old_count;
                rem_new = new_count;
                saw_hunk_content = false;
                continue;
            }
            validate_file_header_line(boundary, line)?;
            continue;
        }

        if rem_old == 0 && rem_new == 0 {
            if line == NO_NEWLINE_MARKER && saw_hunk_content {
                continue;
            }
            if line.starts_with("@@ ") {
                let (_, old_count, _, new_count, _) = parse_hunk_header(line)?;
                rem_old = old_count;
                rem_new = new_count;
                saw_hunk_content = false;
                continue;
            }
            return Err(GitToolError::PatchError {
                message: "unexpected non-hunk line after completed hunk in unified patch"
                    .to_owned(),
            });
        }

        if line == NO_NEWLINE_MARKER {
            if !saw_hunk_content {
                return Err(GitToolError::PatchError {
                    message: "unexpected no-newline marker before hunk content".to_owned(),
                });
            }
            continue;
        }
        if line.starts_with(' ') || line.is_empty() {
            rem_old = rem_old
                .checked_sub(1)
                .ok_or_else(|| GitToolError::PatchError {
                    message: "hunk context line exceeds declared old line count".to_owned(),
                })?;
            rem_new = rem_new
                .checked_sub(1)
                .ok_or_else(|| GitToolError::PatchError {
                    message: "hunk context line exceeds declared new line count".to_owned(),
                })?;
            saw_hunk_content = true;
        } else if line.starts_with('-') {
            rem_old = rem_old
                .checked_sub(1)
                .ok_or_else(|| GitToolError::PatchError {
                    message: "hunk deletion line exceeds declared old line count".to_owned(),
                })?;
            saw_hunk_content = true;
        } else if line.starts_with('+') {
            rem_new = rem_new
                .checked_sub(1)
                .ok_or_else(|| GitToolError::PatchError {
                    message: "hunk addition line exceeds declared new line count".to_owned(),
                })?;
            saw_hunk_content = true;
        } else {
            return Err(GitToolError::PatchError {
                message: "unexpected line inside unified patch hunk".to_owned(),
            });
        }
    }

    if in_hunks && (rem_old != 0 || rem_new != 0) {
        return Err(GitToolError::PatchError {
            message: "truncated hunk in unified patch: line counts do not match header".to_owned(),
        });
    }

    Ok(())
}

fn validate_file_header_line(boundary: &WorkspaceBoundary, line: &str) -> Result<(), GitToolError> {
    if let Some(rest) = line.strip_prefix("diff --git ") {
        let (old_path, new_path) = split_git_diff_header_paths(rest)?;
        validate_patch_path(boundary, &old_path)?;
        validate_patch_path(boundary, &new_path)?;
        return Ok(());
    }
    if let Some(mode) = line
        .strip_prefix("new file mode ")
        .or_else(|| line.strip_prefix("deleted file mode "))
        .or_else(|| line.strip_prefix("old mode "))
        .or_else(|| line.strip_prefix("new mode "))
    {
        if !is_allowed_regular_mode(mode) {
            return Err(GitToolError::PatchError {
                message: format!(
                    "disallowed file mode `{}` in patch (only regular modes 100644/100755 permitted)",
                    mode.trim()
                ),
            });
        }
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix("index ") {
        let mut parts = rest.split_whitespace();
        let _oids = parts.next();
        if let Some(mode) = parts.next() {
            if !is_allowed_regular_mode(mode) {
                return Err(GitToolError::PatchError {
                    message: format!(
                        "disallowed index file mode `{mode}` in patch (only 100644/100755 permitted)"
                    ),
                });
            }
        }
        if parts.next().is_some() {
            return Err(GitToolError::PatchError {
                message: "malformed `index` header line in unified patch".to_owned(),
            });
        }
        return Ok(());
    }
    if let Some(path_raw) = line
        .strip_prefix("rename from ")
        .or_else(|| line.strip_prefix("rename to "))
        .or_else(|| line.strip_prefix("copy from "))
        .or_else(|| line.strip_prefix("copy to "))
    {
        let decoded = unquote_git_path(path_raw)?;
        validate_patch_path(boundary, &decoded)?;
        return Ok(());
    }
    if let Some(pct) = line
        .strip_prefix("similarity index ")
        .or_else(|| line.strip_prefix("dissimilarity index "))
    {
        let digits = pct.strip_suffix('%').unwrap_or("");
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(GitToolError::PatchError {
                message: "malformed similarity/dissimilarity header in patch".to_owned(),
            });
        }
        return Ok(());
    }
    if let Some(marker) = line.strip_prefix("--- ") {
        return validate_header_marker_path(boundary, marker, "a/");
    }
    if let Some(marker) = line.strip_prefix("+++ ") {
        return validate_header_marker_path(boundary, marker, "b/");
    }

    Err(GitToolError::PatchError {
        message: "unsupported or unsafe header line in unified patch".to_owned(),
    })
}

/// Remove a Windows `\\?\` verbatim prefix when the plain path has identical semantics, so
/// external `git.exe` (MSYS2/MinGW) can open temporary `GIT_INDEX_FILE` lockfiles inside
/// verified linked-worktree admin directories (`CS-46`).
fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(text) = path.to_str() {
            return PathBuf::from(strip_windows_verbatim_prefix_str(text));
        }
        if let Ok(normalized) = normalize_without_parent(path) {
            return normalized;
        }
        path.to_path_buf()
    }
    #[cfg(not(windows))]
    {
        path.to_path_buf()
    }
}

#[cfg(any(windows, test))]
fn strip_windows_verbatim_prefix_str(raw: &str) -> String {
    let Some(rest) = raw.strip_prefix(r"\\?\") else {
        return raw.to_owned();
    };
    let (plain_prefix, tail) = if let Some(unc_rest) = rest
        .strip_prefix("UNC\\")
        .or_else(|| rest.strip_prefix("unc\\"))
    {
        let mut parts = unc_rest.splitn(3, '\\');
        let (Some(server), Some(share)) = (parts.next(), parts.next()) else {
            return raw.to_owned();
        };
        if !is_portable_name(server) || !is_portable_name(share) {
            return raw.to_owned();
        }
        let tail = parts.next().unwrap_or("");
        (format!(r"\\{server}\{share}\"), tail)
    } else {
        let mut chars = rest.chars();
        let Some(drive) = chars.next().filter(char::is_ascii_alphabetic) else {
            return raw.to_owned();
        };
        let Some(tail) = chars.as_str().strip_prefix(":\\") else {
            return raw.to_owned();
        };
        (format!("{drive}:\\"), tail)
    };

    if !tail.is_empty()
        && tail
            .split('\\')
            .any(|segment| !segment.is_empty() && !is_portable_name(segment))
    {
        return raw.to_owned();
    }

    format!("{plain_prefix}{tail}")
}

#[cfg(test)]
mod tests {
    use super::strip_windows_verbatim_prefix_str;

    #[test]
    fn windows_verbatim_prefix_stripping_normalizes_drive_and_unc_paths_while_preserving_special_names()
     {
        for (input, expected) in [
            (r"\\?\C:\", r"C:\"),
            (
                r"\\?\C:\Users\runneradmin\AppData\Local\Temp\.tmpFeYQZj\.git\worktrees\linked-wt",
                r"C:\Users\runneradmin\AppData\Local\Temp\.tmpFeYQZj\.git\worktrees\linked-wt",
            ),
            (
                r"\\?\UNC\server\share\repo\.git\worktrees\wt",
                r"\\server\share\repo\.git\worktrees\wt",
            ),
            (r"C:\work\repo", r"C:\work\repo"),
            (
                r"/tmp/repo/.git/worktrees/wt",
                r"/tmp/repo/.git/worktrees/wt",
            ),
        ] {
            assert_eq!(strip_windows_verbatim_prefix_str(input), expected);
        }

        for preserved in [
            r"\\?\C:\work\nul",
            r"\\?\C:\work\Com1.txt",
            r"\\?\C:\work\dir.",
            r"\\?\C:\work \file",
            r"\\?\C:\work\..\escape",
            r"\\?\Volume{0a1b}\file",
        ] {
            assert_eq!(strip_windows_verbatim_prefix_str(preserved), preserved);
        }
    }
}
