//! Selective unified patch slicing, bounded pure-Rust LCS line diffing, and whole-snapshot
//! unified patch generation (`format_text_patch`).

use std::collections::{BTreeMap, BTreeSet};

use super::{HunkSelection, HunkSpec, NO_NEWLINE_MARKER, ParsedDiff, select_file_hunks};
use crate::{error::GitToolError, safety::SafeRepoPath};

/// Maximum DP cell product (`old_lines * new_lines`) for exact LCS diffing before falling back
/// to a single bounded replacement block (`CS-37`).
pub const MAX_LCS_CELL_BUDGET: usize = 500_000;

/// Default context lines around changes when generating unified patches.
pub const DEFAULT_PATCH_CONTEXT_LINES: usize = 3;

const NO_EOL_SENTINEL: &str = "\0no-eol";

/// Output of building a selective patch against a baseline diff while accounting for hunks
/// already committed in earlier steps of a multi-commit sequence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SelectivePatchPlan {
    /// Unified text patch adjusted to apply cleanly after `already_committed` hunks.
    pub(crate) patch: String,
    /// Whole binary file paths selected with `HunkSpec::All` (must be staged via `git add`).
    pub(crate) binary_whole_paths: Vec<SafeRepoPath>,
    /// Resolved 1-based hunk indices selected per canonical file path.
    pub(crate) selected_indices_by_file: BTreeMap<String, BTreeSet<usize>>,
}

/// Build an exact unified Git patch containing ONLY the selected files and hunks.
///
/// Recalculates each selected hunk's `+new_start,new_count` header based on the cumulative
/// line delta of previously selected hunks in the same file, so `git apply --cached` applies
/// cleanly with zero fuzz even when earlier hunks in the file are omitted.
pub fn build_selective_patch(
    diff: &ParsedDiff,
    selections: &[HunkSelection],
) -> Result<String, GitToolError> {
    let empty_committed = BTreeMap::new();
    let plan = build_selective_patch_with_applied(diff, selections, &empty_committed, false)?;
    Ok(plan.patch)
}

/// Build an exact unified Git patch from `diff` for `selections`, shifting each selected hunk's
/// `-old_start` by the cumulative delta of earlier hunks of the same file that were ALREADY
/// committed in `already_committed`, and shifting `+new_start` by the cumulative delta of earlier
/// hunks selected in THIS commit.
///
/// When `exclude_binary_stubs` is `true`, binary files selected with `HunkSpec::All` are emitted
/// only in [`SelectivePatchPlan::binary_whole_paths`] (not as unapplicable text diff stubs in
/// [`SelectivePatchPlan::patch`]).
pub(crate) fn build_selective_patch_with_applied(
    diff: &ParsedDiff,
    selections: &[HunkSelection],
    already_committed: &BTreeMap<String, BTreeSet<usize>>,
    exclude_binary_stubs: bool,
) -> Result<SelectivePatchPlan, GitToolError> {
    if selections.is_empty() {
        return Err(GitToolError::PatchError {
            message: "at least one hunk selection is required".to_owned(),
        });
    }

    let mut grouped: BTreeMap<&str, (SafeRepoPath, bool, BTreeSet<usize>)> = BTreeMap::new();
    for selection in selections {
        let path_str = selection.path.as_str();
        let file = diff
            .file(path_str)
            .ok_or_else(|| GitToolError::PatchError {
                message: format!("no diff found for `{path_str}`"),
            })?;
        let entry = grouped
            .entry(file.path.as_str())
            .or_insert_with(|| (selection.path.clone(), false, BTreeSet::new()));
        if matches!(selection.hunks, HunkSpec::All) {
            entry.1 = true;
            for hunk in &file.hunks {
                entry.2.insert(hunk.index);
            }
        } else {
            let chosen = select_file_hunks(file, &selection.hunks)?;
            for hunk in chosen {
                entry.2.insert(hunk.index);
            }
        }
    }

    let mut parts = Vec::with_capacity(grouped.len());
    let mut binary_whole_paths = Vec::new();
    let mut selected_indices_by_file = BTreeMap::new();

    for (path_str, (safe_path, select_all, chosen_indices)) in grouped {
        let file = diff
            .file(path_str)
            .ok_or_else(|| GitToolError::PatchError {
                message: format!("missing parsed file `{path_str}`"),
            })?;
        let committed_for_file = already_committed.get(path_str);

        if file.is_binary {
            if !select_all {
                return Err(GitToolError::PatchError {
                    message: format!("cannot partially select hunks of binary file `{path_str}`"),
                });
            }
            binary_whole_paths.push(safe_path);
            if !exclude_binary_stubs {
                parts.push(file.raw.clone());
            }
            continue;
        }

        let has_prior_committed = committed_for_file.is_some_and(|set| !set.is_empty());
        if !has_prior_committed
            && (select_all || (!file.hunks.is_empty() && chosen_indices.len() == file.hunks.len()))
        {
            selected_indices_by_file.insert(file.path.clone(), chosen_indices);
            parts.push(file.raw.clone());
            continue;
        }

        if file.hunks.is_empty() {
            parts.push(file.raw.clone());
            continue;
        }

        let mut rendered = file.header.clone();
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        let mut prior_committed_delta: isize = 0;
        let mut prior_selected_delta: isize = 0;
        for hunk in &file.hunks {
            let new_count_signed =
                isize::try_from(hunk.new_count).map_err(|_| GitToolError::ArithmeticOverflow {
                    context: "hunk new_count",
                })?;
            let old_count_signed =
                isize::try_from(hunk.old_count).map_err(|_| GitToolError::ArithmeticOverflow {
                    context: "hunk old_count",
                })?;
            let hunk_delta = new_count_signed.checked_sub(old_count_signed).ok_or(
                GitToolError::ArithmeticOverflow {
                    context: "hunk line delta",
                },
            )?;

            if committed_for_file.is_some_and(|set| set.contains(&hunk.index)) {
                prior_committed_delta = prior_committed_delta.checked_add(hunk_delta).ok_or(
                    GitToolError::ArithmeticOverflow {
                        context: "cumulative committed hunk delta",
                    },
                )?;
                continue;
            }
            if !chosen_indices.contains(&hunk.index) {
                continue;
            }

            let adjusted_old_start =
                compute_adjusted_old_start(hunk.old_start, hunk.old_count, prior_committed_delta)?;
            let adjusted_new_start = compute_adjusted_new_start(
                adjusted_old_start,
                hunk.old_count,
                hunk.new_count,
                prior_selected_delta,
            )?;
            rendered.push_str("@@ -");
            rendered.push_str(&format_hunk_range(adjusted_old_start, hunk.old_count));
            rendered.push_str(" +");
            rendered.push_str(&format_hunk_range(adjusted_new_start, hunk.new_count));
            rendered.push_str(" @@");
            if !hunk.section_heading.is_empty() {
                rendered.push(' ');
                rendered.push_str(&hunk.section_heading);
            }
            rendered.push('\n');
            rendered.push_str(&hunk.body);
            if !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            prior_selected_delta = prior_selected_delta.checked_add(hunk_delta).ok_or(
                GitToolError::ArithmeticOverflow {
                    context: "cumulative hunk delta",
                },
            )?;
        }
        selected_indices_by_file.insert(file.path.clone(), chosen_indices);
        parts.push(rendered);
    }

    Ok(SelectivePatchPlan {
        patch: join_patches(&parts),
        binary_whole_paths,
        selected_indices_by_file,
    })
}

fn compute_adjusted_old_start(
    old_start: usize,
    old_count: usize,
    prior_committed_delta: isize,
) -> Result<usize, GitToolError> {
    if old_count == 0 && old_start == 0 {
        return Ok(0);
    }
    let old_start_signed =
        isize::try_from(old_start).map_err(|_| GitToolError::ArithmeticOverflow {
            context: "hunk old_start",
        })?;
    let shifted = old_start_signed.checked_add(prior_committed_delta).ok_or(
        GitToolError::ArithmeticOverflow {
            context: "shifted old_start",
        },
    )?;
    usize::try_from(shifted.max(0)).map_err(|_| GitToolError::ArithmeticOverflow {
        context: "non-negative old_start",
    })
}

fn compute_adjusted_new_start(
    old_start: usize,
    old_count: usize,
    new_count: usize,
    cumulative_delta: isize,
) -> Result<usize, GitToolError> {
    let old_start_signed =
        isize::try_from(old_start).map_err(|_| GitToolError::ArithmeticOverflow {
            context: "hunk old_start",
        })?;
    let base = if old_count == 0 && new_count > 0 {
        old_start_signed
            .checked_add(1)
            .ok_or(GitToolError::ArithmeticOverflow {
                context: "pure insertion start",
            })?
    } else if new_count == 0 && old_count > 0 {
        old_start_signed.saturating_sub(1)
    } else {
        old_start_signed
    };
    let shifted = base
        .checked_add(cumulative_delta)
        .ok_or(GitToolError::ArithmeticOverflow {
            context: "shifted new_start",
        })?;
    usize::try_from(shifted.max(0)).map_err(|_| GitToolError::ArithmeticOverflow {
        context: "non-negative new_start",
    })
}

fn format_hunk_range(start: usize, count: usize) -> String {
    format!("{start},{count}")
}

/// Concatenate multiple patch sections verbatim, ensuring each ends with a newline.
pub fn join_patches(parts: &[String]) -> String {
    let mut joined = String::new();
    for part in parts {
        if part.is_empty() {
            continue;
        }
        joined.push_str(part);
        if !part.ends_with('\n') {
            joined.push('\n');
        }
    }
    joined
}

/// A single changed region between two line sequences: `old[old_start..old_end]` became
/// `new[new_start..new_end]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiffRegion {
    /// Start index in the old slice (inclusive).
    pub old_start: usize,
    /// End index in the old slice (exclusive).
    pub old_end: usize,
    /// Start index in the new slice (inclusive).
    pub new_start: usize,
    /// End index in the new slice (exclusive).
    pub new_end: usize,
}

/// Compute ordered changed line regions between `old_lines` and `new_lines` using bounded
/// pure-Rust LCS alignment (`CS-37`).
pub fn compute_changed_regions(old_lines: &[String], new_lines: &[String]) -> Vec<DiffRegion> {
    let shorter = old_lines.len().min(new_lines.len());
    let mut prefix = 0usize;
    while prefix < shorter
        && old_lines.get(prefix).map(String::as_str) == new_lines.get(prefix).map(String::as_str)
    {
        prefix = prefix.saturating_add(1);
    }
    if prefix == old_lines.len() && prefix == new_lines.len() {
        return Vec::new();
    }
    if prefix == shorter {
        return vec![DiffRegion {
            old_start: prefix,
            old_end: old_lines.len(),
            new_start: prefix,
            new_end: new_lines.len(),
        }];
    }

    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix
        && new_end > prefix
        && old_lines.get(old_end.saturating_sub(1)).map(String::as_str)
            == new_lines.get(new_end.saturating_sub(1)).map(String::as_str)
    {
        old_end = old_end.saturating_sub(1);
        new_end = new_end.saturating_sub(1);
    }

    let old_mid = old_lines.get(prefix..old_end).unwrap_or_default();
    let new_mid = new_lines.get(prefix..new_end).unwrap_or_default();
    if old_mid.is_empty() || new_mid.is_empty() {
        return vec![DiffRegion {
            old_start: prefix,
            old_end,
            new_start: prefix,
            new_end,
        }];
    }

    let cell_product = old_mid.len().saturating_mul(new_mid.len());
    if cell_product > MAX_LCS_CELL_BUDGET {
        return vec![DiffRegion {
            old_start: prefix,
            old_end,
            new_start: prefix,
            new_end,
        }];
    }

    let rows = old_mid.len().saturating_add(1);
    let cols = new_mid.len().saturating_add(1);
    let mut table = vec![0u32; rows.saturating_mul(cols)];

    for row_idx in (0..old_mid.len()).rev() {
        let old_text = old_mid.get(row_idx).map(String::as_str);
        for col_idx in (0..new_mid.len()).rev() {
            let new_text = new_mid.get(col_idx).map(String::as_str);
            let cell_val = if old_text == new_text {
                let diag = table
                    .get(
                        row_idx
                            .saturating_add(1)
                            .saturating_mul(cols)
                            .saturating_add(col_idx.saturating_add(1)),
                    )
                    .copied()
                    .unwrap_or(0);
                diag.saturating_add(1)
            } else {
                let down = table
                    .get(
                        row_idx
                            .saturating_add(1)
                            .saturating_mul(cols)
                            .saturating_add(col_idx),
                    )
                    .copied()
                    .unwrap_or(0);
                let right = table
                    .get(
                        row_idx
                            .saturating_mul(cols)
                            .saturating_add(col_idx.saturating_add(1)),
                    )
                    .copied()
                    .unwrap_or(0);
                down.max(right)
            };
            let target = row_idx.saturating_mul(cols).saturating_add(col_idx);
            if let Some(slot) = table.get_mut(target) {
                *slot = cell_val;
            }
        }
    }

    let mut regions = Vec::new();
    let mut row_idx = 0usize;
    let mut col_idx = 0usize;
    let mut active: Option<DiffRegion> = None;

    while row_idx < old_mid.len() || col_idx < new_mid.len() {
        if row_idx < old_mid.len()
            && col_idx < new_mid.len()
            && old_mid.get(row_idx).map(String::as_str) == new_mid.get(col_idx).map(String::as_str)
        {
            if let Some(region) = active.take() {
                regions.push(region);
            }
            row_idx = row_idx.saturating_add(1);
            col_idx = col_idx.saturating_add(1);
            continue;
        }

        let current = active.get_or_insert(DiffRegion {
            old_start: prefix.saturating_add(row_idx),
            old_end: prefix.saturating_add(row_idx),
            new_start: prefix.saturating_add(col_idx),
            new_end: prefix.saturating_add(col_idx),
        });

        let down = if row_idx < old_mid.len() {
            table
                .get(
                    row_idx
                        .saturating_add(1)
                        .saturating_mul(cols)
                        .saturating_add(col_idx),
                )
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        let right = if col_idx < new_mid.len() {
            table
                .get(
                    row_idx
                        .saturating_mul(cols)
                        .saturating_add(col_idx.saturating_add(1)),
                )
                .copied()
                .unwrap_or(0)
        } else {
            0
        };

        if row_idx < old_mid.len() && (col_idx >= new_mid.len() || down >= right) {
            row_idx = row_idx.saturating_add(1);
            current.old_end = prefix.saturating_add(row_idx);
        } else {
            col_idx = col_idx.saturating_add(1);
            current.new_end = prefix.saturating_add(col_idx);
        }
    }
    if let Some(region) = active {
        regions.push(region);
    }

    regions
}

fn split_patch_lines(text: Option<&str>) -> Vec<String> {
    let Some(content) = text else {
        return Vec::new();
    };
    if content.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<String> = content.split('\n').map(ToOwned::to_owned).collect();
    if lines.last().is_some_and(String::is_empty) {
        let _ = lines.pop();
    } else if let Some(last_line) = lines.last_mut() {
        last_line.push_str(NO_EOL_SENTINEL);
    }
    lines
}

fn push_rendered_line(output: &mut String, prefix: char, encoded: &str) {
    output.push(prefix);
    if let Some(stripped) = encoded.strip_suffix(NO_EOL_SENTINEL) {
        output.push_str(stripped);
        output.push('\n');
        output.push_str(NO_NEWLINE_MARKER);
        output.push('\n');
    } else {
        output.push_str(encoded);
        output.push('\n');
    }
}

fn encode_git_diff_path(path_with_prefix: &str) -> String {
    let needs_quotes = path_with_prefix
        .bytes()
        .any(|byte| !(0x20..0x7F).contains(&byte) || matches!(byte, b'"' | b'\\' | b'\t'));
    if !needs_quotes {
        return path_with_prefix.to_owned();
    }
    let mut quoted = String::with_capacity(path_with_prefix.len().saturating_add(4));
    quoted.push('"');
    for byte in path_with_prefix.bytes() {
        match byte {
            b'\\' => quoted.push_str("\\\\"),
            b'"' => quoted.push_str("\\\""),
            b'\t' => quoted.push_str("\\t"),
            b'\n' => quoted.push_str("\\n"),
            b'\r' => quoted.push_str("\\r"),
            other if (0x20..0x7F).contains(&other) => quoted.push(char::from(other)),
            other => {
                quoted.push('\\');
                quoted.push(char::from(b'0' + (other >> 6)));
                quoted.push(char::from(b'0' + ((other >> 3) & 7)));
                quoted.push(char::from(b'0' + (other & 7)));
            }
        }
    }
    quoted.push('"');
    quoted
}

fn format_zero_based_hunk_range(start_zero_based: usize, count: usize) -> String {
    let display_start = if count == 0 {
        start_zero_based
    } else {
        start_zero_based.saturating_add(1)
    };
    format!("{display_start},{count}")
}

/// Synthesize a valid Git unified patch transforming `before` into `after` at `path`.
///
/// Returns an empty string when `before == after`.
pub fn format_text_patch(path: &SafeRepoPath, before: Option<&str>, after: Option<&str>) -> String {
    if before == after {
        return String::new();
    }
    let old_lines = split_patch_lines(before);
    let new_lines = split_patch_lines(after);
    let old_header_path = encode_git_diff_path(&format!("a/{}", path.as_str()));
    let new_header_path = encode_git_diff_path(&format!("b/{}", path.as_str()));

    let mut output = format!("diff --git {old_header_path} {new_header_path}\n");
    if before.is_none() && after.is_some() {
        output.push_str("new file mode 100644\n");
    } else if before.is_some() && after.is_none() {
        output.push_str("deleted file mode 100644\n");
    }

    let regions = compute_changed_regions(&old_lines, &new_lines);
    if regions.is_empty() {
        return output;
    }

    output.push_str("--- ");
    output.push_str(if before.is_none() {
        "/dev/null"
    } else {
        &old_header_path
    });
    output.push('\n');
    output.push_str("+++ ");
    output.push_str(if after.is_none() {
        "/dev/null"
    } else {
        &new_header_path
    });
    output.push('\n');

    let context = DEFAULT_PATCH_CONTEXT_LINES;
    let merge_gap = context.saturating_mul(2);
    let mut group_first = 0usize;

    while let Some(first_region) = regions.get(group_first).copied() {
        let mut group_last = group_first;
        while let (Some(current), Some(next_region)) = (
            regions.get(group_last).copied(),
            regions.get(group_last.saturating_add(1)).copied(),
        ) {
            if next_region.old_start.saturating_sub(current.old_end) <= merge_gap {
                group_last = group_last.saturating_add(1);
            } else {
                break;
            }
        }
        let last_region = regions.get(group_last).copied().unwrap_or(first_region);

        let hunk_old_start = first_region.old_start.saturating_sub(context);
        let hunk_old_end = last_region
            .old_end
            .saturating_add(context)
            .min(old_lines.len());
        let leading_ctx = first_region.old_start.saturating_sub(hunk_old_start);
        let trailing_ctx = hunk_old_end.saturating_sub(last_region.old_end);
        let hunk_new_start = first_region.new_start.saturating_sub(leading_ctx);
        let hunk_new_end = last_region
            .new_end
            .saturating_add(trailing_ctx)
            .min(new_lines.len());

        output.push_str("@@ -");
        output.push_str(&format_zero_based_hunk_range(
            hunk_old_start,
            hunk_old_end.saturating_sub(hunk_old_start),
        ));
        output.push_str(" +");
        output.push_str(&format_zero_based_hunk_range(
            hunk_new_start,
            hunk_new_end.saturating_sub(hunk_new_start),
        ));
        output.push_str(" @@\n");

        let mut old_cursor = hunk_old_start;
        for region_idx in group_first..=group_last {
            let Some(region) = regions.get(region_idx).copied() else {
                break;
            };
            while old_cursor < region.old_start {
                if let Some(line) = old_lines.get(old_cursor) {
                    push_rendered_line(&mut output, ' ', line);
                }
                old_cursor = old_cursor.saturating_add(1);
            }
            for removed_idx in region.old_start..region.old_end {
                if let Some(line) = old_lines.get(removed_idx) {
                    push_rendered_line(&mut output, '-', line);
                }
            }
            for added_idx in region.new_start..region.new_end {
                if let Some(line) = new_lines.get(added_idx) {
                    push_rendered_line(&mut output, '+', line);
                }
            }
            old_cursor = region.old_end;
        }
        while old_cursor < hunk_old_end {
            if let Some(line) = old_lines.get(old_cursor) {
                push_rendered_line(&mut output, ' ', line);
            }
            old_cursor = old_cursor.saturating_add(1);
        }

        group_first = group_last.saturating_add(1);
    }

    output
}
