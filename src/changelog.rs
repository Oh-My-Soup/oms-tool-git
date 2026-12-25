//! Keep-a-Changelog `CHANGELOG.md` parser, workspace-confined boundary detector, and updater.
//!
//! Operates strictly on the `## [Unreleased]` section of a `CHANGELOG.md` inside the
//! workspace boundary, rendering categories in canonical Keep-a-Changelog order with
//! case-insensitive deduplication and optional deletions.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::{Path, PathBuf},
};

use oms_platform_fs_safe::WorkspaceBoundary;
use serde::{Deserialize, Serialize};

use crate::{
    error::GitToolError,
    safety::{SafeRepoPath, contains_forbidden_control},
};

/// Canonical Keep-a-Changelog filename.
pub const CHANGELOG_FILENAME: &str = "CHANGELOG.md";

/// Maximum changelog file bytes read or written in one update (`CS-37`).
pub const MAX_CHANGELOG_BYTES: usize = 2 * 1024 * 1024;

/// Maximum number of entries per update payload (`CS-37`).
pub const MAX_CHANGELOG_ENTRIES_PER_UPDATE: usize = 128;

/// Maximum byte length of a single changelog bullet item (`CS-37`).
pub const MAX_CHANGELOG_ITEM_BYTES: usize = 1_024;

/// Canonical Keep-a-Changelog categories, ordered in standard render order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ChangelogCategory {
    /// Breaking API or behavior changes.
    #[serde(rename = "Breaking Changes", alias = "breaking_changes")]
    BreakingChanges,
    /// Newly added features or capabilities.
    #[serde(rename = "Added", alias = "added")]
    Added,
    /// Changes to existing functionality.
    #[serde(rename = "Changed", alias = "changed")]
    Changed,
    /// Features marked deprecated for future removal.
    #[serde(rename = "Deprecated", alias = "deprecated")]
    Deprecated,
    /// Removed features or APIs.
    #[serde(rename = "Removed", alias = "removed")]
    Removed,
    /// Bug fixes.
    #[serde(rename = "Fixed", alias = "fixed")]
    Fixed,
    /// Security fixes and hardenings.
    #[serde(rename = "Security", alias = "security")]
    Security,
}

impl ChangelogCategory {
    /// All supported Keep-a-Changelog categories in canonical render order.
    pub const ALL: [Self; 7] = [
        Self::BreakingChanges,
        Self::Added,
        Self::Changed,
        Self::Deprecated,
        Self::Removed,
        Self::Fixed,
        Self::Security,
    ];

    /// Canonical Keep-a-Changelog heading label.
    pub const fn as_heading(self) -> &'static str {
        match self {
            Self::BreakingChanges => "Breaking Changes",
            Self::Added => "Added",
            Self::Changed => "Changed",
            Self::Deprecated => "Deprecated",
            Self::Removed => "Removed",
            Self::Fixed => "Fixed",
            Self::Security => "Security",
        }
    }

    /// Parse a heading label case-insensitively into a [`ChangelogCategory`].
    pub fn parse_heading(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "breaking changes" | "breaking_changes" | "breaking" => Some(Self::BreakingChanges),
            "added" => Some(Self::Added),
            "changed" => Some(Self::Changed),
            "deprecated" => Some(Self::Deprecated),
            "removed" => Some(Self::Removed),
            "fixed" => Some(Self::Fixed),
            "security" => Some(Self::Security),
            _ => None,
        }
    }
}

impl fmt::Display for ChangelogCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_heading())
    }
}

/// Parsed `[Unreleased]` section of a Keep-a-Changelog file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnreleasedSection {
    /// 0-based line index of the `## [Unreleased]` heading.
    pub start_line: usize,
    /// Exclusive 0-based line index where the next `## ` release heading begins (or EOF).
    pub end_line: usize,
    /// Existing bullets keyed by canonical [`ChangelogCategory`].
    pub entries: BTreeMap<ChangelogCategory, Vec<String>>,
}

/// Additive and subtractive entries to merge into a `CHANGELOG.md` `[Unreleased]` section.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangelogUpdate {
    /// New bullets to add under each category (deduplicated case-insensitively).
    #[serde(default)]
    pub additions: BTreeMap<ChangelogCategory, Vec<String>>,
    /// Existing bullets to remove under each category (matched case-insensitively).
    #[serde(default)]
    pub deletions: BTreeMap<ChangelogCategory, Vec<String>>,
}

impl ChangelogUpdate {
    /// Returns `true` when this update specifies neither additions nor deletions.
    pub fn is_empty(&self) -> bool {
        self.additions.values().all(Vec::is_empty) && self.deletions.values().all(Vec::is_empty)
    }

    /// Add one bullet entry under `category`.
    pub fn push_entry(mut self, category: ChangelogCategory, text: impl Into<String>) -> Self {
        self.additions
            .entry(category)
            .or_default()
            .push(text.into());
        self
    }

    /// Mark one existing bullet entry for removal under `category`.
    pub fn push_deletion(mut self, category: ChangelogCategory, text: impl Into<String>) -> Self {
        self.deletions
            .entry(category)
            .or_default()
            .push(text.into());
        self
    }

    /// Validate all bullet entries for bounded length, single-line formatting, and control chars.
    pub fn validate(&self) -> Result<(), GitToolError> {
        let mut total = 0usize;
        for items in self.additions.values().chain(self.deletions.values()) {
            for item in items {
                total = total.saturating_add(1);
                if total > MAX_CHANGELOG_ENTRIES_PER_UPDATE {
                    return Err(GitToolError::LimitExceeded {
                        resource: "changelog_entries",
                        actual: total,
                        limit: MAX_CHANGELOG_ENTRIES_PER_UPDATE,
                    });
                }
                let trimmed = item.trim();
                if trimmed.is_empty() {
                    return Err(GitToolError::ChangelogError {
                        message: "changelog entry must not be empty".to_owned(),
                    });
                }
                if trimmed.len() > MAX_CHANGELOG_ITEM_BYTES {
                    return Err(GitToolError::LimitExceeded {
                        resource: "changelog_item_bytes",
                        actual: trimmed.len(),
                        limit: MAX_CHANGELOG_ITEM_BYTES,
                    });
                }
                if trimmed.contains('\n')
                    || trimmed.contains('\r')
                    || contains_forbidden_control(trimmed)
                {
                    return Err(GitToolError::ChangelogError {
                        message: "changelog entry must be a single line without control characters"
                            .to_owned(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Association between a discovered `CHANGELOG.md` and the changed files governed by it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangelogBoundary {
    /// Workspace-relative path of the governing `CHANGELOG.md`.
    pub changelog_path: SafeRepoPath,
    /// Workspace-relative changed files covered by this changelog.
    pub files: Vec<SafeRepoPath>,
}

/// Summary returned after updating a `CHANGELOG.md` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangelogApplyReport {
    /// Workspace-relative path to the updated `CHANGELOG.md`.
    pub path: SafeRepoPath,
    /// Number of newly added bullets (excluding duplicates).
    pub added_count: usize,
    /// Number of removed bullets.
    pub removed_count: usize,
    /// `true` when the file content actually changed.
    pub changed: bool,
    /// Rendered changelog content.
    pub rendered: String,
}

/// Parse the `## [Unreleased]` section of a Keep-a-Changelog document (`CS-34`).
pub fn parse_unreleased_section(content: &str) -> Result<UnreleasedSection, GitToolError> {
    if content.len() > MAX_CHANGELOG_BYTES {
        return Err(GitToolError::LimitExceeded {
            resource: "changelog_bytes",
            actual: content.len(),
            limit: MAX_CHANGELOG_BYTES,
        });
    }
    let lines: Vec<&str> = content.lines().collect();
    let start_line = lines
        .iter()
        .position(|line| is_unreleased_heading(line))
        .ok_or_else(|| GitToolError::ChangelogError {
            message: "no `## [Unreleased]` section found in changelog".to_owned(),
        })?;

    let mut end_line = lines.len();
    for (line_idx, line) in lines.iter().enumerate().skip(start_line.saturating_add(1)) {
        if line.starts_with("## ") {
            end_line = line_idx;
            break;
        }
    }

    let mut entries: BTreeMap<ChangelogCategory, Vec<String>> = BTreeMap::new();
    let mut current_category: Option<ChangelogCategory> = None;

    for line in lines
        .get(start_line.saturating_add(1)..end_line)
        .unwrap_or_default()
    {
        if let Some(heading_raw) = line.trim().strip_prefix("### ") {
            current_category = ChangelogCategory::parse_heading(heading_raw);
            if let Some(category) = current_category {
                let _ = entries.entry(category).or_default();
            }
            continue;
        }
        let Some(category) = current_category else {
            continue;
        };
        let trimmed = line.trim();
        let bullet_text = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .map(str::trim);
        if let Some(item) = bullet_text {
            if !item.is_empty() {
                entries.entry(category).or_default().push(item.to_owned());
            }
        }
    }

    Ok(UnreleasedSection {
        start_line,
        end_line,
        entries,
    })
}

/// Apply `update` to `content`, preserving all surrounding sections and deduplicating bullets.
pub fn apply_changelog_update(
    content: &str,
    path: &SafeRepoPath,
    update: &ChangelogUpdate,
) -> Result<ChangelogApplyReport, GitToolError> {
    update.validate()?;
    let unreleased = parse_unreleased_section(content)?;
    let had_trailing_newline = content.ends_with('\n');
    let line_ending = if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = content.lines().collect();

    let mut merged = unreleased.entries;
    let mut removed_count = 0usize;

    for (category, to_delete) in &update.deletions {
        let delete_keys: BTreeSet<String> = to_delete
            .iter()
            .map(|item| normalize_bullet(item).to_ascii_lowercase())
            .collect();
        if let Some(existing_items) = merged.get_mut(category) {
            let before_len = existing_items.len();
            existing_items
                .retain(|item| !delete_keys.contains(&normalize_bullet(item).to_ascii_lowercase()));
            removed_count =
                removed_count.saturating_add(before_len.saturating_sub(existing_items.len()));
            if existing_items.is_empty() {
                let _ = merged.remove(category);
            }
        }
    }

    let mut added_count = 0usize;
    for (category, incoming) in &update.additions {
        let bucket = merged.entry(*category).or_default();
        let mut seen: BTreeSet<String> = bucket
            .iter()
            .map(|item| normalize_bullet(item).to_ascii_lowercase())
            .collect();
        for raw_item in incoming {
            let normalized = normalize_bullet(raw_item);
            if normalized.is_empty() {
                continue;
            }
            let dedup_key = normalized.to_ascii_lowercase();
            if seen.insert(dedup_key) {
                bucket.push(normalized);
                added_count = added_count.saturating_add(1);
            }
        }
        if bucket.is_empty() {
            let _ = merged.remove(category);
        }
    }

    let before_lines = lines.get(..=unreleased.start_line).unwrap_or_default();
    let after_lines = lines.get(unreleased.end_line..).unwrap_or_default();

    let mut out_lines: Vec<String> =
        Vec::with_capacity(lines.len().saturating_add(added_count.saturating_mul(2)));
    for line in before_lines {
        out_lines.push((*line).to_owned());
    }
    let rendered_section = render_unreleased_entries(&merged, !after_lines.is_empty());
    out_lines.extend(rendered_section);
    for line in after_lines {
        out_lines.push((*line).to_owned());
    }

    let mut rendered = out_lines.join(line_ending);
    if had_trailing_newline && !rendered.ends_with('\n') {
        rendered.push_str(line_ending);
    }
    let changed = rendered != content;

    Ok(ChangelogApplyReport {
        path: path.clone(),
        added_count,
        removed_count,
        changed,
        rendered,
    })
}

/// Detect the nearest governing `CHANGELOG.md` for each changed file, strictly confined inside
/// `boundary` (`R13`).
pub fn detect_changelog_boundaries(
    boundary: &WorkspaceBoundary,
    changed_files: &[SafeRepoPath],
) -> Result<Vec<ChangelogBoundary>, GitToolError> {
    let mut grouped: BTreeMap<SafeRepoPath, Vec<SafeRepoPath>> = BTreeMap::new();
    let root_path = boundary.as_path();

    for file in changed_files {
        if file
            .as_str()
            .rsplit('/')
            .next()
            .is_some_and(|name| name.eq_ignore_ascii_case(CHANGELOG_FILENAME))
        {
            continue;
        }
        let Some(changelog_rel) = find_nearest_changelog(boundary, root_path, file)? else {
            continue;
        };
        grouped.entry(changelog_rel).or_default().push(file.clone());
    }

    Ok(grouped
        .into_iter()
        .map(|(changelog_path, files)| ChangelogBoundary {
            changelog_path,
            files,
        })
        .collect())
}

fn find_nearest_changelog(
    boundary: &WorkspaceBoundary,
    root: &Path,
    file: &SafeRepoPath,
) -> Result<Option<SafeRepoPath>, GitToolError> {
    let mut current_dir = file
        .as_str()
        .rsplit_once('/')
        .map_or_else(String::new, |(parent, _)| parent.to_owned());

    loop {
        let candidate_rel = if current_dir.is_empty() {
            CHANGELOG_FILENAME.to_owned()
        } else {
            format!("{current_dir}/{CHANGELOG_FILENAME}")
        };
        let (safe_rel, contained) = SafeRepoPath::resolve_in_workspace(boundary, &candidate_rel)?;
        if contained.absolute.is_file() {
            return Ok(Some(safe_rel));
        }
        if current_dir.is_empty() {
            let root_candidate: PathBuf = root.join(CHANGELOG_FILENAME);
            if root_candidate.is_file() {
                let (root_safe, _) =
                    SafeRepoPath::resolve_in_workspace(boundary, CHANGELOG_FILENAME)?;
                return Ok(Some(root_safe));
            }
            return Ok(None);
        }
        current_dir = current_dir
            .rsplit_once('/')
            .map_or_else(String::new, |(parent, _)| parent.to_owned());
    }
}

fn is_unreleased_heading(line: &str) -> bool {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("##") else {
        return false;
    };
    let rest_trimmed = rest.trim();
    let lower = rest_trimmed.to_ascii_lowercase();
    lower == "[unreleased]"
        || lower == "unreleased"
        || lower.starts_with("[unreleased] ")
        || lower.starts_with("unreleased ")
}

fn normalize_bullet(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed
        .strip_suffix('.')
        .unwrap_or(trimmed)
        .trim()
        .to_owned()
}

fn render_unreleased_entries(
    entries: &BTreeMap<ChangelogCategory, Vec<String>>,
    has_following_section: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let has_any = ChangelogCategory::ALL
        .iter()
        .any(|category| entries.get(category).is_some_and(|items| !items.is_empty()));

    if !has_any {
        if has_following_section {
            lines.push(String::new());
        }
        return lines;
    }

    lines.push(String::new());
    for category in ChangelogCategory::ALL {
        let Some(items) = entries.get(&category) else {
            continue;
        };
        if items.is_empty() {
            continue;
        }
        lines.push(format!("### {}", category.as_heading()));
        for item in items {
            lines.push(format!("- {item}"));
        }
        lines.push(String::new());
    }
    if !has_following_section && lines.last().is_some_and(String::is_empty) {
        let _ = lines.pop();
    }
    lines
}
