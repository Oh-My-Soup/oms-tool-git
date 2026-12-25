//! Keep-a-Changelog `CHANGELOG.md` parser, workspace-confined boundary detector, and updater.
//!
//! Operates strictly on the `## [Unreleased]` section of a `CHANGELOG.md` inside the
//! workspace boundary, rendering categories in canonical Keep-a-Changelog order with
//! case-insensitive deduplication and optional deletions.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use oms_platform_fs_safe::{EntryKind, WorkspaceBoundary};
use serde::{Deserialize, Serialize};

use crate::{
    error::GitToolError,
    safety::{SafeRepoPath, contains_forbidden_control, stat_confined_entry},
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

#[derive(Debug, Clone, PartialEq, Eq)]
struct BulletItem {
    first_line: String,
    continuations: Vec<String>,
}

impl BulletItem {
    fn full_text(&self) -> String {
        if self.continuations.is_empty() {
            return self.first_line.clone();
        }
        let mut combined = String::from(&self.first_line);
        for cont in &self.continuations {
            combined.push('\n');
            combined.push_str(cont);
        }
        combined
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct CategoryBlock {
    prose: Vec<String>,
    bullets: Vec<BulletItem>,
}

impl CategoryBlock {
    fn is_empty(&self) -> bool {
        self.prose.is_empty() && self.bullets.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CustomSubsection {
    heading_line: String,
    body_lines: Vec<String>,
}

#[derive(Debug, Clone)]
struct ParsedUnreleasedStructured {
    start_line: usize,
    end_line: usize,
    preamble_lines: Vec<String>,
    categories: BTreeMap<ChangelogCategory, CategoryBlock>,
    custom_subsections: Vec<CustomSubsection>,
}

#[derive(Debug, Clone, Copy)]
enum UnreleasedParseState {
    Preamble,
    Category(ChangelogCategory),
    Custom(usize),
}

fn trim_outer_blank_lines(lines: &[String]) -> Vec<String> {
    let first = lines.iter().position(|line| !line.trim().is_empty());
    let Some(start) = first else {
        return Vec::new();
    };
    let last = lines
        .iter()
        .rposition(|line| !line.trim().is_empty())
        .unwrap_or(start);
    lines.get(start..=last).unwrap_or_default().to_vec()
}

fn parse_unreleased_structured(content: &str) -> Result<ParsedUnreleasedStructured, GitToolError> {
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

    let mut preamble_lines = Vec::new();
    let mut categories: BTreeMap<ChangelogCategory, CategoryBlock> = BTreeMap::new();
    let mut custom_subsections: Vec<CustomSubsection> = Vec::new();
    let mut state = UnreleasedParseState::Preamble;
    let mut in_bullet = false;

    for &line in lines
        .get(start_line.saturating_add(1)..end_line)
        .unwrap_or_default()
    {
        if let Some(heading_raw) = line.trim().strip_prefix("### ") {
            in_bullet = false;
            if let Some(category) = ChangelogCategory::parse_heading(heading_raw) {
                let _ = categories.entry(category).or_default();
                state = UnreleasedParseState::Category(category);
            } else {
                let custom_idx = custom_subsections.len();
                custom_subsections.push(CustomSubsection {
                    heading_line: line.to_owned(),
                    body_lines: Vec::new(),
                });
                state = UnreleasedParseState::Custom(custom_idx);
            }
            continue;
        }

        match state {
            UnreleasedParseState::Preamble => {
                preamble_lines.push(line.to_owned());
            }
            UnreleasedParseState::Custom(custom_idx) => {
                if let Some(custom) = custom_subsections.get_mut(custom_idx) {
                    custom.body_lines.push(line.to_owned());
                }
            }
            UnreleasedParseState::Category(category) => {
                let block = categories.entry(category).or_default();
                let is_indented = line.starts_with("  ") || line.starts_with('\t');
                let top_bullet = if is_indented && in_bullet {
                    None
                } else {
                    let trimmed = line.trim();
                    trimmed
                        .strip_prefix("- ")
                        .or_else(|| trimmed.strip_prefix("* "))
                        .map(str::trim)
                };

                if let Some(item_text) = top_bullet {
                    if !item_text.is_empty() {
                        block.bullets.push(BulletItem {
                            first_line: item_text.to_owned(),
                            continuations: Vec::new(),
                        });
                        in_bullet = true;
                    }
                } else if line.trim().is_empty() {
                    if !in_bullet && !block.prose.is_empty() {
                        block.prose.push(String::new());
                    }
                    in_bullet = false;
                } else if in_bullet {
                    if let Some(last_bullet) = block.bullets.last_mut() {
                        last_bullet.continuations.push(line.to_owned());
                    }
                } else {
                    block.prose.push(line.to_owned());
                }
            }
        }
    }

    for block in categories.values_mut() {
        block.prose = trim_outer_blank_lines(&block.prose);
    }
    for custom in &mut custom_subsections {
        custom.body_lines = trim_outer_blank_lines(&custom.body_lines);
    }

    Ok(ParsedUnreleasedStructured {
        start_line,
        end_line,
        preamble_lines: trim_outer_blank_lines(&preamble_lines),
        categories,
        custom_subsections,
    })
}

/// Parse the `## [Unreleased]` section of a Keep-a-Changelog document (`CS-34`).
pub fn parse_unreleased_section(content: &str) -> Result<UnreleasedSection, GitToolError> {
    let structured = parse_unreleased_structured(content)?;
    let entries = structured
        .categories
        .into_iter()
        .map(|(category, block)| {
            let items = block
                .bullets
                .into_iter()
                .map(|bullet| bullet.full_text())
                .collect();
            (category, items)
        })
        .collect();

    Ok(UnreleasedSection {
        start_line: structured.start_line,
        end_line: structured.end_line,
        entries,
    })
}

/// Apply `update` to `content`, preserving all surrounding sections, unrecognized `###`
/// subsections, prose, and multi-line bullet continuations while deduplicating bullets.
pub fn apply_changelog_update(
    content: &str,
    path: &SafeRepoPath,
    update: &ChangelogUpdate,
) -> Result<ChangelogApplyReport, GitToolError> {
    update.validate()?;
    let mut structured = parse_unreleased_structured(content)?;
    let had_trailing_newline = content.ends_with('\n');
    let line_ending = if content.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let lines: Vec<&str> = content.lines().collect();

    let mut removed_count = 0usize;
    for (category, to_delete) in &update.deletions {
        let delete_keys: BTreeSet<String> = to_delete
            .iter()
            .map(|item| normalize_bullet(item).to_ascii_lowercase())
            .collect();
        if let Some(block) = structured.categories.get_mut(category) {
            let before_len = block.bullets.len();
            block.bullets.retain(|bullet| {
                let first_key = normalize_bullet(&bullet.first_line).to_ascii_lowercase();
                let full_key = normalize_bullet(&bullet.full_text()).to_ascii_lowercase();
                !delete_keys.contains(&first_key) && !delete_keys.contains(&full_key)
            });
            removed_count =
                removed_count.saturating_add(before_len.saturating_sub(block.bullets.len()));
            if block.is_empty() {
                let _ = structured.categories.remove(category);
            }
        }
    }

    let mut added_count = 0usize;
    for (category, incoming) in &update.additions {
        let block = structured.categories.entry(*category).or_default();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for existing in &block.bullets {
            seen.insert(normalize_bullet(&existing.first_line).to_ascii_lowercase());
            seen.insert(normalize_bullet(&existing.full_text()).to_ascii_lowercase());
        }
        for raw_item in incoming {
            let normalized = normalize_bullet(raw_item);
            if normalized.is_empty() {
                continue;
            }
            let dedup_key = normalized.to_ascii_lowercase();
            if seen.insert(dedup_key) {
                block.bullets.push(BulletItem {
                    first_line: normalized,
                    continuations: Vec::new(),
                });
                added_count = added_count.saturating_add(1);
            }
        }
        if block.is_empty() {
            let _ = structured.categories.remove(category);
        }
    }

    if added_count == 0 && removed_count == 0 {
        return Ok(ChangelogApplyReport {
            path: path.clone(),
            added_count: 0,
            removed_count: 0,
            changed: false,
            rendered: content.to_owned(),
        });
    }

    let before_lines = lines.get(..=structured.start_line).unwrap_or_default();
    let after_lines = lines.get(structured.end_line..).unwrap_or_default();

    let mut out_lines: Vec<String> =
        Vec::with_capacity(lines.len().saturating_add(added_count.saturating_mul(2)));
    for line in before_lines {
        out_lines.push((*line).to_owned());
    }
    let rendered_section = render_unreleased_structured(&structured, !after_lines.is_empty());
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

    for file in changed_files {
        if file
            .as_str()
            .rsplit('/')
            .next()
            .is_some_and(|name| name.eq_ignore_ascii_case(CHANGELOG_FILENAME))
        {
            continue;
        }
        let Some(changelog_rel) = find_nearest_changelog(boundary, file)? else {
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
        let safe_rel = SafeRepoPath::parse(&candidate_rel)?;
        if let Some(entry) = stat_confined_entry(boundary.as_path(), &safe_rel)? {
            if entry.kind == EntryKind::File {
                return Ok(Some(safe_rel));
            }
        }
        if current_dir.is_empty() {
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

fn render_unreleased_structured(
    structured: &ParsedUnreleasedStructured,
    has_following_section: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    let has_categories = ChangelogCategory::ALL.iter().any(|category| {
        structured
            .categories
            .get(category)
            .is_some_and(|block| !block.is_empty())
    });
    let has_any = !structured.preamble_lines.is_empty()
        || has_categories
        || !structured.custom_subsections.is_empty();

    if !has_any {
        if has_following_section {
            lines.push(String::new());
        }
        return lines;
    }

    lines.push(String::new());
    if !structured.preamble_lines.is_empty() {
        lines.extend(structured.preamble_lines.iter().cloned());
        lines.push(String::new());
    }

    for category in ChangelogCategory::ALL {
        let Some(block) = structured.categories.get(&category) else {
            continue;
        };
        if block.is_empty() {
            continue;
        }
        lines.push(format!("### {}", category.as_heading()));
        if !block.prose.is_empty() {
            lines.extend(block.prose.iter().cloned());
        }
        for bullet in &block.bullets {
            lines.push(format!("- {}", bullet.first_line));
            for cont in &bullet.continuations {
                lines.push(cont.clone());
            }
        }
        lines.push(String::new());
    }

    for custom in &structured.custom_subsections {
        lines.push(custom.heading_line.clone());
        lines.extend(custom.body_lines.iter().cloned());
        lines.push(String::new());
    }

    if !has_following_section && lines.last().is_some_and(String::is_empty) {
        let _ = lines.pop();
    }
    lines
}
