//! Structured output parsers for `git status --porcelain=v1 -z -b`, `git log`, and `git branch`.

use super::{BranchInfo, LogEntry, StatusEntry, StatusSummary};
use crate::{
    error::{GitToolError, scrub_secrets},
    safety::CommitOid,
};

const RECORD_SEPARATOR: char = '\x1e';
const UNIT_SEPARATOR: char = '\x1f';

/// Parse `git status --porcelain=v1 -z -b` output into branch, upstream, entries, and summary.
pub fn parse_git_status_porcelain_z(
    raw: &str,
) -> (
    Option<String>,
    Option<String>,
    Vec<StatusEntry>,
    StatusSummary,
) {
    let mut branch = None;
    let mut upstream = None;
    let mut entries = Vec::new();
    let mut summary = StatusSummary::default();

    let records: Vec<&str> = raw.split('\0').collect();
    let mut idx = 0usize;
    while let Some(record) = records.get(idx).copied() {
        idx = idx.saturating_add(1);
        if record.is_empty() {
            continue;
        }
        if let Some(header) = record.strip_prefix("## ") {
            let (parsed_branch, parsed_upstream) = parse_porcelain_branch_header(header);
            branch = parsed_branch;
            upstream = parsed_upstream;
            continue;
        }
        let mut chars = record.chars();
        let Some(index_status) = chars.next() else {
            continue;
        };
        let Some(worktree_status) = chars.next() else {
            continue;
        };
        // Skip the single space separator after the 2-char XY status code.
        let _space = chars.next();
        let path_part = chars.as_str();
        if path_part.is_empty() {
            continue;
        }

        let original_path =
            if matches!(index_status, 'R' | 'C') || matches!(worktree_status, 'R' | 'C') {
                let orig = records.get(idx).copied().filter(|val| !val.is_empty());
                if orig.is_some() {
                    idx = idx.saturating_add(1);
                }
                orig.map(ToOwned::to_owned)
            } else {
                None
            };

        let conflicted = is_conflict_pair(index_status, worktree_status);
        if conflicted {
            summary.conflicted = summary.conflicted.saturating_add(1);
        } else if index_status == '?' && worktree_status == '?' {
            summary.untracked = summary.untracked.saturating_add(1);
        } else {
            if index_status != ' ' && index_status != '!' {
                summary.staged = summary.staged.saturating_add(1);
            }
            if worktree_status != ' ' && worktree_status != '!' {
                summary.unstaged = summary.unstaged.saturating_add(1);
            }
        }

        entries.push(StatusEntry {
            path: path_part.to_owned(),
            original_path,
            index_status,
            worktree_status,
            conflicted,
        });
    }

    (branch, upstream, entries, summary)
}

fn parse_porcelain_branch_header(header: &str) -> (Option<String>, Option<String>) {
    if let Some(unborn) = header.strip_prefix("No commits yet on ") {
        return (Some(unborn.trim().to_owned()), None);
    }
    if let Some(initial) = header.strip_prefix("Initial commit on ") {
        return (Some(initial.trim().to_owned()), None);
    }
    if header.starts_with("HEAD (no branch)") {
        return (None, None);
    }
    let without_ahead = header.split(" [").next().unwrap_or(header);
    if let Some((local, remote)) = without_ahead.split_once("...") {
        return (
            Some(local.trim().to_owned()),
            Some(remote.trim().to_owned()),
        );
    }
    (Some(without_ahead.trim().to_owned()), None)
}

const fn is_conflict_pair(index_status: char, worktree_status: char) -> bool {
    matches!(
        (index_status, worktree_status),
        ('D' | 'U', 'D') | ('A' | 'D' | 'U', 'U') | ('U' | 'A', 'A')
    )
}

/// Parse structured `git log --format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e` output.
pub fn parse_git_log(raw: &str) -> Result<Vec<LogEntry>, GitToolError> {
    let mut entries = Vec::new();
    for record in raw.split(RECORD_SEPARATOR) {
        let trimmed = record.trim_matches(['\r', '\n']);
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split(UNIT_SEPARATOR);
        let Some(oid_raw) = fields.next() else {
            continue;
        };
        let short_oid = fields.next().unwrap_or_default().trim().to_owned();
        let author_name = scrub_secrets(fields.next().unwrap_or_default().trim());
        let date = fields.next().unwrap_or_default().trim().to_owned();
        let subject = scrub_secrets(fields.next().unwrap_or_default().trim());
        let oid = CommitOid::parse(oid_raw)?;
        entries.push(LogEntry {
            oid,
            short_oid,
            author_name,
            date,
            subject,
        });
    }
    Ok(entries)
}

/// Parse structured `git branch --format=%(HEAD)%x1f%(refname:short)%x1f%(objectname:short)%x1f%(upstream:short)` output.
pub fn parse_git_branches(raw: &str) -> Vec<BranchInfo> {
    let mut branches = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.split(UNIT_SEPARATOR);
        let head_marker = fields.next().unwrap_or_default().trim();
        let name = fields.next().unwrap_or_default().trim();
        if name.is_empty() {
            continue;
        }
        let target_raw = fields.next().unwrap_or_default().trim();
        let upstream_raw = fields.next().unwrap_or_default().trim();
        branches.push(BranchInfo {
            name: name.to_owned(),
            current: head_marker == "*",
            target_oid: (!target_raw.is_empty()).then(|| target_raw.to_owned()),
            upstream: (!upstream_raw.is_empty()).then(|| upstream_raw.to_owned()),
        });
    }
    branches
}
