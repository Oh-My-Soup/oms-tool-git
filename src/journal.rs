//! Append-only per-agent [`ChangeJournal`] with bounded JSONL persistence and scope resolution.
//!
//! Line-level replay, ownership classification ([`OwnershipStatus`]), and selective patch
//! synthesis ([`AgentSelectivePlan`]) are re-exported alongside [`ChangeJournal`].

mod attribution;

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    path::Path,
    sync::Mutex,
};

use oms_contracts::ContentDigest;
use oms_platform_fs_safe::{EntryKind, WorkspaceBoundary, is_reserved_metadata_component};
use serde::{Deserialize, Serialize};

use self::attribution::attribute_file_records;
pub use self::attribution::{
    AgentSelectivePlan, AttributedHunk, AttributedOp, ChangeOpKind, FileAttribution,
    OwnershipStatus,
};
use crate::{
    diff::join_patches,
    error::GitToolError,
    safety::{
        AgentId, SafeRepoPath, read_confined_utf8, stat_confined_entry, write_confined_atomic,
    },
};

/// Maximum records retained in a single [`ChangeJournal`] (`CS-37`).
pub const MAX_JOURNAL_RECORDS: usize = 8_192;

/// Maximum UTF-8 byte length of a single before/after text snapshot stored in the journal (`CS-37`).
pub const MAX_JOURNAL_SNAPSHOT_BYTES: usize = 1024 * 1024;

/// Maximum JSONL file size loaded from disk (`CS-37`).
pub const MAX_JOURNAL_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Monotonic checked identifier for one [`ChangeRecord`] (`CS-27`, `CS-36`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ChangeRecordId(u64);

impl ChangeRecordId {
    /// First non-zero record identifier (`1`).
    pub const fn initial() -> Self {
        Self(1)
    }

    /// Construct from a raw `u64`.
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the underlying `u64`.
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    /// Checked increment (`CS-36`).
    pub fn checked_next(self) -> Result<Self, GitToolError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(GitToolError::ArithmeticOverflow {
                context: "change_record_id",
            })
    }
}

impl fmt::Display for ChangeRecordId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "change:{}", self.0)
    }
}

/// Input payload submitted when an agent tool modifies a workspace file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChangeInput {
    /// Agent that performed the write.
    pub agent_id: AgentId,
    /// Optional parent agent identifier (for subagent scope aggregation).
    pub parent_agent_id: Option<AgentId>,
    /// Tool name that wrote the file (e.g. `"edit"`, `"write"`).
    pub tool: String,
    /// Validated workspace-relative file path.
    pub path: SafeRepoPath,
    /// Text content immediately before the write (`None` when the file did not exist).
    pub before: Option<String>,
    /// Text content immediately after the write (`None` when the file was deleted).
    pub after: Option<String>,
    /// Unix timestamp in milliseconds.
    pub timestamp_unix_ms: u64,
}

/// Persisted change journal entry capturing one agent write.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChangeRecord {
    /// Monotonic journal record identifier.
    pub id: ChangeRecordId,
    /// Epoch milliseconds when the write occurred.
    pub timestamp_unix_ms: u64,
    /// Agent that performed the write.
    pub agent_id: AgentId,
    /// Optional parent agent identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_agent_id: Option<AgentId>,
    /// Tool identifier (e.g. `"edit"`, `"write"`).
    pub tool: String,
    /// Validated workspace-relative path.
    pub path: SafeRepoPath,
    /// Content before the write (`None` if file did not exist or snapshot was elided).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<String>,
    /// Content after the write (`None` if file was deleted or snapshot was elided).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<String>,
    /// SHA-256 digest of `before` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_digest: Option<ContentDigest>,
    /// SHA-256 digest of `after` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_digest: Option<ContentDigest>,
    /// `true` when content exceeded [`MAX_JOURNAL_SNAPSHOT_BYTES`] or contained NUL bytes.
    #[serde(default)]
    pub snapshot_elided: bool,
}

#[derive(Debug, Default)]
struct JournalState {
    next_id: u64,
    records: Vec<ChangeRecord>,
    persisted_bytes: Vec<u8>,
}

#[derive(Debug)]
struct JournalStorage {
    boundary: WorkspaceBoundary,
    relative_path: SafeRepoPath,
}

/// Thread-safe, bounded, append-only per-agent change journal.
#[derive(Debug)]
pub struct ChangeJournal {
    state: Mutex<JournalState>,
    storage: Option<JournalStorage>,
}

impl Default for ChangeJournal {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl ChangeJournal {
    /// Construct an in-memory [`ChangeJournal`] (no filesystem persistence).
    pub fn in_memory() -> Self {
        Self {
            state: Mutex::new(JournalState {
                next_id: 1,
                records: Vec::new(),
                persisted_bytes: Vec::new(),
            }),
            storage: None,
        }
    }

    /// Open or create a JSONL-backed [`ChangeJournal`] strictly confined inside `boundary` (`R13`).
    pub fn open_jsonl(
        boundary: &WorkspaceBoundary,
        relative_path: &SafeRepoPath,
    ) -> Result<Self, GitToolError> {
        let _contained = boundary.resolve(Path::new(relative_path.as_str()))?;
        if relative_path
            .as_relative()
            .segments()
            .any(is_reserved_metadata_component)
        {
            return Err(GitToolError::workspace_escape(
                "change journal path must not target reserved metadata components",
            ));
        }
        let mut records = Vec::new();
        let mut next_id = 1u64;
        let mut persisted_bytes = Vec::new();

        if let Some(entry) = stat_confined_entry(boundary.as_path(), relative_path)? {
            if entry.kind == EntryKind::Symlink {
                return Err(GitToolError::workspace_escape(
                    "change journal path must not be a symlink",
                ));
            }
            if entry.kind != EntryKind::File {
                return Err(GitToolError::JournalError {
                    message: "change journal path exists and is not a regular file".to_owned(),
                });
            }
            let raw = read_confined_utf8(
                boundary.as_path(),
                relative_path,
                MAX_JOURNAL_FILE_BYTES,
                "journal_file_bytes",
            )?;
            for (line_idx, line) in raw.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if records.len() >= MAX_JOURNAL_RECORDS {
                    return Err(GitToolError::LimitExceeded {
                        resource: "journal_records",
                        actual: records.len().saturating_add(1),
                        limit: MAX_JOURNAL_RECORDS,
                    });
                }
                let parsed: ChangeRecord =
                    serde_json::from_str(trimmed).map_err(|error| GitToolError::JournalError {
                        message: format!(
                            "malformed journal JSONL at line {}: {error}",
                            line_idx.saturating_add(1)
                        ),
                    })?;
                if parsed.id.as_u64() >= next_id {
                    next_id = parsed.id.as_u64().checked_add(1).ok_or(
                        GitToolError::ArithmeticOverflow {
                            context: "journal next_id",
                        },
                    )?;
                }
                records.push(parsed);
            }
            persisted_bytes = raw.into_bytes();
        }

        Ok(Self {
            state: Mutex::new(JournalState {
                next_id,
                records,
                persisted_bytes,
            }),
            storage: Some(JournalStorage {
                boundary: boundary.clone(),
                relative_path: relative_path.clone(),
            }),
        })
    }

    /// Append a file modification performed by an agent.
    ///
    /// Returns `Ok(None)` when `before == after` (no-op write).
    pub fn record_change(&self, input: ChangeInput) -> Result<Option<ChangeRecord>, GitToolError> {
        if input.before == input.after {
            return Ok(None);
        }
        let snapshot_elided = !is_storable_snapshot(input.before.as_deref())
            || !is_storable_snapshot(input.after.as_deref());

        let (before, after, before_digest, after_digest) = if snapshot_elided {
            (None, None, None, None)
        } else {
            let before_dig = input
                .before
                .as_deref()
                .map(|text| ContentDigest::sha256_of(text.as_bytes()));
            let after_dig = input
                .after
                .as_deref()
                .map(|text| ContentDigest::sha256_of(text.as_bytes()));
            (input.before, input.after, before_dig, after_dig)
        };

        let mut guard = self.state.lock().map_err(|_| GitToolError::JournalError {
            message: "change journal mutex poisoned".to_owned(),
        })?;
        if guard.records.len() >= MAX_JOURNAL_RECORDS {
            return Err(GitToolError::LimitExceeded {
                resource: "journal_records",
                actual: guard.records.len().saturating_add(1),
                limit: MAX_JOURNAL_RECORDS,
            });
        }
        let assigned_id = ChangeRecordId::new(guard.next_id);
        let next_id = assigned_id.checked_next()?;
        let record = ChangeRecord {
            id: assigned_id,
            timestamp_unix_ms: input.timestamp_unix_ms,
            agent_id: input.agent_id,
            parent_agent_id: input.parent_agent_id,
            tool: input.tool,
            path: input.path,
            before,
            after,
            before_digest,
            after_digest,
            snapshot_elided,
        };

        if let Some(storage) = &self.storage {
            let encoded =
                serde_json::to_string(&record).map_err(|error| GitToolError::JournalError {
                    message: format!("failed serializing journal record: {error}"),
                })?;
            let needs_leading_newline =
                !guard.persisted_bytes.is_empty() && !guard.persisted_bytes.ends_with(b"\n");
            let newline_overhead = if needs_leading_newline {
                2usize
            } else {
                1usize
            };
            let appended_bytes = encoded.len().checked_add(newline_overhead).ok_or(
                GitToolError::ArithmeticOverflow {
                    context: "journal_file_bytes",
                },
            )?;
            let next_total_bytes = guard
                .persisted_bytes
                .len()
                .checked_add(appended_bytes)
                .ok_or(GitToolError::ArithmeticOverflow {
                    context: "journal_file_bytes",
                })?;
            if next_total_bytes > MAX_JOURNAL_FILE_BYTES {
                return Err(GitToolError::LimitExceeded {
                    resource: "journal_file_bytes",
                    actual: next_total_bytes,
                    limit: MAX_JOURNAL_FILE_BYTES,
                });
            }

            let prev_len = guard.persisted_bytes.len();
            if needs_leading_newline {
                guard.persisted_bytes.push(b'\n');
            }
            guard.persisted_bytes.extend_from_slice(encoded.as_bytes());
            guard.persisted_bytes.push(b'\n');

            if let Err(error) = write_confined_atomic(
                storage.boundary.as_path(),
                &storage.relative_path,
                &guard.persisted_bytes,
                true,
            ) {
                guard.persisted_bytes.truncate(prev_len);
                return Err(error);
            }
        }

        guard.next_id = next_id.as_u64();
        guard.records.push(record.clone());
        Ok(Some(record))
    }

    /// Return a snapshot of all recorded entries in chronological order.
    pub fn records(&self) -> Result<Vec<ChangeRecord>, GitToolError> {
        let guard = self.state.lock().map_err(|_| GitToolError::JournalError {
            message: "change journal mutex poisoned".to_owned(),
        })?;
        Ok(guard.records.clone())
    }

    /// Resolve all [`AgentId`]s belonging to `root_agent` (itself plus any descendant subagents
    /// whose `parent_agent_id` chain leads to `root_agent`).
    pub fn resolve_agent_scope(
        &self,
        root_agent: &AgentId,
        include_descendants: bool,
    ) -> Result<BTreeSet<AgentId>, GitToolError> {
        let mut scope = BTreeSet::new();
        scope.insert(root_agent.clone());
        if !include_descendants {
            return Ok(scope);
        }
        let records = self.records()?;
        let mut grew = true;
        while grew {
            grew = false;
            for record in &records {
                if let Some(parent) = &record.parent_agent_id {
                    if scope.contains(parent) && scope.insert(record.agent_id.clone()) {
                        grew = true;
                    }
                }
            }
        }
        Ok(scope)
    }

    /// Return all unique repository paths touched by any agent in `scope`.
    pub fn touched_paths_for_scope(
        &self,
        scope: &BTreeSet<AgentId>,
    ) -> Result<Vec<SafeRepoPath>, GitToolError> {
        let records = self.records()?;
        let mut paths = BTreeSet::new();
        for record in &records {
            if scope.contains(&record.agent_id) {
                paths.insert(record.path.clone());
            }
        }
        Ok(paths.into_iter().collect())
    }

    /// Attribute changes for a single `path` between `head_content` and `worktree_content`
    /// relative to `scope`, synthesizing an exact unified patch containing ONLY `scope`'s
    /// non-entangled changes.
    pub fn attribute_file(
        &self,
        path: &SafeRepoPath,
        head_content: Option<&str>,
        worktree_content: Option<&str>,
        scope: &BTreeSet<AgentId>,
    ) -> Result<FileAttribution, GitToolError> {
        let all_records = self.records()?;
        let file_records: Vec<&ChangeRecord> = all_records
            .iter()
            .filter(|record| &record.path == path)
            .collect();
        attribute_file_records(path, &file_records, head_content, worktree_content, scope)
    }

    /// Build a complete multi-file [`AgentSelectivePlan`] across `file_states` (`path -> (head, worktree)`).
    ///
    /// When `fail_on_entangled` is `true`, returns [`GitToolError::StagingConflict`] if any
    /// file contains an [`OwnershipStatus::Entangled`] hunk (`CS-34`).
    pub fn build_selective_plan(
        &self,
        scope: &BTreeSet<AgentId>,
        file_states: &BTreeMap<SafeRepoPath, (Option<String>, Option<String>)>,
        fail_on_entangled: bool,
    ) -> Result<AgentSelectivePlan, GitToolError> {
        let mut files = Vec::with_capacity(file_states.len());
        let mut staged_paths = Vec::new();
        let mut untouched_other_paths = Vec::new();
        let mut entangled_paths = Vec::new();
        let mut patches = Vec::new();

        for (path, (head_text, work_text)) in file_states {
            let attribution =
                self.attribute_file(path, head_text.as_deref(), work_text.as_deref(), scope)?;
            if attribution.entangled_hunk_count > 0 {
                entangled_paths.push(path.clone());
            }
            if !attribution.selective_patch.is_empty() {
                staged_paths.push(path.clone());
                patches.push(attribution.selective_patch.clone());
            } else if attribution.other_hunk_count > 0 {
                untouched_other_paths.push(path.clone());
            }
            files.push(attribution);
        }

        if fail_on_entangled && !entangled_paths.is_empty() {
            let listed: Vec<&str> = entangled_paths.iter().map(SafeRepoPath::as_str).collect();
            return Err(GitToolError::StagingConflict {
                message: format!(
                    "agent changes are entangled with unrelated edits in: {}",
                    listed.join(", ")
                ),
            });
        }

        Ok(AgentSelectivePlan {
            agent_scope: scope.iter().cloned().collect(),
            files,
            staged_paths,
            untouched_other_paths,
            entangled_paths,
            combined_patch: join_patches(&patches),
        })
    }
}

fn is_storable_snapshot(text: Option<&str>) -> bool {
    match text {
        None => true,
        Some(content) => content.len() <= MAX_JOURNAL_SNAPSHOT_BYTES && !content.contains('\0'),
    }
}
