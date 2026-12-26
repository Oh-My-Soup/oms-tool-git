//! Input schema, deserialization DTOs, capability builders, and conflict footprints for
//! [`super::GitTool`].

use std::collections::BTreeMap;

use oms_contracts::{CapabilitySpec, ConflictFootprint, FsConstraints, ResourceHandleId};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::{GIT_PROGRAM_HANDLE, JJ_PROGRAM_HANDLE, VCS_INDEX_LOCK_KEY, WORKSPACE_ROOT_HANDLE};
use crate::{
    changelog::ChangelogCategory,
    conventional::{ConventionalMessage, ConventionalType, MultiCommitSplit},
    diff::HunkSelection,
    error::GitToolError,
    safety::{AuthorIdentity, SafeRepoPath},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum BranchOpKind {
    List,
    Create,
    Switch,
    Delete,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum GitToolInput {
    Status {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        include_untracked: Option<bool>,
        #[serde(default)]
        paths: Vec<String>,
    },
    Diff {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        staged: Option<bool>,
        #[serde(default)]
        base: Option<String>,
        #[serde(default)]
        head: Option<String>,
        #[serde(default)]
        paths: Vec<String>,
        #[serde(default)]
        context_lines: Option<u32>,
        #[serde(default)]
        parse_hunks: Option<bool>,
        #[serde(default)]
        max_bytes: Option<usize>,
    },
    Log {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        limit: Option<usize>,
        #[serde(default)]
        rev: Option<String>,
        #[serde(default)]
        base: Option<String>,
        #[serde(default)]
        path: Option<String>,
    },
    StageHunks {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        selections: Vec<HunkSelection>,
        #[serde(default)]
        agent_id: Option<String>,
        #[serde(default)]
        include_subagents: Option<bool>,
        #[serde(default)]
        fail_on_entangled: Option<bool>,
    },
    Commit {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        message: Option<String>,
        #[serde(default)]
        commit_type: Option<ConventionalType>,
        #[serde(default)]
        scope: Option<String>,
        #[serde(default)]
        summary: Option<String>,
        #[serde(default)]
        body: Vec<String>,
        #[serde(default)]
        footers: Vec<String>,
        #[serde(default)]
        selections: Vec<HunkSelection>,
        #[serde(default)]
        agent_id: Option<String>,
        #[serde(default)]
        include_subagents: Option<bool>,
        #[serde(default)]
        fail_on_entangled: Option<bool>,
        #[serde(default)]
        allow_empty: Option<bool>,
        #[serde(default)]
        amend: Option<bool>,
        #[serde(default)]
        no_verify: Option<bool>,
        #[serde(default)]
        author: Option<AuthorIdentity>,
    },
    MultiCommit {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        plan: Option<MultiCommitSplit>,
        #[serde(default)]
        auto_plan: Option<bool>,
        #[serde(default)]
        scope_hint: Option<String>,
        #[serde(default)]
        dry_run: Option<bool>,
        #[serde(default)]
        author: Option<AuthorIdentity>,
        #[serde(default)]
        no_verify: Option<bool>,
    },
    Changelog {
        #[serde(default)]
        working_subdir: Option<String>,
        #[serde(default)]
        path: Option<String>,
        #[serde(default)]
        entries: BTreeMap<ChangelogCategory, Vec<String>>,
        #[serde(default)]
        deletions: BTreeMap<ChangelogCategory, Vec<String>>,
        #[serde(default)]
        dry_run: Option<bool>,
        #[serde(default)]
        stage: Option<bool>,
    },
    Branch {
        #[serde(default)]
        working_subdir: Option<String>,
        action: BranchOpKind,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        start_point: Option<String>,
        #[serde(default)]
        force: Option<bool>,
    },
}

impl GitToolInput {
    pub(super) fn is_mutating(&self) -> bool {
        match self {
            Self::Status { .. } | Self::Diff { .. } | Self::Log { .. } => false,
            Self::StageHunks { .. } | Self::Commit { .. } => true,
            Self::MultiCommit { dry_run, .. } | Self::Changelog { dry_run, .. } => {
                !dry_run.unwrap_or(false)
            }
            Self::Branch { action, .. } => !matches!(action, BranchOpKind::List),
        }
    }
}

pub(super) fn parse_safe_paths(raw_paths: Vec<String>) -> Result<Vec<SafeRepoPath>, GitToolError> {
    let mut parsed = Vec::with_capacity(raw_paths.len());
    for raw in raw_paths {
        parsed.push(SafeRepoPath::parse(raw)?);
    }
    Ok(parsed)
}

pub(super) fn resolve_commit_message(
    raw_message: Option<String>,
    commit_type: Option<ConventionalType>,
    scope: Option<String>,
    summary: Option<String>,
    body: Vec<String>,
    footers: Vec<String>,
) -> Result<String, GitToolError> {
    if let Some(message) = raw_message {
        return Ok(message);
    }
    let chosen_type = commit_type.ok_or_else(|| GitToolError::InvalidCommitPlan {
        message: "provide either `message` or structured `commit_type` + `summary`".to_owned(),
    })?;
    let chosen_summary = summary.ok_or_else(|| GitToolError::InvalidCommitPlan {
        message: "structured commit requires `summary`".to_owned(),
    })?;
    let structured = ConventionalMessage {
        commit_type: chosen_type,
        scope,
        summary: chosen_summary,
        body,
        footers,
    };
    Ok(structured.format())
}

fn static_handle(raw: &'static str) -> Option<ResourceHandleId> {
    ResourceHandleId::new(raw).ok()
}

pub(super) fn build_capabilities(mutating: bool) -> Vec<CapabilitySpec> {
    let mut caps = Vec::with_capacity(3);
    let mut programs = Vec::with_capacity(2);
    if let Some(git_handle) = static_handle(GIT_PROGRAM_HANDLE) {
        programs.push(git_handle);
    }
    if let Some(jj_handle) = static_handle(JJ_PROGRAM_HANDLE) {
        programs.push(jj_handle);
    }
    caps.push(CapabilitySpec::ProcessSpawn {
        allowed_program_handles: programs,
        allow_network: false,
    });
    if let Some(workspace_handle) = static_handle(WORKSPACE_ROOT_HANDLE) {
        caps.push(CapabilitySpec::FsRead {
            root_handle: workspace_handle.clone(),
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes: None,
                allow_list_dir: true,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        });
        if mutating {
            caps.push(CapabilitySpec::FsWrite {
                root_handle: workspace_handle,
                subpath: None,
                max_write_bytes: Some(16 * 1024 * 1024),
            });
        }
    }
    caps
}

pub(super) fn build_footprint(mutating: bool) -> ConflictFootprint {
    let workspace_handles = static_handle(WORKSPACE_ROOT_HANDLE)
        .into_iter()
        .collect::<Vec<_>>();
    if mutating {
        ConflictFootprint {
            read_resources: Vec::new(),
            write_resources: workspace_handles,
            exclusive_lock_keys: vec![VCS_INDEX_LOCK_KEY.to_owned()],
        }
    } else {
        ConflictFootprint {
            read_resources: workspace_handles,
            write_resources: Vec::new(),
            exclusive_lock_keys: Vec::new(),
        }
    }
}

/// Flat object rather than one variant per mode: several providers reject `oneOf`.
fn selections_schema() -> Value {
    json!({
        "type": "array",
        "description": "Files or hunks to stage or commit",
        "items": {
            "type": "object",
            "required": ["path", "hunks"],
            "properties": {
                "path": { "type": "string", "description": "Path relative to the repository root" },
                "hunks": {
                    "type": "object",
                    "required": ["mode"],
                    "properties": {
                        "mode": {
                            "type": "string",
                            "enum": ["all", "indices", "line_range"],
                            "description": "`indices` needs `indices`; `line_range` needs `start` and `end`"
                        },
                        "indices": {
                            "type": "array",
                            "items": { "type": "integer", "minimum": 1 },
                            "description": "1-based hunk numbers within the diff of the file"
                        },
                        "start": { "type": "integer", "minimum": 1, "description": "First line in the new file" },
                        "end": { "type": "integer", "minimum": 1, "description": "Last line in the new file" }
                    }
                }
            }
        }
    })
}

fn commit_type_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["feat", "fix", "perf", "refactor", "style", "docs", "test", "ci", "build", "chore"]
    })
}

fn string_list_schema() -> Value {
    json!({ "type": "array", "items": { "type": "string" } })
}

/// Changelog entries by category, under the aliases without spaces: Anthropic rejects others.
fn changelog_entries_schema() -> Value {
    let categories: Map<String, Value> = ChangelogCategory::ALL
        .iter()
        .map(|category| {
            let alias = category.as_heading().to_lowercase().replace(' ', "_");
            (alias, string_list_schema())
        })
        .collect();
    json!({ "type": "object", "properties": categories })
}

fn plan_schema() -> Value {
    json!({
        "type": "object",
        "description": "Commits to create with `multi_commit`",
        "required": ["commits"],
        "properties": {
            "commits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["message", "selections"],
                    "properties": {
                        "message": {
                            "type": "object",
                            "required": ["commit_type", "summary"],
                            "properties": {
                                "commit_type": commit_type_schema(),
                                "scope": { "type": "string" },
                                "summary": { "type": "string" },
                                "body": string_list_schema(),
                                "footers": string_list_schema()
                            }
                        },
                        "selections": selections_schema(),
                        "dependencies": {
                            "type": "array",
                            "items": { "type": "integer", "minimum": 0 },
                            "description": "0-based positions in `commits` that must be created first"
                        },
                        "changelog": {
                            "type": "object",
                            "required": ["update"],
                            "properties": {
                                "path": { "type": "string" },
                                "update": {
                                    "type": "object",
                                    "properties": {
                                        "additions": changelog_entries_schema(),
                                        "deletions": changelog_entries_schema()
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    })
}

/// `with_agent_scope` adds the fields that select the changes of one agent. They work only with a
/// [`crate::ChangeJournal`].
pub(super) fn git_tool_input_schema(with_agent_scope: bool) -> Value {
    let mut props = Map::new();
    props.insert(
        "operation".to_owned(),
        json!({
            "type": "string",
            "enum": [
                "status",
                "diff",
                "log",
                "stage_hunks",
                "commit",
                "multi_commit",
                "changelog",
                "branch"
            ]
        }),
    );
    props.insert("working_subdir".to_owned(), json!({ "type": "string" }));
    props.insert("paths".to_owned(), string_list_schema());
    props.insert("include_untracked".to_owned(), json!({ "type": "boolean" }));
    props.insert("staged".to_owned(), json!({ "type": "boolean" }));
    props.insert("base".to_owned(), json!({ "type": "string" }));
    props.insert("head".to_owned(), json!({ "type": "string" }));
    props.insert(
        "context_lines".to_owned(),
        json!({ "type": "integer", "minimum": 0, "maximum": 50 }),
    );
    props.insert("parse_hunks".to_owned(), json!({ "type": "boolean" }));
    props.insert(
        "max_bytes".to_owned(),
        json!({ "type": "integer", "minimum": 1 }),
    );
    props.insert(
        "limit".to_owned(),
        json!({ "type": "integer", "minimum": 1, "maximum": 200 }),
    );
    props.insert("rev".to_owned(), json!({ "type": "string" }));
    props.insert("path".to_owned(), json!({ "type": "string" }));
    props.insert("selections".to_owned(), selections_schema());
    if with_agent_scope {
        props.insert("agent_id".to_owned(), json!({ "type": "string" }));
        props.insert("include_subagents".to_owned(), json!({ "type": "boolean" }));
        props.insert("fail_on_entangled".to_owned(), json!({ "type": "boolean" }));
    }
    props.insert("message".to_owned(), json!({ "type": "string" }));
    props.insert("commit_type".to_owned(), commit_type_schema());
    props.insert("scope".to_owned(), json!({ "type": "string" }));
    props.insert("summary".to_owned(), json!({ "type": "string" }));
    props.insert("body".to_owned(), string_list_schema());
    props.insert("footers".to_owned(), string_list_schema());
    props.insert("allow_empty".to_owned(), json!({ "type": "boolean" }));
    props.insert("amend".to_owned(), json!({ "type": "boolean" }));
    props.insert("no_verify".to_owned(), json!({ "type": "boolean" }));
    props.insert(
        "author".to_owned(),
        json!({
            "type": "object",
            "required": ["name", "email"],
            "properties": {
                "name": { "type": "string" },
                "email": { "type": "string" }
            }
        }),
    );
    props.insert("plan".to_owned(), plan_schema());
    props.insert("auto_plan".to_owned(), json!({ "type": "boolean" }));
    props.insert("scope_hint".to_owned(), json!({ "type": "string" }));
    props.insert("dry_run".to_owned(), json!({ "type": "boolean" }));
    props.insert("entries".to_owned(), changelog_entries_schema());
    props.insert("deletions".to_owned(), changelog_entries_schema());
    props.insert("stage".to_owned(), json!({ "type": "boolean" }));
    props.insert(
        "action".to_owned(),
        json!({ "type": "string", "enum": ["list", "create", "switch", "delete"] }),
    );
    props.insert("name".to_owned(), json!({ "type": "string" }));
    props.insert("start_point".to_owned(), json!({ "type": "string" }));
    props.insert("force".to_owned(), json!({ "type": "boolean" }));

    let mut root = Map::new();
    root.insert("type".to_owned(), json!("object"));
    root.insert("required".to_owned(), json!(["operation"]));
    root.insert("properties".to_owned(), Value::Object(props));
    Value::Object(root)
}
