//! `oms-tool-git` — Opt-in native **Git** and **Jujutsu (`jj`)** VCS adapter, per-agent
//! selective hunk staging engine, and agentic Conventional Commit workflow tool for OMS v2
//! (`P1-22`, RFC-0001 §4.3, §4.4 Slot 3, `R13`, `CS-60`).
//!
//! # Security Guarantees
//! - `#![forbid(unsafe_code)]` (`CS-15`, `CS-64`).
//! - **Strict Workspace Containment & Flag-Injection Refusal (`R13`)**: Every repository path,
//!   revision specification, branch/bookmark name, author field, and agent identifier is validated
//!   fail-closed via [`SafeRepoPath`], [`RevisionSpec`], [`BranchName`], [`AuthorIdentity`], and
//!   [`AgentId`], strictly refusing leading `-` option injection, `..` traversal, symlink escapes
//!   outside [`oms_platform_fs_safe::WorkspaceBoundary`], control characters, Unicode bidi
//!   overrides, and `.git`/`.jj` metadata path mutations.
//! - **Selective Per-Agent Isolation**: [`ChangeJournal`] attributes line-level edits to typed
//!   [`AgentId`]s so agents stage and commit ONLY their own non-entangled changes without sweeping
//!   unrelated developer or peer-agent edits.
//! - **Bounded Resources & Secret Redaction (`CS-37`, `CS-54`, `CS-56`, `R19`)**: Enforces hard
//!   byte/count/timeout caps on subprocesses, diffs, journals, and changelogs, and scrubs
//!   credentials/tokens from diagnostics and output.

#![forbid(unsafe_code)]

pub mod changelog;
pub mod conventional;
pub mod diff;
pub mod error;
pub mod journal;
pub mod process;
pub mod safety;
pub mod tool;
pub mod vcs;

use std::sync::Arc;

pub use changelog::{
    CHANGELOG_FILENAME, ChangelogApplyReport, ChangelogBoundary, ChangelogCategory,
    ChangelogUpdate, MAX_CHANGELOG_BYTES, MAX_CHANGELOG_ENTRIES_PER_UPDATE,
    MAX_CHANGELOG_ITEM_BYTES, UnreleasedSection, apply_changelog_update,
    detect_changelog_boundaries, parse_unreleased_section,
};
pub use conventional::{
    CommitLintIssue, CommitLintPolicy, CommitLintReport, CommitPlan, ConventionalMessage,
    ConventionalType, HARD_MAX_SUBJECT_CHARS, LintSeverity, MAX_SCOPE_CHARS, MAX_SPLIT_COMMITS,
    MAX_SUBJECT_CHARS, MultiCommitResult, MultiCommitSplit, PlannedChangelogUpdate,
    compute_dependency_order, execute_multi_commit, lint_commit_message,
    lint_commit_message_with_policy,
};
pub use diff::{
    DEFAULT_PATCH_CONTEXT_LINES, DiffHunk, DiffRegion, FileDiff, HunkLine, HunkLineKind,
    HunkSelection, HunkSelectionError, HunkSpec, MAX_DIFF_FILES, MAX_HUNKS_PER_FILE,
    MAX_LCS_CELL_BUDGET, MAX_PARSED_DIFF_BYTES, ParsedDiff, build_selective_patch,
    compute_changed_regions, format_text_patch, join_patches, parse_unified_diff,
    select_file_hunks, validate_hunk_selections,
};
pub use error::{GitToolError, MAX_ERROR_DIAGNOSTIC_BYTES, REDACTED_SECRET_MARKER, scrub_secrets};
pub use journal::{
    AgentSelectivePlan, AttributedHunk, AttributedOp, ChangeInput, ChangeJournal, ChangeOpKind,
    ChangeRecord, ChangeRecordId, FileAttribution, MAX_JOURNAL_FILE_BYTES, MAX_JOURNAL_RECORDS,
    MAX_JOURNAL_SNAPSHOT_BYTES, OwnershipStatus,
};
use oms_contracts::{ContractSlot, TrustClass};
use oms_sdk::{RpcToolServer, default_handshake_info};
use oms_wire::{WireLimits, proto::HandshakeInfo};
pub use process::{
    CommandOutput, CommandRunner, CommandSpec, DEFAULT_COMMAND_TIMEOUT, DEFAULT_MAX_CAPTURE_BYTES,
    HARD_MAX_CAPTURE_BYTES, MAX_COMMAND_TIMEOUT, NON_INTERACTIVE_ENV_VARS, RawCommandOutput,
    STRIPPED_AMBIENT_ENV_VARS, TokioCommandRunner,
};
pub use safety::{
    AgentId, AuthorIdentity, BranchName, CommitOid, MAX_AGENT_ID_LEN, MAX_AUTHOR_FIELD_LEN,
    MAX_BRANCH_NAME_LEN, MAX_COMMIT_MESSAGE_BYTES, MAX_OID_LEN, MAX_REVISION_SPEC_LEN,
    RevisionSpec, SafeRepoPath, resolve_workspace_subdir, validate_commit_message_bytes,
    validate_non_flag_token,
};
pub use tool::{
    DEFAULT_MAX_OUTPUT_BYTES, GIT_PROGRAM_HANDLE, GIT_TOOL_ID, GitTool, GitToolConfig,
    HARD_MAX_OUTPUT_BYTES, JJ_PROGRAM_HANDLE, VCS_INDEX_LOCK_KEY, WORKSPACE_ROOT_HANDLE,
};
pub use vcs::{
    BranchAction, BranchInfo, BranchResult, CommitRequest, CommitResult, DEFAULT_LOG_LIMIT,
    DiffRequest, DiffResult, GitBackend, JjBackend, JjBookmarkAction, LogEntry, LogRequest,
    MAX_DIFF_CONTEXT_LINES, MAX_LOG_LIMIT, MAX_PATHS_PER_REQUEST, StageHunksResult, StatusEntry,
    StatusReport, StatusRequest, StatusSummary, VcsBackend, VcsDiscovery, VcsExecutionConfig,
    VcsFeature, VcsKind, VcsPreference, build_jj_bookmark_args, build_jj_commit_args,
    build_jj_diff_args, build_jj_log_args, build_jj_status_args, detect_vcs_in_boundary,
    parse_git_branches, parse_git_log, parse_git_status_porcelain_z, parse_jj_bookmarks,
    parse_jj_log, parse_jj_status,
};

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-git";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-git`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this tool module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

/// Build the RPC [`HandshakeInfo`] advertised by `oms-tool-git`.
pub fn handshake_info(limits: &WireLimits) -> HandshakeInfo {
    default_handshake_info(
        MODULE_ID,
        MODULE_VERSION,
        TrustClass::ConfinedNative,
        &[ContractSlot::Tool],
        limits,
    )
}

/// Build a ready-to-serve [`RpcToolServer`] hosting [`GitTool`].
pub fn build_rpc_server(config: GitToolConfig) -> Result<RpcToolServer, GitToolError> {
    let limits = WireLimits::default();
    let tool = Arc::new(GitTool::new(config)?);
    Ok(RpcToolServer::new(handshake_info(&limits))
        .with_limits(limits)
        .with_tool(tool))
}

#[cfg(test)]
mod manifest_tests {
    use oms_contracts::{CapabilitySpec, ModuleManifest, ModuleTransport, ResourceHandleId};

    use super::*;

    #[test]
    fn embedded_module_manifest_parses_and_declares_non_network_vcs_capabilities() {
        let manifest = ModuleManifest::from_toml_str(module_manifest_toml()).unwrap();
        manifest.check_host_compatibility().unwrap();
        assert_eq!(manifest.module_id.as_str(), MODULE_ID);
        assert_eq!(manifest.publisher_id.as_str(), PUBLISHER_ID);
        assert_eq!(manifest.trust_class, TrustClass::ConfinedNative);
        assert_eq!(manifest.transport, ModuleTransport::NativeRpcStdio);
        assert!(manifest.entrypoint.is_some());

        let limits = WireLimits::default();
        let info = handshake_info(&limits);
        assert_eq!(
            info.trust_class,
            default_handshake_info(
                MODULE_ID,
                MODULE_VERSION,
                TrustClass::ConfinedNative,
                &[ContractSlot::Tool],
                &limits
            )
            .trust_class
        );

        let caps = &manifest.interfaces[0].capabilities;
        assert!(caps.contains(&CapabilitySpec::ProcessSpawn {
            allowed_program_handles: vec![
                ResourceHandleId::new(GIT_PROGRAM_HANDLE).unwrap(),
                ResourceHandleId::new(JJ_PROGRAM_HANDLE).unwrap(),
            ],
            allow_network: false,
        }));
    }
}
