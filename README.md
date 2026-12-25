# oms-tool-git

Opt-in native **Git** and **Jujutsu (`jj`)** VCS adapter, per-agent selective hunk staging engine, and agentic Conventional Commit workflow tool (`git`) for [OMS](https://github.com/Oh-My-Soup/oms-next).

## Capabilities

- **Unified `VcsBackend` (`git` + `jj`)**: Auto-detects `.jj` and `.git` repositories strictly inside the configured workspace boundary (preferring the deepest nested root, with explicit colocated workspace handling) and dispatches `status`, `diff`, `log`, `stage_hunks`, `commit`, `multi_commit`, `changelog`, and `branch` operations.
- **Unified Diff Hunk Parser & Selective Staging**: Pure-Rust unified diff parser and patch slicer (`parse_unified_diff`, `build_selective_patch`, `format_text_patch`) that recalculates hunk line offsets cleanly so an agent can stage and commit specific hunks (`HunkSpec::Indices`, `HunkSpec::LineRange`, `HunkSpec::All`) without disturbing unrelated edits.
- **Per-Agent `ChangeJournal` & Line Attribution**: Append-only change journal recording per-agent writes (`AgentId`, `SafeRepoPath`, `ContentDigest`, before/after snapshots) with line-level ownership classification (`Own`, `Other`, `Entangled`) so an agent stages and commits ONLY the lines and hunks it authored without sweeping unrelated developer edits.
- **Agentic Conventional Commit Planner (`CS-60`)**: Strict RFC-0002 `CS-60` commit-message linter (`feat`, `fix`, `perf`, `refactor`, `style`, `docs`, `test`, `ci`, `build`, `chore`), `CommitPlan`, topologically sorted `MultiCommitSplit` DAG planner/executor, and automatic heuristic diff splitting.
- **Keep-a-Changelog `CHANGELOG.md` Updater**: Workspace-confined boundary detection, `[Unreleased]` section parsing, deterministic category ordering (`Breaking Changes`, `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`), case-insensitive deduplication, and deletion support.
- **`GitTool` (`oms_sdk::Tool`)**: Structured JSON schema, dynamic read vs. write `invocation_capabilities` and `invocation_footprint`, bounded outputs, cooperative cancellation, and zero raw ANSI sequences.

## RFC-0001 / RFC-0002 Security Model

- **`#![forbid(unsafe_code)]`**: Zero `unsafe` anywhere in the crate (`CS-15`, `CS-64`).
- **Workspace Containment (`R13`)**: Every repository path is validated through `oms_contracts::RelativeResourcePath` and `oms_platform_fs_safe::WorkspaceBoundary`, rejecting absolute paths, `..` traversal, symlink escapes, backslashes, NUL bytes, control characters, and `.git`/`.jj` metadata directory writes.
- **Strict Flag-Injection Refusal (`R13`)**: Every path, revision spec, branch name, remote, and author field strictly refuses leading `-` values (preventing `--exec`, `--upload-pack`, `--output`, and similar option-injection attacks) in addition to `--` end-of-options separators on every subprocess invocation.
- **Hardened Non-Interactive Subprocess Execution (`CS-37`)**: Strips ambient `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`, `GIT_OBJECT_DIRECTORY`, `GIT_*_PATHSPECS`, and `LC_ALL`; pins `LC_MESSAGES=C`, `GIT_TERMINAL_PROMPT=0`, `GIT_ASKPASS=true`, `GIT_EDITOR=true`, and `SSH_ASKPASS=false`; enforces explicit byte caps and timeouts with `kill_on_drop(true)`.
- **Fail-Closed Secret Redaction (`CS-54`, `CS-56`, `R19`)**: Scrubs credentialed URL userinfo, bearer tokens, and common VCS personal access tokens from subprocess output and `Debug`/`Display` error surfaces.
- **No Network Capabilities**: The module manifest declares `allow_network = false`; all operations are strictly local to the authorized workspace.

## Development

Requires Rust 1.100.1 with `oms-contracts` and `oms-platform` checked out alongside this repository.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)
