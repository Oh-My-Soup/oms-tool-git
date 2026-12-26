# oms-tool-git

Opt-in native **Git** and **Jujutsu (`jj`)** VCS adapter, per-agent selective hunk staging engine, and agentic Conventional Commit workflow tool (`git`) for [OMS](https://github.com/Oh-My-Soup/oms-next).

## Capabilities

- **Unified `VcsBackend` (`git` + `jj`)**: Auto-detects `.jj` and `.git` repositories strictly inside the configured workspace boundary (preferring the deepest nested root, but ignoring a `.jj` below a `.git` root unless Jujutsu is preferred, with explicit colocated workspace handling) and dispatches `status`, `diff`, `log`, `stage_hunks`, `commit`, `multi_commit`, `changelog`, and `branch` operations.
- **Unified Diff Hunk Parser & Selective Staging**: Pure-Rust unified diff parser and patch slicer (`parse_unified_diff`, `build_selective_patch`, `format_text_patch`) that recalculates hunk line offsets cleanly so an agent can stage and commit specific hunks (`HunkSpec::Indices`, `HunkSpec::LineRange`, `HunkSpec::All`) without disturbing unrelated edits.
- **Per-Agent `ChangeJournal` & Line Attribution**: Append-only change journal recording per-agent writes (`AgentId`, `SafeRepoPath`, `ContentDigest`, before/after snapshots) with line-level ownership classification (`Own`, `Other`, `Entangled`) so an agent stages and commits ONLY the lines and hunks it authored without sweeping unrelated developer edits. The `git` tool offers its `agent_id` field only when the host attaches a journal with `GitToolConfig::with_journal`.
- **Agentic Conventional Commit Planner (`CS-60`)**: Strict RFC-0002 `CS-60` commit-message linter (`feat`, `fix`, `perf`, `refactor`, `style`, `docs`, `test`, `ci`, `build`, `chore`), `CommitPlan`, topologically sorted `MultiCommitSplit` DAG planner/executor, and automatic heuristic diff splitting.
- **Keep-a-Changelog `CHANGELOG.md` Updater**: Workspace-confined boundary detection, `[Unreleased]` section parsing, deterministic category ordering (`Breaking Changes`, `Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, `Security`), case-insensitive deduplication, and deletion support.
- **`GitTool` (`oms_sdk::Tool`)**: Structured JSON schema, dynamic read vs. write `invocation_capabilities` and `invocation_footprint`, bounded outputs, cooperative cancellation, and zero raw ANSI sequences.

## RFC-0001 / RFC-0002 Security Model

- **`#![forbid(unsafe_code)]`**: Zero `unsafe` anywhere in the crate (`CS-15`, `CS-64`).
- **Workspace Containment (`R13`, `RFC-0002 §4.4.2`)**: Every repository path is validated through `oms_contracts::RelativeResourcePath` and `oms_platform_fs_safe::WorkspaceBoundary`, and every local file read/write executes through `oms_platform_fs_safe::ConfinedRoot` with explicit byte caps (`O_NOFOLLOW`/`openat2`/atomic rename), rejecting absolute paths, `..` traversal, symlink TOCTOU escapes, backslashes, NUL bytes, control characters, and `.git`/`.jj` metadata directory writes.
- **Strict Flag-Injection Refusal (`R13`)**: Every path, revision spec, branch name, and author identity strictly refuses leading `-` values (preventing `--exec`, `--upload-pack`, `--output`, and similar option-injection attacks), enforces `--` end-of-options separators even when path filters are empty, and uses inline `--message=<msg>` / `--file=-` arguments.
- **Hardened Clean-Environment Subprocess Execution (`CS-19`, `CS-37`, `CS-54`, `R19`)**: Spawns `git`/`jj` via `oms_confinement::spawn_clean_env` (`env_clear()` + minimal non-secret allowlist) and `oms_confinement::ProcessTree` for whole process-tree termination on timeout/cancellation/drop; pins `-c core.fsmonitor=false`, `-c core.untrackedCache=false`, `-c protocol.ext.allow=never`, `-c core.sshCommand=false`, `GIT_ALLOW_PROTOCOL=none`, `GIT_NO_LAZY_FETCH=1`, `LC_MESSAGES=C`, `GIT_TERMINAL_PROMPT=0`, and `GIT_ASKPASS=true`; and enforces explicit byte caps and timeouts.
- **User Config Applies, Repository Programs Do Not**: The user's global and system Git config stays active (identity, line endings, LFS and other filters, ignore file). Config inside the repository that names a program (`filter.*`, `merge.*.driver`, `hook.*.command`, LFS extensions and transfer agents) or sets `core.worktree` is refused. LFS uses only objects that are already present locally.
- **No Hooks, No Signing**: Commits run no Git hooks and are not signed. If the repository has commit hooks or `commit.gpgSign` is set, the result says so.
- **Selective Commits Stay Out of Unfinished Operations**: Committing selected files or hunks is refused during a merge, rebase, cherry-pick, or revert.
- **Fail-Closed Secret Redaction (`CS-54`, `CS-55`, `CS-56`, `R19`)**: Boundary-aware redaction scrubs credentialed URL userinfo, authorization headers, bearer/basic tokens, and VCS/cloud personal access tokens from errors and model-facing tool responses without mangling ordinary code identifiers or corrupting Git patches.
- **No Network Capabilities**: The module manifest declares `allow_network = false`; all operations are strictly local to the authorized workspace.

## Development

Requires Rust 1.100.1 with `oms-contracts` and `oms-platform` checked out alongside this repository.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)
