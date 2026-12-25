//! Isolated temporary-index selective commits and fail-closed shared-index reconciliation
//! for [`GitBackend`].

use std::path::{Path, PathBuf};

use oms_sdk::CancelSignal;

use super::GitBackend;
use crate::{
    diff::{join_patches, parse_unified_diff},
    error::{GitToolError, scrub_secrets},
    safety::{SafeRepoPath, validate_commit_message_bytes},
    vcs::{CommitRequest, CommitResult, VcsKind},
};

impl GitBackend {
    /// Commit ONLY `patch_text` on top of `HEAD` using an isolated temporary `GIT_INDEX_FILE`.
    ///
    /// Preserves any unrelated staged or unstaged developer changes in the shared index and
    /// working tree without sweeping them into the agent's commit! Fails closed BEFORE moving
    /// `HEAD` if the shared index contains conflicting staged edits (`CS-33`, `CS-34`).
    pub async fn commit_isolated_patch(
        &self,
        patch_text: &str,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        self.commit_isolated_patch_with_paths(patch_text, &[], request, cancel)
            .await
    }

    /// Internal variant of [`Self::commit_isolated_patch`] supporting whole binary paths alongside
    /// unified text patches.
    pub(crate) async fn commit_isolated_patch_with_paths(
        &self,
        patch_text: &str,
        extra_whole_paths: &[SafeRepoPath],
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitResult, GitToolError> {
        validate_commit_message_bytes(&request.message)?;
        if let Some(author) = &request.author {
            author.validate()?;
        }
        self.verify_paths_in_workspace(extra_whole_paths)?;
        let has_patch = !patch_text.trim().is_empty();
        if !has_patch && extra_whole_paths.is_empty() && !request.allow_empty {
            return Err(GitToolError::PatchError {
                message: "isolated selective patch is empty; nothing to commit".to_owned(),
            });
        }

        // Validate `--git-dir` strictly inside the workspace boundary and ensure it is a real dir.
        let git_dir_out = self
            .run_read(
                vec!["rev-parse".to_owned(), "--git-dir".to_owned()],
                None,
                cancel.clone(),
            )
            .await?
            .into_checked("git")?;
        let raw_git_dir = git_dir_out.stdout.trim();
        if raw_git_dir.is_empty() {
            return Err(GitToolError::NotARepository);
        }
        let git_dir_candidate = if Path::new(raw_git_dir).is_absolute() {
            PathBuf::from(raw_git_dir)
        } else {
            self.boundary.as_path().join(raw_git_dir)
        };
        let contained_git_dir = self.boundary.resolve(&git_dir_candidate)?;
        let git_dir_meta = std::fs::symlink_metadata(&contained_git_dir.absolute)
            .map_err(|error| GitToolError::io("inspecting git directory", &error))?;
        if git_dir_meta.file_type().is_symlink() || !git_dir_meta.is_dir() {
            return Err(GitToolError::workspace_escape(
                "resolved git directory is not a real directory inside workspace boundary",
            ));
        }

        // Preflight shared-index reconciliation BEFORE mutating HEAD so conflicting staged edits
        // fail closed cleanly instead of leaving a staged reversion in `.git/index` (`CS-33`).
        let patches_to_reconcile = if has_patch {
            self.plan_shared_index_reconciliation(patch_text, cancel.clone())
                .await?
        } else {
            Vec::new()
        };

        let temp_dir = tempfile::Builder::new()
            .prefix(".oms-selective-")
            .tempdir_in(&contained_git_dir.absolute)
            .map_err(|error| GitToolError::io("creating isolated index directory", &error))?;
        let temp_index = temp_dir.path().join("index");
        let temp_index_str = temp_index.to_string_lossy().into_owned();
        let index_env = vec![("GIT_INDEX_FILE".to_owned(), temp_index_str)];

        if let Some(head) = self.head_oid(cancel.clone()).await? {
            let _ = self
                .run_write(
                    vec!["read-tree".to_owned(), head.as_str().to_owned()],
                    None,
                    index_env.clone(),
                    cancel.clone(),
                )
                .await?
                .into_checked("git")?;
        }
        if has_patch {
            let _ = self
                .run_write(
                    vec![
                        "apply".to_owned(),
                        "--cached".to_owned(),
                        "--whitespace=nowarn".to_owned(),
                        "-".to_owned(),
                    ],
                    Some(patch_text.as_bytes().to_vec()),
                    index_env.clone(),
                    cancel.clone(),
                )
                .await?
                .into_checked("git")?;
        }
        if !extra_whole_paths.is_empty() {
            let mut add_args = vec!["add".to_owned(), "-A".to_owned(), "--".to_owned()];
            for path in extra_whole_paths {
                add_args.push(path.as_str().to_owned());
            }
            let _ = self
                .run_write(add_args, None, index_env.clone(), cancel.clone())
                .await?
                .into_checked("git")?;
        }

        let mut commit_args = vec!["commit".to_owned(), "--file=-".to_owned()];
        if request.allow_empty {
            commit_args.push("--allow-empty".to_owned());
        }
        if request.amend {
            commit_args.push("--amend".to_owned());
        }
        if request.no_verify {
            commit_args.push("--no-verify".to_owned());
        }
        let mut commit_env = index_env;
        if let Some(author) = &request.author {
            commit_args.push(format!("--author={}", author.format_git_author()));
            commit_env.push(("GIT_COMMITTER_NAME".to_owned(), author.name.clone()));
            commit_env.push(("GIT_COMMITTER_EMAIL".to_owned(), author.email.clone()));
        }
        let _ = self
            .run_write(
                commit_args,
                Some(request.message.as_bytes().to_vec()),
                commit_env,
                cancel.clone(),
            )
            .await?
            .into_checked("git")?;

        // Reconcile the shared index and fail loudly if reconciliation fails (`CS-33`).
        if !patches_to_reconcile.is_empty() {
            let reconcile_patch = join_patches(&patches_to_reconcile);
            let reconcile_out = self
                .run_write(
                    vec![
                        "apply".to_owned(),
                        "--cached".to_owned(),
                        "--whitespace=nowarn".to_owned(),
                        "-".to_owned(),
                    ],
                    Some(reconcile_patch.into_bytes()),
                    Vec::new(),
                    cancel.clone(),
                )
                .await?;
            if reconcile_out.exit_code != 0 {
                return Err(GitToolError::StagingConflict {
                    message: format!(
                        "shared index reconciliation failed after isolated commit: {}",
                        scrub_secrets(reconcile_out.stderr.trim())
                    ),
                });
            }
        }
        if !extra_whole_paths.is_empty() {
            let mut add_args = vec!["add".to_owned(), "-A".to_owned(), "--".to_owned()];
            for path in extra_whole_paths {
                add_args.push(path.as_str().to_owned());
            }
            let _ = self
                .run_write(add_args, None, Vec::new(), cancel.clone())
                .await?
                .into_checked("git")?;
        }

        let oid = self.head_oid(cancel.clone()).await?;
        let files = self
            .committed_files_for_head(cancel)
            .await
            .unwrap_or_default();
        let subject = request
            .message
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
            .to_owned();
        Ok(CommitResult {
            backend: VcsKind::Git,
            oid,
            subject,
            files,
        })
    }

    /// Check each file section of `patch_text` against the shared `.git/index` before committing.
    ///
    /// - If forward `--cached --check` succeeds, the section needs forward reconciliation after
    ///   `HEAD` advances.
    /// - If reverse `--cached --reverse --check` succeeds, the exact section is already staged in
    ///   the shared index (e.g. from a prior `stage_hunks`) and needs no re-application.
    /// - If neither succeeds, the shared index holds conflicting staged edits -> fail closed!
    async fn plan_shared_index_reconciliation(
        &self,
        patch_text: &str,
        cancel: CancelSignal,
    ) -> Result<Vec<String>, GitToolError> {
        let parsed = parse_unified_diff(patch_text)?;
        let mut to_reconcile = Vec::with_capacity(parsed.files.len());

        for file in &parsed.files {
            if file.is_binary {
                continue;
            }
            let forward = self
                .run_write(
                    vec![
                        "apply".to_owned(),
                        "--cached".to_owned(),
                        "--check".to_owned(),
                        "--whitespace=nowarn".to_owned(),
                        "-".to_owned(),
                    ],
                    Some(file.raw.as_bytes().to_vec()),
                    Vec::new(),
                    cancel.clone(),
                )
                .await?;
            if forward.exit_code == 0 {
                to_reconcile.push(file.raw.clone());
                continue;
            }

            let reverse = self
                .run_write(
                    vec![
                        "apply".to_owned(),
                        "--cached".to_owned(),
                        "--reverse".to_owned(),
                        "--check".to_owned(),
                        "--whitespace=nowarn".to_owned(),
                        "-".to_owned(),
                    ],
                    Some(file.raw.as_bytes().to_vec()),
                    Vec::new(),
                    cancel.clone(),
                )
                .await?;
            if reverse.exit_code == 0 {
                continue;
            }

            return Err(GitToolError::StagingConflict {
                message: format!(
                    "shared index contains staged edits conflicting with isolated commit for `{}`",
                    file.path
                ),
            });
        }

        Ok(to_reconcile)
    }
}
