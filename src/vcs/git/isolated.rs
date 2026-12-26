//! Isolated temporary-index selective commits and fail-closed shared-index reconciliation
//! for [`GitBackend`].

use std::path::Path;

use oms_sdk::CancelSignal;

use super::GitBackend;
use crate::{
    diff::{join_patches, parse_unified_diff},
    error::{GitToolError, scrub_secrets},
    safety::{CommitOid, SafeRepoPath, validate_commit_message_bytes},
    vcs::{CommitRequest, CommitResult, VcsKind},
};

/// Entries of the Git directory that exist only while the named operation is unfinished.
const UNFINISHED_OPERATION_FILES: [(&str, &str); 4] = [
    ("MERGE_HEAD", "merge"),
    ("rebase-merge", "rebase"),
    ("rebase-apply", "rebase"),
    ("sequencer", "cherry-pick or revert"),
];

/// What an isolated commit builds on.
struct CommitBase {
    /// Commit that `HEAD` must still name when the new commit takes its place.
    head: Option<CommitOid>,
    parents: Vec<CommitOid>,
    /// Author of the amended commit. Empty for a new commit.
    author_env: Vec<(String, String)>,
}

fn subject_of(message: &str) -> &str {
    message.lines().next().unwrap_or_default().trim()
}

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
        if has_patch {
            self.validate_unified_patch_safety(patch_text)?;
        }

        // Validate `--git-dir` inside the workspace boundary or as a bidirectionally verified
        // linked Git worktree admin directory.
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
        let verified_git_dir = self.resolve_verified_git_dir(raw_git_dir)?;
        self.ensure_no_unfinished_operation(&verified_git_dir, cancel.clone())
            .await?;
        let base = self.commit_base(request.amend, cancel.clone()).await?;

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
            .tempdir_in(&verified_git_dir)
            .map_err(|error| GitToolError::io("creating isolated index directory", &error))?;
        let temp_index = temp_dir.path().join("index");
        let temp_index_str = temp_index.to_string_lossy().into_owned();
        let index_env = vec![("GIT_INDEX_FILE".to_owned(), temp_index_str)];

        if let Some(head) = &base.head {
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

        let tree = self
            .run_write(
                vec!["write-tree".to_owned()],
                None,
                index_env,
                cancel.clone(),
            )
            .await?
            .into_checked("git")?;
        let commit = self
            .create_commit(tree.stdout.trim(), &base, request, cancel.clone())
            .await?;
        let skipped = self
            .skipped_commit_steps(request.no_verify, cancel.clone())
            .await?;

        if cancel.is_cancelled() {
            return Err(GitToolError::Cancelled);
        }

        // From here on nothing may be cancelled: with `HEAD` moved but the shared index not yet
        // updated, the user's next commit would revert this one.
        self.move_head(&commit, base.head.as_ref(), request).await?;
        self.reconcile_shared_index(&patches_to_reconcile, extra_whole_paths)
            .await?;

        let files = self
            .committed_files(commit.as_str(), CancelSignal::never())
            .await
            .unwrap_or_default();
        Ok(CommitResult {
            backend: VcsKind::Git,
            oid: Some(commit),
            subject: subject_of(&request.message).to_owned(),
            files,
            skipped,
        })
    }

    /// Refuse while a merge, rebase, cherry-pick, or revert is unfinished. A commit made from
    /// `HEAD` plus a few files would drop the other side of that operation.
    async fn ensure_no_unfinished_operation(
        &self,
        git_dir: &Path,
        cancel: CancelSignal,
    ) -> Result<(), GitToolError> {
        let mut unfinished = UNFINISHED_OPERATION_FILES
            .iter()
            .find(|(entry, _)| git_dir.join(entry).exists())
            .map(|(_, operation)| *operation);

        // Unlike `MERGE_HEAD`, these are ordinary refs, which need not be files.
        for (reference, operation) in [
            ("CHERRY_PICK_HEAD", "cherry-pick"),
            ("REVERT_HEAD", "revert"),
        ] {
            if unfinished.is_none()
                && self
                    .resolve_optional_commit(reference, cancel.clone())
                    .await?
                    .is_some()
            {
                unfinished = Some(operation);
            }
        }

        match unfinished {
            None => Ok(()),
            Some(operation) => Err(GitToolError::StagingConflict {
                message: format!(
                    "a {operation} is in progress; finish or abort it before committing selected changes"
                ),
            }),
        }
    }

    /// Read what the new commit builds on, once, so that every later step uses the same `HEAD`.
    async fn commit_base(
        &self,
        amend: bool,
        cancel: CancelSignal,
    ) -> Result<CommitBase, GitToolError> {
        let head = self.head_oid(cancel.clone()).await?;
        if !amend {
            return Ok(CommitBase {
                parents: head.iter().cloned().collect(),
                author_env: Vec::new(),
                head,
            });
        }

        let Some(amended) = head else {
            return Err(GitToolError::unsafe_input(
                "amend",
                "there is no commit to amend yet",
            ));
        };
        let details = self
            .run_read(
                vec![
                    "log".to_owned(),
                    "--max-count=1".to_owned(),
                    "--no-color".to_owned(),
                    "--date=raw".to_owned(),
                    "--format=%P%x1f%an%x1f%ae%x1f%ad".to_owned(),
                    amended.as_str().to_owned(),
                    "--".to_owned(),
                ],
                None,
                cancel,
            )
            .await?
            .into_checked("git")?;
        let mut fields = details.stdout.trim_end_matches('\n').split('\x1f');
        let parents = fields
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .map(CommitOid::parse)
            .collect::<Result<Vec<_>, _>>()?;
        let author_env = ["GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_AUTHOR_DATE"]
            .into_iter()
            .zip(fields)
            .map(|(name, value)| (name.to_owned(), value.to_owned()))
            .collect();

        Ok(CommitBase {
            head: Some(amended),
            parents,
            author_env,
        })
    }

    /// Create the commit object. Nothing refers to it until [`Self::move_head`].
    async fn create_commit(
        &self,
        tree: &str,
        base: &CommitBase,
        request: &CommitRequest,
        cancel: CancelSignal,
    ) -> Result<CommitOid, GitToolError> {
        if let ([parent], false) = (base.parents.as_slice(), request.allow_empty) {
            let parent_tree = self
                .run_read(
                    vec![
                        "rev-parse".to_owned(),
                        "--verify".to_owned(),
                        format!("{}^{{tree}}", parent.as_str()),
                    ],
                    None,
                    cancel.clone(),
                )
                .await?
                .into_checked("git")?;
            if parent_tree.stdout.trim() == tree {
                return Err(GitToolError::PatchError {
                    message: "the selected changes leave nothing to commit".to_owned(),
                });
            }
        }

        // `git commit` cleans the message up like this, `git commit-tree` does not.
        let message = self
            .run_write(
                vec!["stripspace".to_owned()],
                Some(request.message.as_bytes().to_vec()),
                Vec::new(),
                cancel.clone(),
            )
            .await?
            .into_checked("git")?;

        let mut args = vec!["commit-tree".to_owned(), tree.to_owned()];
        for parent in &base.parents {
            args.push("-p".to_owned());
            args.push(parent.as_str().to_owned());
        }
        args.extend(["-F".to_owned(), "-".to_owned()]);

        let mut identity_env = base.author_env.clone();
        if let Some(author) = &request.author {
            for role in ["AUTHOR", "COMMITTER"] {
                identity_env.push((format!("GIT_{role}_NAME"), author.name.clone()));
                identity_env.push((format!("GIT_{role}_EMAIL"), author.email.clone()));
            }
        }
        let created = self
            .run_write(
                args,
                Some(message.stdout.into_bytes()),
                identity_env,
                cancel,
            )
            .await?
            .into_checked("git")?;
        CommitOid::parse(created.stdout)
    }

    /// Point the current branch at `commit`, but only if it still is where the commit was built.
    async fn move_head(
        &self,
        commit: &CommitOid,
        expected: Option<&CommitOid>,
        request: &CommitRequest,
    ) -> Result<(), GitToolError> {
        let kind = match (expected, request.amend) {
            (None, _) => "commit (initial)",
            (Some(_), true) => "commit (amend)",
            (Some(_), false) => "commit",
        };
        let moved = self
            .run_write(
                vec![
                    "update-ref".to_owned(),
                    "-m".to_owned(),
                    format!("{kind}: {}", subject_of(&request.message)),
                    "HEAD".to_owned(),
                    commit.as_str().to_owned(),
                    // An empty old value means that the branch must not exist yet.
                    expected.map_or_else(String::new, |oid| oid.as_str().to_owned()),
                ],
                None,
                Vec::new(),
                CancelSignal::never(),
            )
            .await?;
        if moved.exit_code == 0 {
            return Ok(());
        }
        Err(GitToolError::StagingConflict {
            message: format!(
                "nothing was committed because the branch could not be moved: {}",
                scrub_secrets(moved.stderr.trim())
            ),
        })
    }

    /// Bring the committed changes into the shared index and fail loudly if that is impossible
    /// (`CS-33`).
    async fn reconcile_shared_index(
        &self,
        patches: &[String],
        whole_paths: &[SafeRepoPath],
    ) -> Result<(), GitToolError> {
        if !patches.is_empty() {
            let applied = self
                .run_write(
                    vec![
                        "apply".to_owned(),
                        "--cached".to_owned(),
                        "--whitespace=nowarn".to_owned(),
                        "-".to_owned(),
                    ],
                    Some(join_patches(patches).into_bytes()),
                    Vec::new(),
                    CancelSignal::never(),
                )
                .await?;
            if applied.exit_code != 0 {
                return Err(GitToolError::StagingConflict {
                    message: format!(
                        "shared index reconciliation failed after isolated commit: {}",
                        scrub_secrets(applied.stderr.trim())
                    ),
                });
            }
        }

        self.stage_paths(whole_paths, CancelSignal::never()).await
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
