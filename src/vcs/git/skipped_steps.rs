//! Finds the parts of the user's own `git commit` that a hardened commit leaves out.

use oms_sdk::CancelSignal;

use super::GitBackend;
use crate::{
    error::GitToolError,
    process::{CommandOutput, CommandSpec},
};

/// Hooks that `git commit` runs, and whether `--no-verify` skips them too.
const COMMIT_HOOKS: [(&str, bool); 4] = [
    ("pre-commit", true),
    ("prepare-commit-msg", false),
    ("commit-msg", true),
    ("post-commit", false),
];

impl GitBackend {
    /// One line for each step that is configured here but that this crate never runs: hooks,
    /// because the repository controls them, and signing, because it can wait for a passphrase.
    pub(super) async fn skipped_commit_steps(
        &self,
        no_verify: bool,
        cancel: CancelSignal,
    ) -> Result<Vec<String>, GitToolError> {
        let mut skipped = Vec::new();

        let hooks_dir = self
            .query_own_config(&["rev-parse", "--git-path", "hooks"], cancel.clone())
            .await?;
        if hooks_dir.exit_code == 0 {
            let hooks_dir = self.boundary.as_path().join(hooks_dir.stdout.trim());
            let hooks: Vec<&str> = COMMIT_HOOKS
                .iter()
                .filter(|(_, skipped_by_flag)| !(no_verify && *skipped_by_flag))
                .map(|(name, _)| *name)
                .filter(|name| hooks_dir.join(name).is_file())
                .collect();
            if !hooks.is_empty() {
                skipped.push(format!("Git hooks not run: {}", hooks.join(", ")));
            }
        }

        let signing = self
            .query_own_config(
                &["config", "--type=bool", "--get", "commit.gpgSign"],
                cancel,
            )
            .await?;
        if signing.stdout.trim() == "true" {
            skipped.push("commit not signed, although `commit.gpgSign` is set".to_owned());
        }

        Ok(skipped)
    }

    /// Run a query that starts no program, without the `-c` overrides that would hide the answer.
    async fn query_own_config(
        &self,
        args: &[&str],
        cancel: CancelSignal,
    ) -> Result<CommandOutput, GitToolError> {
        let args = args.iter().map(|arg| (*arg).to_owned()).collect();
        let spec = CommandSpec::new("git", self.boundary.as_path().to_path_buf(), args)
            .with_timeout(self.config.timeout)
            .with_max_capture_bytes(self.config.max_capture_bytes);
        self.runner.run(spec, cancel).await
    }
}
