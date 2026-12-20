# GitHub setup for maintainers

These are setup steps for the repository after publication. This file does not
indicate that any GitHub settings have been applied.

1. Enable Issues and add a few scoped issues with clear acceptance criteria.
2. Run the existing CI workflow on a pull request and check its results on both
   supported platforms. Under Settings > Rules > Rulesets, protect `main` with
   pull requests, successful CI checks, and restrictions on force pushes and
   deletion. Require an approving review when another maintainer is available;
   requiring one while working alone can block the maintainer's own pull requests.
3. Under Settings > Actions > General, choose an approval policy for workflow
   runs from external contributors. Keep workflow token permissions minimal and
   review workflow changes. Do not execute untrusted pull request code on the
   self-hosted release runner. The manually dispatched release workflow needs a
   separately provisioned runner; it is not a normal pull request check.
4. Enable private vulnerability reporting and verify the Security tab offers a
   private reporting path. Establish a private contact channel for conduct
   reports and update the code of conduct with it when available.
5. Review the source and Git history intended for publication, then follow the
   [release candidate procedure](../docs/verification/release-candidate.md) for
   the exact release revision. Publishing and configuring the repository are
   separate actions.
