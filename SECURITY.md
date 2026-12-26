# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.13.x | Yes |
| < 0.13 | No |

Security fixes land on `main` and ship in a new patch release. Published tags are never moved.

## Reporting a vulnerability

Report vulnerabilities privately through [GitHub private vulnerability reporting](https://github.com/wookmin/performance-is-errthing/security/advisories/new). Do not open a public issue.

Please include:

- the affected version or commit, and how the skill was installed (plugin, personal skill, or command line)
- steps to reproduce from a clean checkout, with a minimal project layout if needed
- the boundary that is crossed, for example a file read outside the project root, a hidden or credential file read, a command run outside the allowlist, or an input value echoed into the report
- logs with tokens, keys, local paths, and private data redacted

You can expect an acknowledgment within 7 days. If a report is declined, the reply explains why: not reproducible, out of scope, or already fixed.

## Scope

The guarantees under test are listed in the [README security model](README.md#security-model): no reads outside the project root, no hidden or credential files, only allowlisted commands without a shell, and no input values or absolute paths in output. Findings that require an attacker who can already modify the analysis scripts are out of scope.
