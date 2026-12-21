# Security Policy

## Supported Versions

Security fixes are applied to the latest release only. Older releases are not patched.

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub's
[private vulnerability reporting](https://github.com/briar-systems/smll/security/advisories/new)
rather than opening a public issue.

smll reads files other people publish: safetensors and native checkpoints, model configurations, tokenizer vocabularies, IDX datasets and audio. A malformed file that makes a loader crash, hang, or read or write out of bounds is a vulnerability and is welcome as a report.

Expect an acknowledgement within a few days. If the report is confirmed we will
prepare a fix and coordinate disclosure with you. If it is declined we will
explain why.
