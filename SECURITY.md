# Security policy

## Supported versions

This repository is a public showcase of a prototype. Security fixes, if any, land on the default branch.

## Reporting a vulnerability

Report suspected vulnerabilities through GitHub private vulnerability reporting on this repository, or by opening a GitHub issue that describes the impact without exploit details, payloads, or secrets.

Do not include credentials, private keys, customer data, or production identifiers in a report.

## Scope notes for this showcase

- Demo mode uses a synthetic device and labelled placeholder model output. Sample and synthetic data only.
- The HTTP API has no authentication. Bind it to localhost unless you add access control.
- Adapter artifacts are signed with a locally generated Ed25519 key under the runtime data directory. That key is not held in a KMS or transparency log.
- Current backends record an adapter id. They do not apply adapter weights at inference time.
- The audit log is hash-chained so later edits can be detected. It is not a substitute for access control or off-box log shipping.

Please do not file public issues that contain secrets or personal data.
