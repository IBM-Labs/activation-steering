# Reproducibility

The source and dependency environment from before the CVE updates are preserved in
[`reproducibility-before-cve-updates-2026-12-20`](https://github.com/IBM-Labs/activation-steering/tree/reproducibility-before-cve-updates-2026-12-20)
at commit `3bf2cc2d525aebb19b20745a224ce48126cc0fc3`.

To check out that snapshot:

```bash
git switch --detach reproducibility-before-cve-updates-2026-12-20
```

The following notice applies to the tagged research snapshot.

## Frozen Research Artifact

⚠️ This repository is preserved solely for **academic research, reference, and reproducibility** of the published experimental results.
Dependency versions are intentionally retained to preserve the original experimental environment and may contain known security vulnerabilities.
This repository is **NOT** intended for _production use, deployment, or active development_.
Users should execute the code only in isolated, controlled research environments.
