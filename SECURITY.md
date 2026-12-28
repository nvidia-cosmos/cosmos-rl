# Security policy

Report potential vulnerabilities through the [NVIDIA security reporting form](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).
Keep sensitive details and credentials out of public issues and pull requests.

## Distributed training

- Restrict controller, reward, Redis and worker traffic to the processes in the
  same job. Verify network isolation between jobs, including on shared hosts.
  For shared services, authenticate clients and restrict access to the backend.
- Workers receive configuration from the controller. Supply credentials through
  the runtime's secret manager and keep them out of configuration files, URLs
  and logs. Metadata filtering cannot identify every custom secret.
- Limit access to job logs, snapshots and coordination data. Monitor Redis
  memory usage and failed writes. Grant containers only the permissions and
  writable directories the job needs.

## Checkpoints and evaluation

Resume only from checkpoints produced and stored by trusted parties. Verify
their provenance before loading them. Prefer tensor-only formats for external
weights when supported.

Treat model outputs as untrusted. Run evaluators that execute generated code
or expressions in an isolated environment without production credentials,
network access or writable mounts shared with training. If isolation is
unavailable, use an evaluator that does not execute the outputs.
