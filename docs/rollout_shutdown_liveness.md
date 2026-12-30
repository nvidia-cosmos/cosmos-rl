# Rollout heartbeat lifetime during shutdown

Normal STOP, final synchronous/colocated broadcast and deferred weight-sync
shutdown stop the main loop without stopping heartbeat liveness. The worker
retains heartbeats while joining owned helpers and releasing engine/simulator
resources, then makes the existing single bounded best-effort unregister request.
A `finally` path stops and joins the heartbeat even when engine cleanup or
unregister raises. Shutdown is idempotent; the async scheduler remains the owner
of its engine teardown.

Liveness during cleanup is finite. Before payload-server or engine teardown, a shared
monotonic deadline grants one `COSMOS_HEARTBEAT_TIMEOUT` interval (at least one
second), without renewing it between cleanup phases. The separate heartbeat process observes that deadline; if cleanup is
stuck, it stops heartbeats rather than indefinitely presenting the worker as
live. This is not successful cleanup, transport recovery or process termination;
the controller's normal expiration and finite job limit remain the fallback.
Heartbeat requests try each controller address once, checking the stop flag and
grace before every attempt. The periodic heartbeat loop supplies retries, not
the operational request backoff chain. An already-issued HTTP request retains
its bounded timeout; it cannot be recalled. Parent-death cleanup remains armed.

Terminal weight-sync failure still stops heartbeats immediately. The clean
shutdown path never clears/restarts a heartbeat stopped by such a fault.

`tests/test_rollout_heartbeat_shutdown.py` uses the actual heartbeat subprocess
and HTTP client to verify liveness through controlled cleanup and independent
grace expiration. `tests/test_vla_shutdown.py` covers ordering, idempotence and
exception paths; `tests/test_simulator_shutdown.py` covers real owned-child
kill/reap behavior. These are lifetime tests, not simulator numerical changes.

## Failed work: log first, optional exit deadline

When `work()` fails, the rollout worker logs the failure before it runs
teardown, then re-raises it after teardown. A teardown step that blocks
therefore cannot hide the root cause.

Teardown itself does not terminate the process. A deployment that has no use
for a failed replica can set `rollout.failure_exit_timeout_s` (seconds, default
unset). The worker then arms a daemon timer before teardown. If the process is
still alive when the timer expires, the timer logs an error and calls
`os._exit(1)`. The timer is never cancelled, so it also bounds distributed
teardown after `handle_shutdown`. It has no effect on a clean shutdown.

`tests/test_rollout_failure_exit.py` covers the log order and the exit deadline.
