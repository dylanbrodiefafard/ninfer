# Candidate 4: held-out record queue

Set `PI_WORKER_ROOT` to the private worker directory used to stage the ATTR panel. From this
worktree, after production stops:

```sh
nice -n -5 bash out/tmp-vw/c4exp/launch.sh --check   # CPU only; no GPU probes, locks, or result writes
nice -n -5 bash out/tmp-vw/c4exp/launch.sh --until 'tomorrow 03:00'
```

Before each unit, a separate process compiles and runs the replay's compiled kernels on small
inputs and compares them with their eager CPU results. It takes seconds, writes to the unit's log,
and stops the queue on failure. Its compiled graphs never enter the measured replay.

Omitting `--until` leaves the worker without a time-of-day cutoff. `--unit UNIT` selects one unit.
Apply niceness from the host shell as for PM6; the transient services use the user manager's
priority, not a negative `Nice=` property. Use cgroup v2 and the existing ATTR/measure worktrees
and measurement venv. Do not use `chrt --idle` for GPU work. The worker requires five
clean seconds on the 5090 and KFD and at least 45 GiB of host and applicable cgroup memory headroom.

## Production handoff

Run the production restart through this interlock under the same account and `PI_WORKER_ROOT`:

```sh
out/tmp-vw/c4exp/launch.sh --handoff -- PRODUCTION_COMMAND [ARG ...]
```

The production command must retain the inherited locks and must not reacquire them. The keeper
acquires the NVIDIA queue and shared GPU locks in that order. Both entry points create missing
lock files without replacing existing inodes, including when `/tmp` is empty after a reboot.
Before launch the keeper publishes the kernel boot ID, its identity, the driver PID/start
time/group, and the exact worker service. The worker submitter records its own PID identity under
the publication lock before calling `systemd-run`. The worker and its replay process inherit both
locked file descriptions. The locks remain held until the last holder exits, including during
service teardown after keeper death.
The service contains every descendant (including new process groups) and covers checks, replay,
and reporting. Normal teardown waits for the service and verifies GPU clearance before releasing
the keeper. The keeper's own lease ends no later than `--until` plus four minutes, or four minutes
from the last renewal without `--until`.

The handoff independently has a four-minute cutoff, including without `--until`. Its external
probes and service-control calls run under kill-on-timeout limits. It serializes clearance with
launch publication, stops the identified driver and submitter, and tries to settle the exact
worker scope before stopping the keeper. A missing, unreadable, invalid, or previous-boot record
confers no identity. In that case the interlock uses `fuser` on both lock files and stops only lock
users identified by the `ninfer-c4exp-` unit/cgroup prefix or the C4 launcher command line. After
acquiring both flocks it requires that `fuser` sees only the interlock on each file. The interlock
also checks for remaining C4 worker scopes and requires five clean seconds on the 5090 and KFD.
It retries manager query failures; if the queries remain unavailable, it requires independent lock
and GPU clearance and that no current-boot recorded PID is alive. A successful query reporting an
uncleared scope still blocks handoff. It transfers the locks to production only after clearance,
without requiring a successful scratchpad write. If clearance fails, it returns nonzero without
starting production. No production service configuration is modified by the launcher.

If the systemd user manager is unavailable and handoff stalls, list users of both lock files:

```sh
fuser /tmp/ninfer-gpu-queue.lock /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
```

Check each PID's cgroup or command line. Kill only confirmed C4 PIDs (`ninfer-c4exp-` unit/cgroup
or this launcher's path), then retry `--handoff`. Do not use `fuser -k` or remove the lock files.

## Units and resume

| Order | Unit | Independently changed arms | RTX 5090 estimate |
|---|---|---|---:|
| 1 | `codec` | IQ2_XS/IQ2_XS and source MXFP4, separately for each nominated record | 19–23 min |
| 2 | `promote-18` | Restore one missing slot, at source MXFP4 | 20–24 min |
| 3 | `promote-19` | Restore one missing slot, at source MXFP4 | 20–24 min |
| 4 | `protect` | Remove each protected slot separately, without changing other weights | 26–31 min |
| 5 | `downstream-ablation` | Source gate/up, source down, and both, separately for each codec-test record | 20–24 min |

Estimates scale the historical ATTR §2.4 layer loads and forward times by held-out replay work
and post-branch arm counts. Total: about 105–126 minutes, excluding cold-start variation. Private
logs are at `PI_WORKER_ROOT/c4exp/<unit>.log`; results are under `results/<unit>/<receipt-sha256>/`.
The raw result and report carry the same run and unit receipt; the report also binds the exact raw
result. Relaunch validates inputs and results even on a complete skip. A changed valid identity starts
that unit in a fresh directory; an input that violates an admitted pack, source, donor or archived
comparator seal is rejected, not rebound. The implementation identity includes the harness and
reference commits and SHA-256 of the exact project Python source bytes compiled for the unit,
including the bootstrap and the imported reference stack. These imports bypass cached bytecode.
Incomplete reporting can resume from valid raw scores.

The private `inputs/archive-seal.json` ties the already-reviewed archived Full/noise results to
its exact manifest and token sidecars. Its `reference` and `manifest` entries are SHA-256 of the
original files; `tokens` is SHA-256 of the compact JSON array of `[sequence name, token-file SHA-256]`
pairs in archived result order after applying `inputs/sessions.txt`. This is admission evidence for
that archive, not a seal to regenerate from changed inputs. `inputs/analyze.py` is the original
ATTR bootstrap helper and is bound by its contents. The worker verifies existing W0/B pack seals
and the canonical source checkpoint's sealed per-file SHA-256s, without rehashing the multi-hundred-GB
checkpoint. The IQ donor file is hashed through the same open descriptor used to extract the
bound, ordered source-ID slices; its SHA-256 and per-projection digests are in the codec unit receipt.

All arms recompute downstream attention/index state and expert routes on the same held-out rows.
Each unit reruns W0 and a packed null; Full and perturbed-Full are the archived comparators. Reports
use ATTR's session-bootstrap recovery on `rows/tc` and `rows/eos`, a fresh null floor and paired
absolute-gap differences. The IQ raises leave W0 gate/up untouched where only down is raised. The
promotion units test native admission, not matched precision. Protection is a held-out decision-row
ablation, not an estimate of production loop incidence.

**PM11 disposition:** `downstream-ablation` is the native-vs-W0 downstream precursor in
[the selection plan](../../../plans/deepseek-1214-c4-selection.md), not the PM11 projection probe.
The later `pm11-projection-probes` unit is not in this queue. It must measure the frozen-input
XXS/XS and source MXFP4 projection factorials, relative RMSE against clamped SwiGLU, sink-channel
and gradient-dot-output effects at held-out decision and loop-entry rows before PM11 is proposed.
