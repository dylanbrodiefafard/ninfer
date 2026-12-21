# Candidate 4: held-out record queue

From the `deepseek-1214-c4exp` worktree, after production stops:

```sh
out/tmp-vw/c4exp/launch.sh
# Or set a hard stop at the end of the GPU window:
out/tmp-vw/c4exp/launch.sh --until '03:00'
```

`--unit UNIT` selects one unit. `--check` validates the staged inputs with devices hidden and
without taking GPU locks. Do not use `chrt --idle` for the GPU launch; the worker sets nice −5.
The launcher requires the existing ATTR/measure worktrees and installed measurement venv. The
frozen held-out split and original analysis helper are staged under `PI_WORKER_ROOT/c4exp/inputs`.
The launcher takes both shared GPU locks without waiting, requires both the 5090 and KFD compute
clients to be idle, and checks 45 GiB of available host RAM before each unit.

| Order | Unit | Independently changed arms | RTX 5090 estimate |
|---|---|---|---:|
| 1 | `codec` | IQ2_XS/IQ2_XS and source MXFP4, separately for each nominated record | 19–23 min |
| 2 | `promote-18` | Restore one missing slot, at source MXFP4 | 20–24 min |
| 3 | `promote-19` | Restore one missing slot, at source MXFP4 | 20–24 min |
| 4 | `protect` | Remove each protected slot separately, without changing other weights | 26–31 min |
| 5 | `pm11` | Source gate/up, source down, and both, separately for each codec-test record | 20–24 min |

Estimates scale the historical ATTR §2.4 layer loads and forward times by held-out replay
work and post-branch arm counts. Total: about 105–126 minutes, not including a wait for production.
Cold reads and compiler caches can move the estimate. A stopped run can be relaunched with a
new deadline: the launcher skips complete units, resumes reporting if the forward was published,
and repeats only an interrupted forward. Raw scores, per-unit reports, logs, and caches stay
under `PI_WORKER_ROOT/c4exp/`.

All comparisons use the exact ATTR W0 artifact and held-out served-replay rows. The existing
ATTR runner recomputes downstream attention/index state and expert routes for each intervention.
Each unit reruns W0 and a packed null; Full and perturbed-Full are the archived comparators for
these same rows. The report applies ATTR's session-bootstrap recovery to `rows/tc` and
`rows/eos`, with a fresh null floor and paired absolute-gap differences in nats per row. An
IQ substitute should show resolved positive gain and an upper paired loss bound no greater
than the null floor, on both metrics, before calling the native benefit retained.

The IQ arms reuse the calibrated B diagnostic IQ2_XS planes, leaving the already-XS gate/up
plane in W0 untouched where only down is raised. Both missing slots lack observed donor
calibration rows, so the promotion units test native admission, not admission at matched
precision. PM11 mixes source and W0 projections only in the reference calculation: it does not
construct a hybrid packed artifact or qualify a production path. Protection results apply to
the held-out decision rows, not to production loop incidence.
