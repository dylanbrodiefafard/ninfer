#!/usr/bin/env bash
set -euo pipefail

# Unattended ladder campaign for one model: a p-less temperature sweep, then the production
# sampler on the same items, each against its own ninfer-serve process, then the joined report.
#
# The sampler mode is a server flag, so the two phases cannot share a process. The config's
# `pless` and `preset` suites must share their seed, families, and round size, which makes them
# issue the same items in the same order; whatever part of each phase completes overlaps. A
# family the config leaves to placement is placed by the p-less phase, and the production phase
# runs from a copy of the config pinned to the levels that phase ran.
#
# Each phase is ended by SIGINT at its share of the time. The job is then `cancelled` with its
# trial log intact, and `ninfer-eval resume --run <dir>` continues it later.
#
# Environment:
#   NINFER_ARTIFACT    .ninfer file as the server sees it (required)
#   NINFER_SERVE       server command; may be a wrapper such as `docker run ... ninfer-serve`
#                      (default: build/apps/ninfer-serve). It must stay in the foreground and
#                      stop on SIGTERM.
#   NINFER_SERVE_FLAGS server flags shared by both phases (default: the recommended DFlash2
#                      configuration at twelve lanes)
#   NINFER_SERVE_STOP  optional command run after the server is signalled, for a wrapper that
#                      needs its own cleanup

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
eval_python="${repo_dir}/eval/.venv/bin/python"
port=18080

usage() {
    echo "usage: $0 --config FILE --hours H [--pless-share F]" >&2
    echo "  --config       ladder configuration with \`pless\` and \`preset\` suites" >&2
    echo "  --hours        total wall time for both phases, for example 9 or 8.5" >&2
    echo "  --pless-share  fraction of the time given to the p-less sweep (default 0.6)" >&2
}

config=""
hours=""
pless_share="0.6"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config) config="${2:-}"; shift 2 ;;
        --hours) hours="${2:-}"; shift 2 ;;
        --pless-share) pless_share="${2:-}"; shift 2 ;;
        *) usage; exit 2 ;;
    esac
done
if [[ -z "${config}" || -z "${hours}" ]]; then
    usage
    exit 2
fi
if [[ -z "${NINFER_ARTIFACT:-}" ]]; then
    echo "NINFER_ARTIFACT must name the .ninfer artifact" >&2
    exit 2
fi
if [[ ! -f "${config}" || ! -x "${eval_python}" ]]; then
    echo "missing configuration ${config} or evaluation Python ${eval_python}" >&2
    exit 1
fi

read -r -a serve_cmd <<<"${NINFER_SERVE:-${repo_dir}/build/apps/ninfer-serve}"
read -r -a serve_flags <<<"${NINFER_SERVE_FLAGS:---max-context 16384 --kv-capacity auto --kv-dtype nvfp4 --max-concurrency 12 --spec dflash --draft-tokens 7 --adaptive-draft --lm-head-draft}"

# Whole seconds per phase. Server start and stop come out of each phase's own share.
read -r pless_seconds preset_seconds < <(
    "${eval_python}" -c 'import sys
hours, share = float(sys.argv[1]), float(sys.argv[2])
if not hours > 0 or not 0 < share < 1:
    sys.exit("--hours must be positive and --pless-share strictly between 0 and 1")
print(int(hours * 3600 * share), int(hours * 3600 * (1 - share)))' "${hours}" "${pless_share}"
)

campaign_dir="${repo_dir}/eval/runs/ladder-campaign-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p -- "${campaign_dir}"
cd -- "${repo_dir}"
export PYTHONPATH="${repo_dir}/eval"

server_pid=""
stop_server() {
    if [[ -n "${server_pid}" ]]; then
        kill -TERM "${server_pid}" 2>/dev/null || true
        wait "${server_pid}" 2>/dev/null || true
        server_pid=""
    fi
    if [[ -n "${NINFER_SERVE_STOP:-}" ]]; then
        bash -c "${NINFER_SERVE_STOP}" >/dev/null 2>&1 || true
    fi
}
trap stop_server EXIT

health_ok() {
    "${eval_python}" -c 'import sys, urllib.request
try:
    urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=2)
except Exception:
    sys.exit(1)
' "${port}"
}

# start_server LOG [EXTRA_FLAG...]
start_server() {
    local log="$1"
    shift
    if health_ok; then
        echo "a server already answers on port ${port}; stop it first" >&2
        exit 1
    fi
    "${serve_cmd[@]}" "${NINFER_ARTIFACT}" --host 0.0.0.0 --port "${port}" \
        "${serve_flags[@]}" "$@" >"${log}" 2>&1 &
    server_pid=$!
    local waited=0
    until health_ok; do
        if ! kill -0 "${server_pid}" 2>/dev/null; then
            echo "ninfer-serve exited during startup; see ${log}" >&2
            exit 1
        fi
        if ((waited >= 600)); then
            echo "ninfer-serve did not become healthy within 600 s; see ${log}" >&2
            exit 1
        fi
        sleep 2
        waited=$((waited + 2))
    done
}

# run_phase CONFIG SUITE SECONDS [EXTRA_SERVER_FLAG...]: work on one suite until it finishes or
# its time is up, and leave the run directory it used in `phase_run_dir`. A failed attempt (a
# server that died or kept rejecting requests) restarts the server and resumes the same run, at
# most three times. It runs in this shell, not a substitution, so the exit trap can stop its
# server.
phase_run_dir=""
run_phase() {
    local phase_config="$1" suite="$2" seconds="$3"
    shift 3
    local started=${SECONDS} run_dir="" attempt status remaining log
    for attempt in 1 2 3 4; do
        log="${campaign_dir}/eval-${suite}-${attempt}.log"
        start_server "${campaign_dir}/server-${suite}-${attempt}.log" "$@"
        remaining=$((seconds - (SECONDS - started)))
        if ((remaining < 60)); then
            stop_server
            break
        fi
        status=0
        if [[ -z "${run_dir}" ]]; then
            timeout --signal=INT "${remaining}" "${eval_python}" -m ninfer_eval run \
                --config "${phase_config}" --suite "${suite}" >"${log}" 2>&1 || status=$?
            run_dir="$(sed -n 's/^run directory: *//p' "${log}" | tail -n 1)"
        else
            timeout --signal=INT "${remaining}" "${eval_python}" -m ninfer_eval resume \
                --run "${run_dir}" >"${log}" 2>&1 || status=$?
        fi
        stop_server
        # 0: finished. 4: partial. 6: cancelled by the time limit, which timeout reports as 124.
        case "${status}" in
            0 | 4 | 6 | 124) break ;;
        esac
        echo "suite ${suite} attempt ${attempt} ended with status ${status}; see ${log}" >&2
        if [[ -z "${run_dir}" ]]; then
            # Without a run directory the suite never started, and it would not start again.
            exit 1
        fi
    done
    if [[ -z "${run_dir}" ]]; then
        echo "suite ${suite} produced no run directory" >&2
        exit 1
    fi
    phase_run_dir="${run_dir}"
}

echo "campaign directory: ${campaign_dir}"
echo "p-less sweep: ${pless_seconds} s, production sampler: ${preset_seconds} s"

run_phase "${config}" pless "${pless_seconds}"
pless_run="${phase_run_dir}"
echo "p-less run: ${pless_run}"
preset_config="${campaign_dir}/preset-config.yaml"
"${eval_python}" -m ninfer_eval ladder-pin --config "${config}" --suite preset \
    --from-run "${pless_run}" --output "${preset_config}"
run_phase "${preset_config}" preset "${preset_seconds}" --no-p-less-sampling
preset_run="${phase_run_dir}"
echo "preset run: ${preset_run}"

"${eval_python}" -m ninfer_eval ladder-report \
    --run "pless=${pless_run}" --run "preset=${preset_run}" \
    --output "${campaign_dir}/report" >"${campaign_dir}/report.log" 2>&1
echo "report: ${campaign_dir}/report/report.md"
