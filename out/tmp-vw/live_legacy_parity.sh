#!/usr/bin/env bash
# One resumable legacy DSpark cell. OUT must be a fresh attempt directory.
set -euo pipefail
if (( $# < 8 )); then
  echo "usage: $0 BASE_BUILD BUILD WEIGHTS PROFILE MODE ENGRAM OUT PROMPT..." >&2
  exit 2
fi
base=$1 reviewed=$2 weights=$3 profile=$4 mode=$5 engram=$6 out=$7
shift 7
: "${HOT_PCI:?}" "${COLD_PCI:?}"
case "$mode" in full|replay) ;; *) exit 2 ;; esac
profile_args=()
case "$profile" in
  cal1|code|decomp) profile_args=(--expert-profile "$profile") ;;
  native) ;;
  *) exit 2 ;;
esac
builds=("$base" "$reviewed")
arms=(base reviewed)
target=src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_dspark
no_copy='ninfer_deepseek_v4_1_flash_dspark: DSpark verification did not dispatch a stocked copy'

mkdir "$out"
kv=${LIVE_KV:-2970000}
while :; do
  attempt=$out/kv-$kv
  mkdir "$attempt"
  retry=false
  for i in "${!arms[@]}"; do
    stem=$attempt/${arms[$i]}
    if "${builds[$i]}/$target" --weights "$weights" --engram-tier "$engram" \
      "${profile_args[@]}" --prefill-mode "$mode" --expert-helper-pci "$HOT_PCI" \
      --expert-helper-pci "$COLD_PCI" --kv-capacity "$kv" \
      --ranked-mirror-parity "$stem.f32" --out "$stem.json" "$@" 2>"$stem.stderr"; then
      copies=$(jq -er '.ranked_mirror_parity.verify.copy_routes | select(type == "number" and . >= 0)' "$stem.json")
      jq -e '.ok == true' "$stem.json" >/dev/null
      if [[ $copies != 0 ]]; then continue; fi
    else
      status=$?
      if ! grep -Fxq "$no_copy" "$stem.stderr"; then
        echo "$profile/$mode: ${arms[$i]} failed at KV=$kv (see $stem.stderr)" >&2
        exit "$status"
      fi
    fi
    if [[ -z ${AUDIT_KV:-} || $kv == "$AUDIT_KV" ]]; then
      echo "$profile/$mode: ${arms[$i]} had no live verify copy at KV=$kv" >&2
      exit 1
    fi
    retry=true
    break
  done
  if $retry; then
    echo "$profile/$mode: no live verify copy at KV=$kv; retrying both arms at KV=$AUDIT_KV" >&2
    kv=$AUDIT_KV
    continue
  fi
  jq -es 'map(.ranked_mirror_parity) | .[0] == .[1]' "$attempt/base.json" "$attempt/reviewed.json" >/dev/null
  cmp "$attempt/base.f32" "$attempt/reviewed.f32"
  printf '%s\n' "$kv" >"$out/passed-kv"
  break
done
