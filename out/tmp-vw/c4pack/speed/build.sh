#!/bin/bash
# Build expert_time in the builder container from this worktree's placement source.
set -euo pipefail
W=/src/out/worktrees/deepseek-1214-c4-pack B=/build/deepseek-1214-c4-pack O=/tmp/c4pack
D=$W/out/tmp-vw/c4pack/speed
python3 - "$W/src/targets/deepseek_v4_1_flash/impl/runtime/expert_placement.cpp" $O/placement.cpp <<'PY'
import sys
text = open(sys.argv[1]).read()
head = "double service_bytes(ops::IqExpertCodecPair pair, std::size_t side) {"
start = text.index(head)
end = text.index("\n}\n", start) + 3
body = head + """
    const auto& factors = g_service_factors[side == 0 ? 0 : 1];
    return static_cast<double>(ops::iq_gate_up_plane_bytes(pair.gate_up)) *
               factors[static_cast<std::size_t>(pair.gate_up)][0] +
           static_cast<double>(ops::iq_down_plane_bytes(pair.down)) *
               factors[static_cast<std::size_t>(pair.down)][1];
}
"""
open(sys.argv[2], "w").write('#include "expert_time_factors.h"\n' + text[:start] + body + text[end:])
PY
cd $B
compile=$(grep 'runtime/expert_placement.cpp$' $O/cmds | sed 's/ -MD .*//')
$compile -I$D -c $O/placement.cpp -o $O/placement.o
$compile -I$D -I$W/src -c $D/expert_time.cpp -o $O/expert_time.o
link=$(tail -1 $O/cmds | sed -e 's/^: && //' -e 's/ && :$//' \
  -e "s#tests/CMakeFiles/[^ ]*test_expert_load_real.cpp.o#$O/expert_time.o $O/placement.o#" \
  -e "s#-o tests/ninfer[^ ]*#-o $O/expert_time#")
$link
