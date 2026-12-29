# Mistral 5 Nano parity driver

`ninfer_mistral5_nano_parity` runs the Program of the Mistral 5 family runtime
(`src/targets/mistral5/impl/runtime/program.h`) on a `mistral5-nano/mxfp4-mxfp8` artifact, and
`compare.py` scores its teacher-forced hidden states against the S1 panels
(`tools/reference/mistral5_nano/README.md`). Attention is the model's DSA sparse attention, so
contexts reach 1,048,576 positions; the 1 x 4096-token panel (`$M/s1/panel4k.i32`, scored against
`$M/s1/llama-4k.kld` and `$M/s1/parity-4k/oracle-a.pt`) exercises selection.

The model directory is not mounted in `ninfer-builder`; run the driver from the build volume in a
container that mounts it:

```bash
M=/srv/bulk/ai-models/mistral5
RUN="docker run --rm --gpus all -v ninfer-build-cache:/build -v $M:$M local/ninfer-builder:5090"
BIN=/build/src/targets/mistral5_nano/ninfer_mistral5_nano_parity
ART=$M/mistral5-nano-mxfp4-mxfp8.ninfer

# Greedy generation from an S1 chat prompt; compare with llama.cpp's $M/s1/gen-prose.i32, which
# holds the prompt followed by llama's greedy continuation.
$RUN $BIN --artifact $ART --tokens $M/s1/prompt-prose.i32 --generate 48

# The same prompt on 4 lanes decoded in shared rounds; lanes whose tokens differ from lane 0's
# are printed.
$RUN $BIN --artifact $ART --tokens $M/s1/prompt-prose.i32 --generate 48 --lanes 4

# Teacher-forced parity on the 4 x 1024-token panel.
python -m tools.parity.mistral5_nano.compare tokens --llama-logits $M/s1/llama-1k.kld \
  --out $M/m1/panel1k.i32
$RUN $BIN --artifact $ART --tokens $M/m1/panel1k.i32 --sequence-length 1024 --out $M/m1/parity-1k
python -m tools.parity.mistral5_nano.compare score --llama-logits $M/s1/llama-1k.kld \
  --oracle $M/s1/parity-1k/oracle-a.pt --artifact $ART --hidden $M/m1/parity-1k/hidden.bf16

# Long-context retrieval: a passphrase buried at half depth of about 128K tokens of repository
# text; the driver answers greedily and `check` looks for the passphrase in the answer.
CK=$M/NemoChonk-Nano-95B-A7B-Preview
python -m tools.parity.mistral5_nano.needle build --checkpoint $CK --tokens 131072 --depth 0.5 \
  --out $M/s6/needle-128k
$RUN $BIN --artifact $ART --tokens $M/s6/needle-128k.i32 --generate 200 --chunk 4096 \
  > $M/s6/needle-128k.log
python -m tools.parity.mistral5_nano.needle check --checkpoint $CK --prompt $M/s6/needle-128k \
  --log $M/s6/needle-128k.log

# The compiled placement prior (src/targets/mistral5_nano/impl/expert_placement_prior.h): decode
# lookups of the six chat and agent prompts, summed.
python -m tools.parity.mistral5_nano.route_prompts --checkpoint $CK --out $M/s8/prior
for name in code explain reasoning json summary agent; do
  $RUN $BIN --artifact $ART --tokens $M/s8/prior/$name.i32 --generate 2048 \
    --route-counts $M/s8/prior/$name.u64
done
python3 -I tools/convert/mistral5_nano/generate_expert_placement_prior.py $M/s8/prior/*.u64 \
  --workload "..." --output src/targets/mistral5_nano/impl/expert_placement_prior.h
```

Hidden states for the study of the output head (`tools/reference/mistral5_nano/head_study.py`).
`panel` makes the tokens; the second run differs only in rounding and is the study's control:

```bash
for chunk in 512 256; do
  $RUN $BIN --artifact $ART --tokens $H/panel.i32 --sequence-length 512 --chunk $chunk \
    --out $H/chunk$chunk
done
# --device cuda needs a torch built with CUDA. If the interpreter's own has none, put the
# site-packages of an environment that has one, for the same Python version, in PYTHONPATH.
# --rescore-above judges the rule of ops::rescore_logits.
python3.11 -m tools.reference.mistral5_nano.head_study score --artifact $ART --device cuda \
  --panel $H/panel.i32 --hidden $H/chunk512/hidden.bf16 --control $H/chunk256/hidden.bf16 \
  --rescore-above 192 --out $H/head-study.json
```

The Program sizes its lane state (about 5.2 KB of DSA state per token) and activations from the
context and `--chunk`, then gives the VRAM expert slots the device memory left beyond its 1 GiB
reserve and `--headroom-gib`. `--host-gib` caps the pinned host pool of the records VRAM does not
hold (default: all of them, about 24 GiB); the rest are read from the artifact per MoE call. The
plan's Sections 9.4-9.6 and 7.1 record the results.

## Expert cache replay

`ninfer_mistral5_expert_cache_replay` runs recorded expert routes through the helper mode's cache
policy and its alternatives (`plans/mistral5-nano-helper.md`, Section 3.3). It needs no GPU.
Record routes from controlled benchmark inputs with `NINFER_EXPERT_ROUTE_TRACE=FILE`. Do not
publish traces recorded from live requests.

```bash
REPLAY=$BUILD/ninfer_mistral5_expert_cache_replay
# The groups of the route recording (one trace, `traces.jsonl` names the groups and chats): choose
# parameters on one half of the chats and report on the other.
$REPLAY replay --groups traces.jsonl --half fit --at-once 12 --half-life 1024
$REPLAY replay --groups traces.jsonl --at-once 12
# The weight of recent use, fitted while running or fixed: choose the ratio on "fit", then compare
# that one with the fitted weights on "held-out".
$REPLAY replay --groups traces.jsonl --half fit --arms value,ratio-0.05,ratio-0.1,ratio-0.2
$REPLAY replay --groups traces.jsonl --arms value,ratio-0.1
# Homes placed by the fit split; select the example group label `sample`.
$REPLAY replay --groups traces.jsonl --counts fit --kind sample
$REPLAY replay --groups traces.jsonl --at-once 1 --combine 12
# Traces of one request each. A pool that fills within a minute; the first policy is the reference.
$REPLAY replay a.bin b.bin c.bin --extents 0 --jump --arms value,recency
```

It prints, per round, the reads from host RAM, the background copies of tail records and of mirrors,
the experts the helper computes and the time by the plan's layer model, and how much slower each
policy is than the first. The 95% interval resamples whole chats where they ran alone and whole
groups otherwise, and joins those that share a chat; with fewer than five of them there is none.
Groups with different numbers of chats at once are reported apart. `tail-bound` is a true lower bound for
the tail records that any policy moves from host RAM; `foresight` is a reference that knows the
future, not a bound. A placement by recorded counts is refused for the traffic it was counted on. The
model's constants are derived, not measured, so compare policies and do not quote the times.
`synthesize` writes an invented trace that only exercises the program.

How the weight of recent use is decided, fixed before any recorded trace was replayed:

1. On "fit", replay `value` and `ratio-R` for R = 0.05, 0.1, 0.2 and 0.4 with `--at-once 1`, alone
   and with `--combine 4` and `--combine 12`, at the default free extents. Each of these three
   settings and each number of free extents is one cell. The ratio with the smallest mean over all
   cells of its time relative to `value` is the only candidate.
2. On "held-out", compare that ratio with `value` in the same cells. The learned weights stay only if
   they are faster for single chats with a 95% interval that excludes zero at more than half of the
   numbers of free extents, and not slower in the mean of the combined cells. Otherwise the ratio
   replaces them. If the mean of the combined cells contradicts this result by more than 1%, neither
   wins by rule: compare both in a controlled serving benchmark.
3. `+empty` is then decided the same way for the chosen weights: background copies of tail records
   keep the right to displace others only if they win by the rule of step 2.

Recordings with 4 and 12 chats at once share chats with each other, so they rarely have an interval.
They show a direction and are reported, but do not decide.
