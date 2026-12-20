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

The Program sizes its lane state (about 5.2 KB of DSA state per token) and activations from the
context and `--chunk`, then gives the VRAM expert slots the device memory left beyond its 1 GiB
reserve and `--headroom-gib`. `--host-gib` caps the pinned host pool of the records VRAM does not
hold (default: all of them, about 24 GiB); the rest are read from the artifact per MoE call. The
plan's Sections 9.4-9.6 and 7.1 record the results.
