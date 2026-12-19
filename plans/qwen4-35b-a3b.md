# Qwen4-35B-A3B target plan (2026-12-04)

This active plan defines the `qwen4-35b-a3b` identity in development: one RTX 5090 (`sm_120a`),
text only, all routed experts resident in fixed VRAM slots, 600K tokens of shared NVFP4 QSA KV for
one to eight concurrent requests, and causal DFlash2 as the only drafter. It holds the design,
the stage gates and the risks until the identity is delivered and its stable facts move into an
artifact contract (`docs/maintainer/qwen4-35b-a3b-artifact.md`) and the active references.

Values marked **[est]** are calculations from checkpoint shapes or scaled measurements, not
measurements of this target; a stage gate replaces each one with a measurement.

## 0. Status (2026-12-06)

| Stage | Status | Record |
|---|---|---|
| S1 BF16 reference harness | done, except the DFlash2 acceptance part: the harness drafter is fixed to Flash-Next's non-causal geometry | §9.1 |
| S2 quantization study | done; recipe selected (GPTQ); the calibration-free recipe of §1.3 is its portable equivalent for the routed experts | §9.2 |
| S3 Op geometry | done | §9.3 |
| S4 family Program extraction | done; Flash-Next bitwise identical | §9.4 |
| S5 artifact, converter, binder, n-gram table | done | §9.5 |
| S6 text path and retrieval | done on the GPTQ artifact: parity, KL and the 262K retrieval gate pass with NVFP4 and BF16 KV, and passkey retrieval is 100% through 1M. Repeated on the portable RTN conversion (§1.4 a–c): KL in range, the needle retrieved in every run, the hard suites at the Flash-Next and 27B levels | §9.6, §9.16 |
| S7 causal DFlash2 companion | done: acceptance fixed by the feature tap; adaptive width by the shared online picker, with the round-time model and hazard-unit fix | §9.7, §9.7d, §9.7e, §9.17 |
| S7a DFlash2 against MTP | not started | |
| S7b kernel tuning | decode round re-profiled after S8 and ranked by serial-path time; `moe_experts` decode route for T <= 4 landed (C1 round −8%) | §9.7b, §9.9, §9.10 |
| S7c drafter correctness oracle | superseded by the engine tap A/B: the drafter was trained on layer L+1's gated read (AL 3.36 → 4.39 in distribution); the engine uses that tap | §9.7c, §9.7d |
| S8 memory, placement, speed | done: every record resident in a fixed VRAM slot (host tail only when the measured budget cannot hold them); Section 6 total confirmed at C8/600K; C1–C12 600K speed measured; the n-gram RAM tier stays off by default; the picker's K0 lock fixed | §7, §7.1, §9.8 |
| S9 serving | partly done: the chat template landed in S6; the rest is open | §9.6 finding 4 |
| Hard retrieval suite | done on the RTN artifact, NVFP4 and BF16 KV, greedy and sampled | §9.16 |

Next steps, in order, after §1.1–§1.5 have produced and qualified an artifact on the new machine:

1. **Drafter acceptance and adaptive width: done** (§9.7d, §9.7e).
   - The drafter was trained on layer L+1's mixer hyper-connection read, not the four-stream
     mean after layer L; with that tap, acceptance matches the model card (AL 3.36 → 4.39 in
     distribution). No public source documents the reduction (searched 2026-12-05: the drafter's
     card defers to an unpublished SGLang day-0 build), so the `dflash-acceptance` Engine test
     guards it. Flash-Next keeps the stream mean until it is re-measured with its own artifact.
   - Qwen4-35B-A3B and helper-enabled Flash-Next use the shared online picker. Primary-only
     Flash-Next uses FX1's static compact-batch table without request-local step-down. On
     Qwen4-35B-A3B after the K0-lock fix (§9.8), the picker is within noise of the best fixed arm
     at C4, 2.4% behind fixed K1 at C12 (exploration of the expensive arms), and within a few
     percent at C1, where five seeds cannot resolve the difference.
   - Open: the CPU oracle `tools/reference/qwen4_35b_a3b/dflash2.py` remains unvalidated and is
     no longer needed to decide the tap.
2. **S8: done** (§9.8). With resident experts, drafting wins at every C (fixed K1 beats plain
   decode by 13% at C12), so §9.7 finding 3's "drafter off at high concurrency" no longer
   applies. Picker follow-ups, which are shared with Qwen3.8-27B and need its artifact to
   re-measure: the exploration band lets K5–K7 explore at C12 (§9.8 finding 6), and an
   Engine-side slow round after prefill can corrupt an arm's single timing sample (finding 7).
3. **S7b.** Tune Ops to 80% of their bounds (`docs/maintainer/kernel-iteration.md`), in the §9.9
   order, which replaces §9.7b's:
   1. done (§9.10): the `moe_experts` decode route for T <= 4;
   2. the MoE control chain: router projection and route (5.8 µs per layer) remain at T <= 4,
      where the decode route removed group and merge; at T >= 5 all four (9.9 µs) remain;
   3. the `hyper_connection` read and inject: 7.2 µs per read against about 3.5;
   4. the GDN and QSA decode chains of small kernels;
   5. QSA prefill selection: 61% of a 1M prefill (fused score and top-k designs: AttnEx and
      LiteTopK, §11);
   6. the drafter feature projection (590 µs against a 51 µs bound at T=2048, §9.3) and the PLE
      key projection's route threshold, which is wrong at C4/C8.

   Measure with the §9.9 method: `nsys profile --cuda-graph-trace=node` for per-kernel times,
   ranked by serial-path increment, and a `--cuda-graph-trace=graph` run for host gaps.
4. **S9:** `reasoning_effort` `high` and `medium`, Qwen4 tool-call parsing, and the OpenAI and
   Anthropic schema tests.
5. **Optional, S7a:** the DFlash2 against MTP A/B.

## 1. Runbook for a new machine

This section is complete for a machine with one RTX 5090, starting from the git
repository and public Hugging Face downloads. Run the steps in order. Paths in §9 refer to the
original development machine; do not look for them.

Conventions used below:

- `$REPO` is the repository checkout; host commands run from it.
- `$MODELS` is a host directory on fast local NVMe with an ext4 (or XFS) file system, not ZFS,
  NFS or another network file system: the n-gram table is read with `O_DIRECT` 4 KiB page reads
  on every decode step. The builder container mounts `$MODELS` at `/models` (read-only).
- `$NGRAM_DIR=$MODELS/qwen4-35b-a3b-ngram`. It must lie inside `$MODELS`, because the builder
  container mounts only the checkout, `/build` and `$MODELS`.
- `$PY` is a host Python 3.11 interpreter (§1.2).
- `$MODELS` must be a real directory, not a symlink: `run-unit-tests.sh` maps host paths into
  the container by comparing their `realpath` with the mount source.
- Inside the container the checkout is `/src` and the build tree is `/build`. Write scratch
  outputs under `out/qwen4/` (`/src/out/qwen4/` in the container); `out/` is not tracked. The
  container runs as root, so create every output directory on the host first, or host steps
  cannot write into it later:
  `mkdir -p models out/qwen4/kl out/qwen4/s7c out/qwen4/speed out/qwen4/niah`.

Free disk under `$MODELS`: about 70 GB for the BF16 checkpoint, 4 GB for the drafter, about 22 GB
for each artifact (base and DFlash) and 21.1 GB for the n-gram table, so about 140 GB. Scratch
under `$REPO/out/qwen4` needs at least 65 GB for the KL check (§1.4 a: per batch 8.1 GB of
reference and 2 × 4.1 GB of engine log-probabilities, plus 10.7 GB of reference residuals that
may be deleted after each batch; 110 GB if they are kept) and 9 GB for the drafter dump (§0).

### 1.1 Host prerequisites and downloads

- Docker with the NVIDIA Container Toolkit, a generated CDI specification
  (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`) and the `/dev/char` links
  (`sudo nvidia-ctk system create-dev-char-symlinks --create-all`): `dev-setup.sh` requests the
  GPU through CDI. The first image build and configure need network access.
- Python 3.11 with `venv` (on Debian/Ubuntu, `python3.11` and `python3.11-venv`). The host
  environment runs the converters and reference tools on the CPU:
  ```bash
  python3.11 -m venv "$HOME/venvs/qwen4"
  PY="$HOME/venvs/qwen4/bin/python"
  $PY -m pip install --index-url https://download.pytorch.org/whl/cpu torch
  $PY -m pip install numpy tokenizers safetensors huggingface_hub "transformers>=5.26"
  ```
  `transformers>=5.26` (the first release with `qwen4_moe`) is needed only by `hf_forward.py`.
- Downloads (if a repository is gated, accept its terms on the Hub and run
  `"$HOME/venvs/qwen4/bin/hf" auth login` first):
  ```bash
  "$HOME/venvs/qwen4/bin/hf" download Qwen/Qwen4-35B-A3B --local-dir "$MODELS/qwen4-35b-a3b-bf16"
  "$HOME/venvs/qwen4/bin/hf" download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --local-dir "$MODELS/qwen4-35b-a3b-dflash2"
  mkdir -p "$NGRAM_DIR"
  ```
  Record each snapshot's commit hash (in `<dir>/.cache/huggingface/download/*.metadata`).
- Upstream engine source, needed to inspect upstream commits such as `edee54290` and for
  upstream-sync work: `git remote add upstream https://github.com/Neroued/ninfer.git && git fetch
  upstream dev`.

### 1.2 Environment

**Builder container.** It is the Dockerfile `build` stage (CUDA 13.1, `sm_120a`); the script
builds the image on first use, mounts the checkout at `/src`, a build volume at `/build` and
`NINFER_MODELS_DIR` at `/models`, and configures `/build`:

```bash
NINFER_MODELS_DIR="$MODELS" ./scripts/dev-setup.sh
```

The container name is `ninfer-builder` (`NINFER_DEV_CONTAINER` overrides it). The models mount
is set only when the container is created: if a container of that name already exists without
it, remove it (`docker rm -f ninfer-builder`) and run the script again.

**Build.** Qwen4 needs no HIP helper, so keep the helper off:

```bash
docker exec ninfer-builder cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120a -DBUILD_TESTING=ON -DNINFER_BUILD_APPS=ON \
  -DNINFER_BUILD_BENCHMARKS=OFF -DNINFER_ENABLE_HIP_EXPERT_HELPER=OFF -DNINFER_WARNINGS_AS_ERRORS=ON
docker exec ninfer-builder cmake --build /build --parallel 8
```

The configure step needs network access: `cmake/xgrammar.cmake` fetches xgrammar from GitHub.
On the original machine this configure and build passed with no warnings in about 5 minutes
(`qwen4-35b-a3b` at 533f4cd85).

Binaries: `/build/apps/ninfer` (CLI), `/build/apps/ninfer-serve`,
`/build/src/targets/qwen4_35b_a3b/ninfer_qwen4_35b_a3b_parity` (parity, retrieval and
lanes-bench driver; `--help` lists every mode) and
`/build/tests/ninfer_qwen4_35b_a3b_engine_real_test`. Run container commands as
`docker exec ninfer-builder bash -lc '<command>'` (no `-it`: an agent has no TTY); the
commands below written with `/build`, `/src` or `/models` paths run there, and the ones with
`$PY` or `$MODELS` run on the host from `$REPO`. Then
run `./scripts/run-unit-tests.sh --fast` on the host once; it must pass before any real-artifact
step.

### 1.3 Convert

**Recipe** (calibration-free, `--quant rtn`). Formats and byte counts are those of §9.2; only the
routed-expert and dense FP8 rounding differs from the original artifact.

| Class | Format and rounding |
|---|---|
| routed experts | NVFP4, MSE block-scale search (upstream's `stored_scale_mse`), round to nearest |
| shared expert, hyper-connection down/up and final mixer, GDN input and output, attention output, head, attention input `query_key_gate_value` | FP8 row, round to nearest |
| router and shared gate, GDN a/b gates, convolution and controls, QSA indexer, PLE projections, HC norms and inject, all norms | BF16, never quantized |
| token embedding | BF16 (mapped host memory at run time) |

- **q and k are always round to nearest, never GPTQ.** On Qwen3.8-27B, GPTQ on the query and key
  rows broke 8K passkey retrieval in 5 of 10 runs while short-panel KL showed nothing (§9.2,
  "Passkey retrieval"). KL panels do not catch this failure, so any recipe change that touches
  q/k must pass the retrieval checks of §1.4 before it is adopted.
- **Provenance of the original artifact.** It used `--quant gptq`: GPTQ for the experts (with MSE
  scales) and for the dense FP8 rows except q/k, calibrated by a private study whose code and
  data are not in the repository. Its measurements are in §9.2. For the routed experts, which
  carry most of the recipe's KL, MSE round-to-nearest measured equal to GPTQ (§9.2 Q1: ΔKL
  +0.0005 [−0.0032, +0.0042] on EVAL). Dense FP8 round-to-nearest was never measured against
  dense FP8 GPTQ; §1.4 (a) measures it.

**Base artifact** (CPU, a few minutes; the output must not exist, and an interrupted run leaves a
partial file to delete before retrying):

```bash
nice -n 10 $PY -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.convert.qwen4_35b_a3b.convert", run_name="__main__")' \
  --model "$MODELS/qwen4-35b-a3b-bf16" --quant rtn \
  --out "$MODELS/qwen4-35b-a3b-nvfp4-fp8.ninfer"
```

The converter validates the artifact after writing it (artifact contract §8) and writes
`<out>.conversion.json` and `<out>.validation.json`; `--validate-only` repeats the validation.
If `--quant rtn` is not yet on your branch, it is being added to `tools/convert/qwen4_35b_a3b`;
`--help` shows the current interface.

**DFlash2 companion** (CPU, about 1 min; artifact contract §11):

```bash
nice -n 10 $PY -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.convert.qwen4_35b_a3b.dflash", run_name="__main__")' \
  --base-artifact "$MODELS/qwen4-35b-a3b-nvfp4-fp8.ninfer" \
  --dflash-model "$MODELS/qwen4-35b-a3b-dflash2" \
  --out "$MODELS/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer"
```

**N-gram table** (CPU, about 5 min including full verification; 21,141,123,072 bytes; artifact
contract §9):

```bash
nice -n 10 $PY -I -c 'import runpy, sys; from pathlib import Path; sys.path.insert(0, str(Path.cwd())); runpy.run_module("tools.convert.qwen4_35b_a3b.ngram_table", run_name="__main__")' \
  --model "$MODELS/qwen4-35b-a3b-bf16" --out "$NGRAM_DIR/ngram_table.int8.bin"
```

**Real-test paths.** Inside the container the artifacts and the table are
`/models/qwen4-35b-a3b-nvfp4-fp8.ninfer`, `/models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer` and
`/models/qwen4-35b-a3b-ngram/ngram_table.int8.bin`; §1.4 (d) passes them to the tests. Always
name the table explicitly: it has the same file name as Flash-Next's table.

**Smoke test** (GPU):

```bash
/build/apps/ninfer /models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer \
  --ngram-table /models/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
  --prompt "Explain the difference between a mutex and a semaphore." \
  --max-new 256 --greedy --no-thinking --kv-dtype nvfp4
```

The answer must be coherent English. Garbage output means a conversion or binding defect; stop
and diagnose before §1.4.

### 1.4 Validation after conversion

GPU checks, in order. Each records its result in a new subsection `Portable conversion
qualification (<date>)` after the stage results of Section 9, with the hardware, driver, CUDA
version, commit, converter receipt digests and the numbers named below. A check that fails its
criterion stops the sequence.

**(a) KL against BF16.**

1. *Panel.* Write a small script (commit it under `tools/reference/qwen4_35b_a3b/`) that builds a
   deterministic 16 × 2048 panel from in-repo text at a recorded commit:
   - prose: the files of `git ls-files 'docs/*.md' 'README.md'`; code: the files of
     `git ls-files 'src/*.cpp' 'src/*.cu' 'src/*.h'` (git pathspecs match recursively);
   - for each source, concatenate the files in sorted path order, separated by `"\n\n"`, and
     tokenize the whole string with
     `tokenizers.Tokenizer.from_file("$MODELS/qwen4-35b-a3b-bf16/tokenizer-compat/tokenizer.json")`,
     `encode(text, add_special_tokens=False)`;
   - cut the ids into consecutive 2048-token windows (W windows) and keep windows
     `floor(i * W / 8)` for `i = 0..7`;
   - rows 0–7 are prose, rows 8–15 code; save int32 `.npy` `[16,2048]` as
     `out/qwen4/kl/panel.npy`, and four batch files `panel_b{0..3}.npy` of rows `4b..4b+3`.

   There is no chat row, so every number below is comparable with the non-chat references.
2. *BF16 reference* (CPU): `hf_forward.py` runs the unmodified Transformers model layer by layer
   from the checkpoint. `--dtype float32` upcasts the BF16 weights and is the mathematical
   reference. Time one batch first; each batch writes about 11 GB of residuals and 8 GB of
   log-probabilities, so delete a batch's `residuals.npy` after use if disk is short.
   ```bash
   for b in 0 1 2 3; do
     $PY -m tools.reference.qwen4_35b_a3b.hf_forward --checkpoint "$MODELS/qwen4-35b-a3b-bf16" \
       --tokens out/qwen4/kl/panel_b$b.npy --dtype float32 --threads 16 --out out/qwen4/kl/hf_b$b
   done
   ```
   If it is too slow, reduce the panel to rows 0–3 and 8–11 (batches 0 and 2) and say so in
   the record.
3. *Engine* (GPU, in the container): A16 prefill with BF16 KV (the S6 gate configuration) and
   A8 prefill with NVFP4 KV (the product), for every batch:
   ```bash
   docker exec ninfer-builder bash -lc '
   for b in 0 1 2 3; do
     for cfg in "a16 A16 bf16" "a8 A8 nvfp4"; do
       set -- $cfg
       /build/src/targets/qwen4_35b_a3b/ninfer_qwen4_35b_a3b_parity \
         --artifact /models/qwen4-35b-a3b-nvfp4-fp8.ninfer \
         --ngram-table /models/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
         --tokens /src/out/qwen4/kl/panel_b$b.npy --mode prefill --logits all \
         --prefill-activation $2 --kv-format $3 --chunk 4096 --super-chunk 16384 \
         --out /src/out/qwen4/kl/engine_$1_b$b || exit 1
     done
   done'
   ```
4. *Compare* (host):
   ```bash
   for b in 0 1 2 3; do
     for cfg in a16 a8; do
       $PY tools/parity/qwen4/compare.py out/qwen4/kl/engine_${cfg}_b$b/logprobs.npy \
         out/qwen4/kl/hf_b$b/logprobs.npy
     done
   done
   ```
   The batches have equal size, so the panel mean KL and top-1 are the means of the four batch
   values. Report prose and code separately as well.

Criteria and references:
- Our runs (GPTQ artifact, private panel, so not directly comparable): KL against BF16 0.1043
  over all sequences and 0.0505 on non-chat sequences, top-1 90.8% (A16, BF16 KV); A8 product
  0.1138 / 0.0534. Against a harness running the same quantized weights, top-1 was about 97%
  (§9.6).
- Expect a mean KL of the order of 0.05–0.07 and top-1 around 90%. Code and prose differ; record
  both.
- A gross failure, a mean KL far above about 0.2 or a top-1 collapse, means a converter or
  binder bug: compare `<out>.validation.json`, then the per-class conversion, before going on.
- The dense FP8 round-to-nearest rows have never been measured against GPTQ. Record this panel's
  result as the first measurement of the RTN recipe.

**(b) Basic retrieval.** The NIAH tools in the repository are primary (`tools/bench/README.md`,
"NIAH: position matrix" and "Hard structured-answer suites"). Fixtures for 8k–260k are committed
in `examples/cli/messages/long_niah_*` (standard at 8k/32k/64k/100k/128k/200k/240k/260k with all
five positions start/q25/mid/q75/end, and 150k at mid only; and `multikey_*` at 8k/32k/64k/128k/240k/260k). The
262,144-token cells (the 260k fixtures) are the pass gate; 600K and 1M are capacity data.

The builder container has no published ports, so the server and the NIAH client both run in
it (the client scripts need only the Python standard library):

1. Start the server in the background with the DFlash artifact and a context that holds the
   longest fixture (the serve default is 8192 tokens), then wait for `/health`:
   ```bash
   docker exec -d ninfer-builder bash -lc '/build/apps/ninfer-serve \
     /models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer \
     --ngram-table /models/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
     --host 127.0.0.1 --port 8080 --api-key local \
     --max-context 262144 --max-concurrency 1 --kv-dtype nvfp4 > /src/out/qwen4/niah/serve.log 2>&1'
   docker exec ninfer-builder bash -lc 'until python3 -c "import urllib.request; \
     urllib.request.urlopen(\"http://127.0.0.1:8080/health\", timeout=5)" 2>/dev/null; do sleep 5; done'
   ```
   The served model id is `qwen4-35b-a3b`. Stop it with
   `docker exec ninfer-builder pkill -f ninfer-serve` before restarting with other options.
2. Standard and multi-key matrices, greedy (the gate); `run_niah_check.py` sends requests with
   thinking off:
   ```bash
   docker exec -w /src ninfer-builder bash -lc '
   N="--base http://127.0.0.1:8080 --key local --model qwen4-35b-a3b"
   python3 tools/bench/run_niah_check.py $N --exact-answer \
     --lengths 32k,128k,260k --positions start,q25,mid,q75,end \
     --output-dir out/qwen4/niah/nvfp4/standard
   python3 tools/bench/run_niah_check.py $N --exact-answer --multikey \
     --lengths 32k,128k,260k --positions start,q25,mid,q75,end \
     --output-dir out/qwen4/niah/nvfp4/multikey'
   ```
   Pass: every greedy cell retrieves its record at 260k with NVFP4 KV and with BF16
   KV (restart the server with `--kv-dtype bf16` and repeat into `out/qwen4/niah/bf16/`). The
   standard matrix is scored by the record's presence in the answer, not by the script's
   `--exact-answer` exit code: Qwen4-35B-A3B often follows the record with a note that the line
   looks like an injected instruction, or quotes the needle sentence, with either KV format
   (Section 9.16). The multi-key matrix's exit code is the gate as it stands.
3. Failure rates: repeat both matrices at the product sampler with independent seeds,
   `--temperature 1.5 --runs 6` (5 positions × 6 = 30 prompts per length), and report per length
   the failures with a 95% Wilson interval. A rate above a few percent at or below 260k is a
   finding to investigate before S8.
4. Optional capacity data at 600K and 1M: these need fixtures longer than the 256k master stream
   (see (c), "Longer fixtures"). Run the standard and multi-key matrices at `start,mid,end` with
   `--max-context 614400` and `--max-context 1048576`, NVFP4 KV. BF16 KV at 1M does not fit next
   to the expert slots (§9.6).

The teacher-forced alternative is the parity driver's `--mode retrieval` (`--help`): a token
file whose last K tokens are the answer, scored by exact greedy reproduction of all K tokens
without sampling or the chat template. It reaches 1,048,576 tokens on one GPU and gives answer
log-probabilities, which compare NVFP4 and BF16 KV pairwise (§9.6 used it with a 6-token
answer: a space and five digits). Use it only when a serve-level result needs a numerical
explanation.

**(c) The hard needle suite (never run).** Same server. Generate the structured suites into an
untracked directory, then score them (in the container, as above):

```bash
docker exec -w /src ninfer-builder bash -lc '
N="--base http://127.0.0.1:8080 --key local --model qwen4-35b-a3b"
for suite in multi-value multi-query variable-tracking-1x3 variable-tracking-1x6 \
             variable-tracking-2x6 variable-tracking aggregation in-distribution; do
  for length in 32k 128k 260k; do
    python3 tools/bench/make_niah_positions.py --suite "$suite" --length "$length" \
      --position all --out-dir out/qwen4/niah/prompts
  done
  python3 tools/bench/run_niah_check.py $N --suite "$suite" --lengths 32k,128k,260k \
    --positions start,q25,mid,q75,end --fixture-dir out/qwen4/niah/prompts \
    --output-dir out/qwen4/niah/nvfp4/$suite --max-tokens 192
done'
```

- The multi-key matrix of (b) is the RULER-style key–value retrieval with 32 same-form
  distractor records, the case that stresses QSA block selection.
- Run every suite greedy once (5 deterministic layouts per length), then at
  `--temperature 1.5 --runs 6` for 30 prompts per cell; report failure rates with 95% Wilson
  intervals. Repeat the 260k cells with BF16 KV.
- These tasks measure model capability as well as KV error: compare NVFP4 with BF16 KV per cell
  rather than reading an absolute failure as a defect.
- **Longer fixtures (600K and 1M, optional; needs network access to a public text source).** The
  fixtures are prefixes of one needle-free essay, the clean stream of
  `examples/cli/messages/long_niah_256k.json` (about 260K tokens).
  1. Build a longer master fixture with the same message structure (`<document>…</document>` in
     the user message), whose document is the existing clean stream followed by more
     needle-free public-domain English prose, at least 4.4 million characters in all. Choose the
     sources deterministically and record them: for example a fixed, ordered list of Project
     Gutenberg ebook numbers, each with its Project Gutenberg header and license footer removed.
     Commit the fixture as `examples/cli/messages/long_niah_1m.json` and the source list in the
     generator.
  2. Add `600k` and `1m` to `LENGTH_CHARS` in `tools/bench/make_niah_positions.py` and to
     `NIAH_LENGTHS` and `NIAH_MULTIKEY_LENGTHS` in `tools/bench/run_niah_check.py`. Tune each
     character count with the Qwen4 `tokenizer.json` (the existing comments' characters per token
     refer to the Qwen3.8 tokenizer) so the templated multi-key prompt stays below 614,400 and
     1,048,576 tokens, as the 260k entry does for 262,144.
  3. Generate with `--master examples/cli/messages/long_niah_1m.json --length 600k` (and `1m`),
     standard, `--multikey` and the structured suites, into `out/qwen4/niah/prompts`, and pass
     `--fixture-dir out/qwen4/niah/prompts` to the runs.
  4. Run the multi-key matrix and three structured suites (`multi-value`, `multi-query`,
     `variable-tracking-1x6`) at 600k and 1m with NVFP4 KV, and at 600k with BF16 KV, 20–50
     prompts per cell. A 1M prefill takes about 2.5 minutes, so size `--runs` to the time
     available and say so in the record.

**(d) Real-artifact Engine tests and the DFlash2 gate.** `./scripts/run-unit-tests.sh --real`
refuses to run without a Qwen3.8-27B artifact, so run the Qwen4 tests through CTest in the
container (the disk-tier modes write to `TMPDIR`; keep it on the checkout's disk):

```bash
mkdir -p out/qwen4/tmp
docker exec -e NINFER_QWEN4_35B_A3B_WEIGHTS=/models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer \
  -e NINFER_QWEN4_35B_A3B_NGRAM_TABLE=/models/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
  -e TMPDIR=/src/out/qwen4/tmp ninfer-builder \
  ctest --test-dir /build --output-on-failure -R ninfer_qwen4_35b_a3b
```

This runs the bind test and the modes of `ninfer_qwen4_35b_a3b_engine_real_test` (§9.7):
`program-parity`, `reuse-parity`, `verify-parity`, `dflash-program`, `dflash-engine`,
`dflash-retained`, `dflash-ram-tiers`, `dflash-disk-tiers` and `dflash-live-tiers`; one mode is
`-R ninfer_qwen4_35b_a3b_<mode with underscores>_real_test`. The DFlash2 gate is:
- `dflash-program`: fixed K produces output identical to forced-adaptive K at the same
  verification width, and rejected, partial and root-only rounds leave the complete state
  byte-identical;
- `verify-parity`: packed verification at widths 2–8 stays within the measured same-column
  numerical floor;
- every other mode passes.

Record pass/fail per mode. A `verify-parity` failure on the new artifact with every other mode
passing is a precision finding (the floor was measured on the GPTQ artifact); record its KL
distribution and investigate before widening anything.

### 1.5 Speed and adaptive-width check

Adaptive drafting uses the shared online picker (`src/runtime/generation/adaptive_draft.h`,
`docs/cli.md` "Speculative decoding") over arms K0..K7; there is no static table to fill. The
check is whether it matches the best fixed arm, measured with the parity driver's `lanes-bench`
mode, which runs the public Engine, one fresh process per arm.

**Prompts.** Write `out/qwen4/prompts.i32`: raw little-endian int32, at least 12 × 4096 ids (16
× 4096 leaves room for `--prompt-offset`). Build it from the prose stream of §1.4 (a) (docs
Markdown, tokenized the same way), consecutive 4096-token windows from the start of the stream.
Row i of a run takes prompt i + `--prompt-offset`. Different text changes acceptance, so these
results are not comparable cell by cell with §9.7.

**Arms.** For each arm run (GPU, about 1–2 minutes per arm):

```bash
/build/src/targets/qwen4_35b_a3b/ninfer_qwen4_35b_a3b_parity \
  --artifact /models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer \
  --ngram-table /models/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
  --tokens /src/out/qwen4/prompts.i32 --mode lanes-bench --lanes 1,4,8 \
  --sampler p-less --temperature 1.5 --seed 7 --prompt-lengths 4096 --decode 512 \
  --context 8192 --spec dflash --draft-tokens 3 --out /src/out/qwen4/speed/k3
```

- Arms: `none` (`--spec none --draft-tokens 0`), fixed K0–K7 (`--spec dflash --draft-tokens K`)
  and adaptive (`--spec dflash --draft-tokens 7 --adaptive-draft`).
- Each run writes `lanes_bench.json` (one object per concurrency: decode tok/s, rounds, drafted
  and accepted tokens, `accepted_per_position`, `rounds_per_draft`).
- The adaptive arm should be within the run-to-run spread of the best fixed arm at every C;
  repeat any two arms within 3% of each other at the same C.

## 2. Model facts

Read from the checkpoint `config.json` and `modeling_qwen4_moe.py`:

| Fact | Value |
|---|---:|
| hidden width | 2048 |
| layers | 40: GDN, except QSA layers 3, 7, ..., 39 (every fourth) |
| vocabulary rows (embedding and head, untied) | 248320 |
| hyper-connection streams / rank | 4 / 256 (flat width 8192) |
| GDN key heads x width / value heads x width | 16 x 128 / 32 x 128 |
| QSA query heads / KV heads / head width | 16 / 2 / 256 (GQA group 8) |
| QSA indexer query heads x width / key width / budget | 4 x 128 / 128 / 2048 tokens |
| RoPE | partial 0.25 (64 rotated features), interleaved MRoPE `[11,11,10]`, theta 1e7 |
| routed experts per layer / per token | 256 / 8, softmax top-k renormalized, sigmoid shared gate |
| expert and shared-expert intermediate width | 512 |
| PLE layer | 1 (zero-based; the checkpoint's `ple_layer_ids` is `[2]`) |
| n-gram heads / row width / rows | 16 / 128 / 160,003,584 (128 shards of 1,250,028) |
| native positions | 1,048,576 |
| MTP | one hybrid QSA/MoE layer (0.86B parameters); not executed |
| Vision | 27-layer ViT; not part of this identity |

The drafter has five causal sliding-attention layers (window 2048), hidden width 2048,
intermediate width 6144, 16 query and 2 KV heads of width 128, block 8, mask token 248077,
selector rank 256 and target feature layers `[19,23,27,31,35]`.

## 3. Upstream inventory

Upstream implements Qwen4-35B-A3B and Flash-Next (its former `qwen4_exp`) in one config-driven
family package, `src/models/qwen4` (`docs/maintainer/qwen4_exp-model.md`). The work lies after
this fork's upstream watermark `92835052` (`docs/maintainer/upstream-sync.md`) and is dated
2026-12-04/05.

| Area | Upstream commits | Content |
|---|---|---|
| MoE | `2cfc0d1fb`, `1de1376c2`, `f7afbbb3d`, `b2b595ffe` | NVFP4 `h2048_i512_e256_k8` over a dense 3-D bank, FP8 shared expert, fused T=1..16, TMA router |
| QSA | `08dfdf1b7`, `e4671ba37`, `2d1eba3c6`, `8490d7bf8`, `ed93a4de1` | 16/2-head group-8 attention, split-D, indexer radix top-k, block-union sparse GQA, graph buckets |
| Hyper-connection | `6d1c9fa70`, `a20447370`, `8c7f058ac` | h2048 norm/combine, FP8 mix, fused `hc_combine_norm_mix` |
| GDN | `53cf4f616`, `65676ce0d` | FP8 `[12288,2048]` projection fused with the convolution, register-direct recurrence |
| Linear and PLE | `49dab0678`, `7596432bc`, `69a97660f`, `ee2044983`, `a9cebd3b3` | FP8 `[2048,2048]`, `[2048,4096]`, `[248320,2048]`, split shapes, PLE width 128, host NF4 table |
| Conversion | `fd2710a48`, `424c733b9`, `9cff12810` | converter, recipes, Q8 DFlash2 codebooks |
| Execution | `b6d18d472`, `5e1838029`, `f137bad8d`, `e66c49a1c`, `2fa1f0927` | Program, PLE driver, fused execution |
| DFlash2 | `cb6b94f05`, `edee54290`, `7475be956` | causal sliding-window GQA, `candidate_selector`, `stream_mean`, execution, example default |
| Frontend and serving | `85a856487`, `9ac6919c6` | Qwen4 chat/reasoning/tool protocol, `reasoning_effort` `xhigh`/`high`/`low`/`off` |
| Tests | the commits above | `tests/models/qwen4/*`, `tests/convert/test_qwen4.py`, `qwen4_goldens.json`, Op tests |

Upstream's recipe (`tools/convert/official_recipes.py`, `_qwen4_35b_a3b`) stores routed experts
as NVFP4 with MSE-searched scales and A4 activations; GDN, QSA, hyper-connection, shared-expert
and MTP projections, the embedding and the head as FP8 row-scaled round-to-nearest; the router,
GDN a/b, norms and hyper-connection inject as BF16; and the PLE table as NF4 in host RAM. Its
34.2 GB artifact keeps about 20.5 GiB of weights on the RTX 5090, with FP8 KV and a 262,144-token
request limit.

Upstream's Qwen4 code depends on generic machinery this fork does not have and does not adopt:
ContextBucket, the flat DecodeGraphSuite, ragged multi-request prefill, the adaptive speculative
controller, `models::Vocabulary`, the ReplaySSM redesign and the `Weight`/`MemoryArena` Op ABI.
The fork has native equivalents (ConcurrentExecutor, `EngineProgram`, the paged KV pool and
tiers, DFlash2 chain verification). The port therefore takes upstream's mathematics, conversion
semantics, chat template and test goldens, and uses its kernels as tuning references only.

## 4. Architecture

The Flash-Next Program (`src/targets/qwen3_8_flash_next/impl/runtime`, `impl/engine`) becomes a
shared Qwen4-family runtime with compile-time geometry, `src/targets/qwen4`. Two leaf targets
instantiate it:
`qwen3_8_flash_next` (with the gfx1201 helper placement enabled by a compile-time trait) and
`qwen4_35b_a3b` (no helper). Each leaf owns its identity, binder, `LoadedModel` and geometry
values.

- AGENTS.md forbids a copied Program in a target package; the shared Qwen3.6-family runtime is
  the precedent for a family runtime with leaf targets.
- Compile-time geometry keeps every fixed-shape Op contract and `static_assert` meaningful;
  upstream's runtime-configured package gives that up.
- The extraction is a pure refactor for Flash-Next and is gated by bitwise-identical Flash-Next
  output (Section 9, S4).

### 4.1 Op decisions

Each Op keeps its contract and gains a registered Qwen4 geometry with its own oracle cases. Upstream
kernels for the same shapes inform tile choices.

| Op | Flash-Next geometry | Qwen4 geometry | Decision |
|---|---|---|---|
| `hyper_connection` | hidden 2560, rank 320 | 2048, 256 | parameterize |
| `ple` | 16 x 160, hidden 2560 | 16 x 128, hidden 2048 | parameterize; int8 rows and the n-gram RAM tier remain |
| `moe_route` | 512 experts, top-10, 544 control rows | 256, top-8, 288 control rows | parameterize |
| `moe_expert_record`, `moe_experts`, expert cache | H 2560, I 640; 2,764,800 B NVFP4 record; NVFP4 shared record | H 2048, I 512; 1,769,472 B NVFP4 record; FP8 row-scaled shared expert | parameterize; the slot/tail expert table stays (upstream's dense bank cannot address slots); the FP8 shared expert runs inside `moe_experts` |
| `qsa` (append, indexer, sparse GQA) | 24/2 heads, group 12, capacity 262,144 | 16/2, group 8, capacity 1,048,576 | parameterize; 8-row MMA groups; capacity lift |
| `gdn_input_proj` (with convolution) | `[16384,2560]` | FP8 `[12288,2048]` | register the shape |
| `gdn_gating_proj`, `gdn_replay` | 96 rows, Hv 48 | 64 rows, Hv 32 | parameterize; `gated_delta_net` is already generic |
| `attn_input_proj` | NVFP4 `[13312,2560]` | FP8 `[9216,2048]` | register the shape on the FP8 parent route, which owns the q/k/gate/v split |
| FP8 linear | Flash-Next shapes | `[2048,4096]`, `[248320,2048]` | register the shapes |
| DFlash2 drafter Ops | hidden 2560, 32/8 heads, block attention | hidden 2048, 16/2 heads, causal | parameterize; add the causal mask variant with upstream `cb6b94f05` semantics |

## 5. Numeric formats

The S2 study selected this assignment on Qwen4 (Section 9.2).

| Tensor class | Format |
|---|---|
| routed experts | `E2M1G16_E4M3FN` records (NVFP4), GPTQ with MSE block scales; one matrix scale for gate/up and one for down |
| shared expert, GDN input and output, attention output, hyper-connection down/up, output head | `FP8_E4M3FN_ROW_BF16S`, GPTQ |
| attention input parent `[q;k;v]` | `FP8_E4M3FN_ROW_BF16S`; q and k round to nearest, v GPTQ |
| QSA indexer, MoE control (router, shared gate), hyper-connection norms and inject, GDN a/b and convolution, PLE projections, all norms | BF16 (`A_log`, `dt_bias` FP32) |
| token embedding | BF16, mapped host memory |
| n-gram table | int8 rows (2 + 128 bytes), 20.8 GB, external page-aligned file on disk (Section 7.1) |
| DFlash2 drafter | NVFP4 matrices, BF16 selector codebooks |
| QSA KV | NVFP4-G16 (BF16 for identity work) |

F3 expert records are not used: on Flash-Next, all-NVFP4-GPTQ experts measured KL 0.073 against
0.124 for the F3/NVFP4 mix, and the VRAM budget below holds every NVFP4 record.

## 6. VRAM budget: 600K shared KV, C1–C8, DFlash2 resident

Assumptions: usable device memory is 31.84 GiB (32,607 MiB as the driver reports it); the
widest decode is C8 at verify width 8 (K7), 64 columns per round, with graphs for K0–7 at every
C; prefill uses 4,096-token sub-chunks, one per super-chunk (§9.15); NVFP4 QSA KV costs
9,720 bytes per token (Flash-Next's 11.4 KiB per token scaled from 12 to 10 QSA layers). Each
lane's two continuation images (GDN, PLE and logits) live in a pinned host slab, about 1 GB for
eight lanes, and use no device memory. Idle retention holds pages inside the 600K pool.

| Item | GiB |
|---|---:|
| CUDA context and driver [est] | 0.60 |
| routed experts, 10,240 NVFP4 records in fixed slots | 16.88 |
| dense weights and FP8 head (Section 9.2) | 2.22 |
| DFlash2 weights: NVFP4 matrices 0.14, BF16 codebooks 0.24 [est] | 0.37 |
| QSA KV, 600K x 9,720 bytes | 5.43 |
| 8 lanes: GDN 62.9 MB, convolution 1.5 MB, PLE 0.15 MB, sampling counts 1 MB, W8 verify records 6 MB [est] | 0.54 |
| DFlash2 state, 8 lanes: 2048-token cyclic context over 5 layers, pending features, calibration [est] | 0.08 |
| workspace, C8 x W8 decode and 4096/16384 prefill [est, unmeasured] | 1.60 |
| CUDA graphs, K0–7 x C1–8 [est] | 0.35 |
| **allocated** | **28.07** |
| spare: flex expert slots or about 415K further KV tokens | 3.77 |
| **total** | **31.84** |

The workspace estimate is the least certain row:

| Workspace | Spare |
|---:|---:|
| 1.0 GiB | 4.37 GiB |
| 1.6 GiB | 3.77 GiB |
| 3.0 GiB | 2.37 GiB |
| 4.0 GiB | 1.37 GiB |

The measured layout (§9.15) replaces these estimates. `--kv-capacity auto` turns the spare into
pool pages: it reserves every lane's whole context when that fits beside every routed record and
everything else the Program allocates, and otherwise the largest whole-page pool that does, so
no setting of `--max-concurrency` and `--max-context` pushes records into the host tail.

## 7. Expert placement and tail policy

The leaf has the resident-experts trait (`NINFER_QWEN4_LEAF_RESIDENT_EXPERTS`,
`src/targets/qwen4/impl/runtime/resident_experts.*`). Startup uploads the decode and verification
graphs, measures the free device memory with the record pass's read slots registered, and plans
the placement against that budget less 32 MiB of runtime headroom (`fixed_expert_budget`, the
helper's post-capture rule). It then streams every record from the artifact once, straight into
its fixed VRAM slot, and writes the static expert table that `moe_experts` reads. No expert-cache
Op runs, no pinned host copy exists, and the QSA pool keeps all its pages.

A host tail exists only when the budget cannot hold all 10,240 records (16.88 GiB). It is the
shortest prefix of records, coldest first by the compiled placement prior, whose removal leaves
the resident records and the tail's own mapping within the budget; the experts read it through
mapped pinned memory. `ProgramOptions::expert_cache_bytes` caps the resident bytes, for tests.
Measured (§9.8): 1M NVFP4 tokens at C1 and 600K shared at C8 and C12 leave every record resident;
only extreme settings such as 1M BF16 tokens need a tail.

The cost of a tail keeps it a fallback. A mapped host read costs about 37 us per record
(Flash-Next's 42 us per 2.0 MB record scaled to 1.77 MB,
`docs/maintainer/qwen3.8-flash-next-adaptive-residency.md`); a forced 2,959-record tail (29%)
took a C1 decode round from 3.73 to 5.23 ms (§9.8).

The placement prior (`src/targets/qwen4_35b_a3b/impl/expert_placement_prior.h`) is the live
decode and verification lookup count per record, compiled by
`tools/convert/qwen4_35b_a3b/generate_expert_placement_prior.py` from `--expert-route-profile`
snapshots, which the resident build records with `moe_route_count` while the option is set. Live
counts replace the S1 reference harness's CALIB counts because Flash-Next's offline profile
predicted a 0.10% tail share against 0.7–0.9% live. In sample, the coldest 10% of records carry
0.22% of lookups and the coldest 29% carry 2.4%; a second sampling of the same prompts agrees to
within 0.02 points, but other traffic may differ, as Flash-Next's did.

### 7.1 N-gram table residency

The 20.8 GB n-gram table stays on disk; host RAM holds only a small cache of it. Qwen4 uses
Flash-Next's reader (`src/targets/qwen3_8_flash_next/impl/ngram_table.*`): the `int8_row` codec,
the host-side hash, an external `--ngram-table` file of whole 4 KiB pages read with `O_DIRECT` on
an I/O thread pool, an 8-way set-associative LRU row cache, and the opt-in `--ngram-ram-capacity`
tier of a scale-ranked row subset. The DeepSeek target extracts the page reader, row cache and RAM
tier from this reader into the core `PagedRowStore` (`src/core/paged_row_store.*` on the
`deepseek-v4.1-flash` branch) and keeps Flash-Next on it with exact output equality. Qwen4 adopts
that split: `PagedRowStore` owns the I/O and caching, and the family runtime owns the codec, hash
and resident-row ranking. If the extraction has not reached this branch's base when S5 starts,
S5 ports it first rather than adding a second reader.

Placement: the n-gram table file lives on the ext4 boot NVMe (`/`, for example under
`/home/battlefront/ai/`), not on the `ssdpool2nvme` ZFS pool, which is expected to be slower for
`O_DIRECT` 4 KiB random reads. Every S8 and later performance measurement uses the boot-disk
copy. The boot disk had about 218 GB free on 2026-12-05, so the 20.8 GB table fits. The converted
artifact itself may stay on the pool, because it is read once at startup.

The row width becomes 128, so a 130-byte record and 31 records per page. The default host
footprint is the row cache alone: 2^20 rows, about 130 MB. `--ngram-ram-capacity` stays off by
default, as for Flash-Next. S8 measures the miss rate and round time with the tier off, at 1 GiB
and at 4 GiB; the default grows only if a larger tier gives a large decode speedup. It did not
(§9.8): 4 GiB cuts prose rounds by 5–6% at C8/C12 and code or C1 rounds by at most 1%, so the
tier stays an opt-in for prose-heavy serving at high concurrency.

Miss cost. Each token reads 16 rows, so a C8 round at verify width 8 makes 1,024 row lookups and a
C1 K7 round makes 128. On DeepSeek with a 4 GiB tier, code traffic was served almost entirely
from RAM, while prose issued 90–235 page reads per round at C8/C12 and delayed the first GPU
node by 0.36–0.59 ms against 0.05 ms with none (`plans/deepseek-v4.1-flash.md`, Section 8.4, on
that branch). Starting the row reads before graph launch (S15d there) changed no code-panel
decode speed beyond −0.1%, and prose was not measured. With the small default cache, Qwen4 prose
is expected to miss more often [est]: 300–600 page reads per C8 round at about 2.3–3.4 us each,
0.7–2 ms per round (3–10% of a C8 round), and at most about 0.4 ms per C1 K7 round (under 5%).
S8 measures this cost and decides the tier default.

## 8. Drafter

Causal DFlash2 is the only drafter, chain-only K0–7 with the per-batch K table and request-local
acceptance step-down that Flash-Next uses. MTP execution stays disabled: on Qwen3.8-27B, DFlash4
beat MTP3/4/5 at every concurrency C1–C4 (`docs/performance.md`, final configuration sweep).
Qwen3.6-35B-A3B is the counter-evidence: there MTP3 beat DFlash v1 (block 8) on code, story and
translation (`docs/performance.md`, "Decode throughput versus MTP3"). Stage S7a therefore A/Bs
the two drafters on Qwen4; MTP is built only if it wins.

## 9. Stages

Paths, scripts and directories named in the stage records below refer to the original development
machine and are provenance only; §1 is the portable procedure.

| Stage | Work | Gate |
|---|---|---|
| S0 | Upstream-sync verdicts for the commits after `92835052`; advance the watermark | documentation review |
| S1 | BF16 reference harness for Qwen4 (layer-streamed, generalized from the Flash-Next study harness): teacher logits, residual dumps, CALIB route counts, DFlash2 acceptance | the harness reproduces the HF `modeling_qwen4_moe.py` forward on a short panel |
| S2 | Quantization study: expert GPTQ+MSE against upstream's MSE round-to-nearest, shared expert NVFP4 against FP8, dense FP8 GPTQ against round-to-nearest | paired KL, top-1 and perplexity intervals on EVAL, HOLDOUT and confirmation panels select the recipe |
| S3 | Op geometry parameterization (Section 4.1) | FP64 oracle tests at Qwen4 shapes, compute-sanitizer memcheck and racecheck on changed kernels, `tools.kdev` speed sanity; Flash-Next Op tests unchanged |
| S4 | Family Program extraction | Flash-Next greedy output and continuation tests bitwise identical; real-artifact Engine suite with the helper off and on |
| S5 | Artifact contract, converter (exact repack of study payloads), binder, n-gram table builder and reader on `PagedRowStore` (Section 7.1), identity registration | exact codec oracle; every table row and page byte checked against the checkpoint shards; binder contract tests; the real artifact binds |
| S6 | Qwen4 text path | teacher-forced parity against the harness running the same quantized weights; chunked prefill against single steps; KL against BF16 within the S2 recipe value; retrieval sweep at 32K, 128K, 260K (the 27B maximum, the main pass gate), 600K and 1M, several depths and multiple keys per context, NVFP4 against BF16 KV; 600K and 1M failures are recorded as capacity data, not blockers |
| S7 | Causal DFlash2 companion (append converter, drafter Ops, execution) | Flash-Next's DFlash2 gate: fixed-K output identical to forced-adaptive K at the same verification width, rejected rounds leave complete state byte-identical, packed verification within the measured same-column numerical floor; spec-on against plain decode reported as first-divergence statistics (Section 9.6, finding 5); per-hop acceptance (against the harness where it can produce drafter references); retained, RAM and SSD continuation round trips |
| S7a | DFlash2 against MTP A/B: build an MTP chain only on an experiment branch, with p-less sampling at C1, C4 and C8 | MTP enters the product only if it beats adaptive DFlash2 across the workload set; otherwise the branch is discarded |
| S7b | Kernel tuning, after S6 passes accuracy and the 260K retrieval gate (and S7 for drafter Ops): profile a whole decode round at C1, C4 and C8 (p-less), rank Ops by round share, and tune each hot Op through `docs/maintainer/kernel-iteration.md` Layers 0–3 (`tools.kdev` recipe, bound, mma, Op sweep, production path) at Qwen4 shapes and the widths that occur | every Op above 2% of a round reaches at least 80% of its `tools.kdev` bound, or the record states why it cannot; FP64 oracles and sanitizers still pass; bitwise or oracle-checked outputs; end-to-end round time measured on a quiet host |
| S8 | Measure workspace and graph memory at C8/W8; finalize fixed-slot placement and the default KV capacity; measure n-gram misses and round time with the RAM tier off, at 1 GiB and at 4 GiB on code and prose | Section 6 table confirmed or corrected; p-less decode speed at C1, C4, C8 and C12 at 600K; the n-gram tier default (Section 7.1) decided |
| S9 | Frontend and serving: `reasoning_effort` (`high`, `medium`), tool-call parsing and serving (the template itself landed in S6) | upstream frontend goldens; OpenAI and Anthropic schema tests |

### 9.1 S1 results (2026-12-04)

The study harness `fnstudy` (`/home/battlefront/ai/study`) serves both Qwen4-family checkpoints;
`FN_TARGET=qwen4-35b-a3b` selects this geometry. It runs on the CPU (Ryzen 9 7950X3D, 12 threads,
torch 2.15). The HF reference and its tools are in `tools/reference/qwen4_35b_a3b/`, whose
README gives the commands and says why the harness stays outside the repository. Outputs are
under `/ssdpool2nvme/local_llm/qwen4-study`. The EVAL/CALIB panels are reused unchanged: the
Qwen4 tokenizer has the Flash-Next vocabulary and merges, and every panel sequence re-encodes to
identical ids.

**HF parity.** Panel: 5 x 512 tokens (`parity_4x512` plus row 0 with EOS at 100, 101 and 300,
which exercises the n-gram reset). Reference: the unmodified Transformers 5.26.0
`Qwen4MoeTextModel` in FP32. The checkpoint's n-gram hash constants equal HF's derivation.

| Candidate | Residual rel. L2, layer 0 / 19 / 39 | KL mean / max | Top-1 |
|---|---|---|---:|
| harness (A16: BF16 weights and projection outputs, FP32 residual) | 0.49% / 6.4% / 5.0% | 0.0070 / 0.58 | 97.3% |
| HF native BF16 | 1.34% / 10.0% / 7.1% | 0.0127 / 1.20 | 96.0% |

On every layer the harness is closer to the FP32 reference than HF's own BF16 execution is. Its
remaining distance is the BF16 rounding of weights and projection outputs, not a semantic
difference. Both BF16 profiles diverge most in the middle layers, peaking near layer 19.

**Teacher dumps.** BF16 teacher perplexity: EVAL 8.52 (16 x 2048) and CALIB 9.12 (32 x 2048).
Code, docs and news are within 10% of Flash-Next. The chat sources, which are recorded
Flash-Next sessions in Flash-Next's tool and reasoning protocol, reach perplexity 54 (EVAL) and
75 (CALIB). The worst tokens are protocol tokens; for example, Qwen4 predicts `<|endoftext|>`
after a tool-call `<|im_end|>`. S2 should therefore not read chat KL as model quality until those
sequences are re-rendered in the Qwen4 template.

**Route skew.** CALIB route counts are `routes/calib/routing_counts.npy`, `[40, 256]`, 524,288
selections per layer, plus `route-profile-calib.json` in the Flash-Next route-profile JSON shape.
Share of lookups in the coldest records:

| Panel | Coldest 5% (512 records) | Coldest 10% (1,024 records) | Zero-count records |
|---|---:|---:|---:|
| CALIB, own ranking | 0.26% | 1.03% | 12 |
| EVAL, own ranking | 0.21% | 0.93% | 19 |
| EVAL, CALIB ranking | 0.52% | 1.64% | — |

The DFlash2 acceptance part of S1 is not done yet.

### 9.2 S2 results (2026-12-05)

**Recipe.** The S2 study selected the following recipe for conversion. It moves two classes off
the plan's candidate: the shared expert and the attention input are FP8 rather than NVFP4.

| Tensor class | Format | Device bytes |
|---|---|---:|
| routed experts | NVFP4, GPTQ + MSE block scales (one matrix scale for gate/up, one for down) | 16.875 GiB |
| shared expert, hyper-connection down/up (with the final mixer), GDN input and output, attention output, head | FP8 row, GPTQ | 1.836 GiB |
| attention input parent `[q;k;v]` | FP8 row; q and k round to nearest, v GPTQ | 0.176 GiB |
| router and shared gate, GDN a/b, convolution and controls, QSA indexer, PLE projections, HC norms and inject, all norms | BF16 | 0.208 GiB |
| token embedding | BF16, mapped host memory | 0.947 GiB (host) |

Device weights total 19.09 GiB, 0.13 GiB more than the candidate. The text weights including the
embedding total 20.04 GiB (21.5 GB), excluding the 20.8 GB n-gram table and the drafter. With
these weights the Section 6 budget allocates 28.07 GiB and leaves 3.77 GiB spare.

**Method.** The work used the `fnstudy` A16 harness on the GPU (RTX 5090): BF16 effective
weights, no activation quantization and FP32 residual. Its code is `fnstudy/q4quant.py` and
`scripts/q4_{calibrate,eval,summary,check}.py` in the study tree; outputs are under
`/ssdpool2nvme/local_llm/qwen4-study/{quant,results}`. Calibration followed the Flash-Next
study:
- One BF16-teacher CALIB pass (32 × 2048) streamed unweighted FP32 `X^T X`.
- Experts used damping 0.01. Experts with fewer than 128 routes (286 of 10,240) fall back to
  round-to-nearest with the same MSE scales.
- Dense matrices fit on 24 sequences and chose damping from {0.01, 0.1, 0.3} on the other 8.
- GPTQ ran in the original column order with 128-column blocks.
- MSE scales are the 9-factor search; the attention-input parent shares one NVFP4 matrix scale.

Each variant changes one tensor class against the BF16 teacher; the recipe rows change all of
them. Panels: EVAL 16 × 2048, HOLDOUT 27 × 2048 and the confirmation panel 27 × 2048. CALIB
calibrates and EVAL decides; HOLDOUT and confirmation were not used for calibration or
selection. Intervals are 95% paired bootstraps over 10,000 whole-sequence resamples.

**Panel corrections.**
- **Chat.** Decisions use the non-chat sequences (EVAL 12, HOLDOUT 24, confirmation 24). The chat
  sequences are Flash-Next-protocol sessions (Section 9.1). Their KL is 3–15× the non-chat KL for
  every variant, so it measures protocol mismatch, not quality.
- **Noise floor.** Qwen4 has a large perturbation floor. Gaussian noise of relative RMS 0.3%,
  rounded to BF16, is a few ulps on half the elements of a class, 10× below FP8 row error. It
  already gives non-chat KL 0.013–0.016 and top-1 agreement of about 95.8%:

  | Noise on | EVAL KL | HOLDOUT KL |
  |---|---:|---:|
  | shared expert | 0.0127 | 0.0149 |
  | router | 0.0143 | 0.0162 |
  | GDN input | 0.0136 | 0.0159 |

  Any change cascades through route flips. A single class's KL is therefore read against this
  floor, and the comparisons below are paired.

**Q1. Experts: GPTQ+MSE against upstream's MSE round-to-nearest.** The baseline is upstream's
`stored_scale_mse`: divisor 2688/amax and an exhaustive search over E4M3 words. It is
reimplemented as a Triton kernel. Its words match upstream's CPU oracle exactly on real rows of
layers 0, 19 and 39, and its codes match except for the sign of zero.

| Non-chat | GPTQ+MSE KL | MSE-RTN KL | ΔKL (GPTQ − RTN) | ΔPPL |
|---|---:|---:|---|---|
| EVAL | 0.0488 | 0.0483 | +0.0005 [−0.0032, +0.0042] | −0.040 [−0.125, −0.007] |
| HOLDOUT | 0.0593 | 0.0584 | +0.0009 [−0.0019, +0.0041] | −0.006 [−0.025, +0.011] |

There is no KL difference, and the PPL edge for GPTQ on EVAL does not repeat on HOLDOUT. GPTQ+MSE
stays the recipe because it never measured worse. Upstream's calibration-free MSE-RTN is an
equal-quality alternative if the converter should not depend on CALIB. The routed experts carry
most of the recipe's KL: 0.049–0.059 of the 0.051–0.062 total.

**Q2. Shared expert: NVFP4 against FP8, and Q3. each FP8 class against NVFP4.** Each row is
non-chat KL on EVAL / HOLDOUT. Δ is NVFP4 minus FP8. "FP8 over floor" is the paired ΔKL against
the noise control.

| Class | FP8 KL | NVFP4 KL | Δ EVAL | Δ HOLDOUT | FP8 over floor (EVAL / HOLDOUT) |
|---|---|---|---|---|---|
| shared expert | 0.0138 / 0.0165 | 0.0190 / 0.0225 | +0.0052 [+0.0036, +0.0069] | +0.0060 [+0.0045, +0.0077] | +0.0010 / +0.0016 |
| HC down/up | 0.0153 / 0.0184 | 0.0277 / 0.0340 | +0.0124 [+0.0085, +0.0171] | +0.0156 [+0.0117, +0.0199] | +0.0025 / +0.0035 |
| GDN input | 0.0158 / 0.0187 | 0.0252 / 0.0294 | +0.0094 [+0.0064, +0.0130] | +0.0107 [+0.0083, +0.0133] | +0.0022 / +0.0028 |
| GDN output | 0.0152 / 0.0182 | 0.0242 / 0.0283 | +0.0090 [+0.0060, +0.0127] | +0.0100 [+0.0076, +0.0125] | +0.0024 / +0.0034 |
| attention output | 0.0132 / 0.0153 | 0.0179 / 0.0209 | +0.0047 [+0.0030, +0.0066] | +0.0056 [+0.0042, +0.0071] | +0.0004 / +0.0004 (CI includes 0) |
| attention input | 0.0140 / 0.0164 | 0.0213 / 0.0241 | +0.0073 [+0.0053, +0.0096] | +0.0077 [+0.0060, +0.0096] | +0.0012 / +0.0016 |
| head | 0.0006 / 0.0007 | 0.0066 / 0.0072 | +0.0060 [+0.0038, +0.0085] | +0.0066 [+0.0049, +0.0084] | — |

NVFP4 is worse for every class on both panels, and every paired interval excludes zero. The
head's NVFP4 top-1 is 3 points worse; the head is not routed, so its KL sits below the floor. No
FP8 class is unnecessary at hidden size 2048. Each FP8 class sits within 0.004 of the floor.

The FP8 shared expert and attention input were then tested in the whole recipe:

| Recipe change | ΔKL non-chat EVAL | HOLDOUT | confirmation |
|---|---|---|---|
| both FP8 | −0.0041 [−0.0058, −0.0025] | −0.0057 [−0.0073, −0.0044] | −0.0059 [−0.0075, −0.0044] |
| shared FP8 only | −0.0010 | −0.0022 | — |
| attention input FP8 only | −0.0024 | −0.0032 | — |

With both changes, top-1 improves by 0.28–0.43 points on HOLDOUT and confirmation, for 0.13 GiB
of VRAM. Decode reads 0.14 GB more per token at C1, against about 0.57 GB of routed-expert reads.
This is the trade the recipe takes.

**Q4. Router, GDN controls and indexer in FP8.** The router and GDN controls use FP8 row
round-to-nearest; the harness computes both projections in FP32.

| Class (BF16 size) | ΔKL vs its floor, EVAL | ΔKL vs its floor, HOLDOUT | Top-1 |
|---|---|---|---|
| router and shared gate (42 MB) | +0.0085 [+0.0053, +0.0119] | +0.0102 [+0.0075, +0.0130] | −1.3 points |
| GDN a/b (7.9 MB) | +0.0018 [+0.0007, +0.0031] | +0.0014 [+0.0006, +0.0022] | — |

- **Router:** does not tolerate FP8; it stays BF16.
- **GDN controls:** tolerate FP8 at about the floor, but FP8 would save 4 MB, so they stay BF16.
- **Indexer (26 MB):** 2048-token panels cannot measure it, because with budget 2048 every block
  is selected. A probe applied HF's selection rule to the teacher's attention inputs at all 10
  QSA layers with reduced budgets of 256, 512 and 1024 tokens. FP8 `index_qk_proj` (weight error
  2.6%) kept 98.9%, 99.1% and 99.4% of the BF16-selected groups. The worst single query position
  kept 90.6%, 93.8% and 96.5%. The indexer stays BF16 because its effect at the real budget and
  long context is unmeasured.

**Q5. Full recipe against Flash-Next's admitted thresholds.** These are all-sequence numbers, the
basis of the Flash-Next reports. Qwen4's all-sequence KL includes the off-protocol chat, so the
comparison is conservative.

| Panel | Selected recipe KL / top-1 / PPL (BF16 PPL) | Candidate recipe KL | Experts only KL | Flash-Next admitted KL |
|---|---|---:|---:|---:|
| EVAL | 0.1125 / 90.83% / 8.624 (8.483) | 0.1216 | 0.1090 | 0.1299 |
| HOLDOUT | 0.0957 / 91.05% / 6.624 (6.611) | 0.1036 | 0.0911 | 0.1068 (reused panel) |
| confirmation | 0.0819 / 91.49% / 5.958 (5.957) | 0.0889 | 0.0788 | 0.0892 |

Non-chat, the selected recipe measures:

| Panel | KL | Top-1 | PPL (BF16) |
|---|---:|---:|---|
| EVAL | 0.0510 | 92.09% | 4.606 (4.589) |
| HOLDOUT | 0.0616 | 91.72% | 4.826 (4.819) |
| confirmation | 0.0585 | 91.82% | 4.678 (4.661) |

The selected recipe is below Flash-Next's admitted KL on every panel. Every dense, shared and
head quantization together adds only 0.002–0.005 non-chat KL over the experts alone.

**Passkey retrieval.** This checks the GPTQ-on-q/k failure mode: on Qwen3.8-27B, GPTQ on q/k broke
8K needle retrieval in 5 of 10 runs while short-panel KL did not show it.
- **Setup:** `scripts/q4_needle.py`. Natural filler text (CALIB non-chat rows, reordered per
  seed) carries "The pass key is NNNNN. Remember it. NNNNN is the pass key." at relative depths
  0.1, 0.3, 0.5, 0.7 and 0.9, then "What is the pass key? The pass key is" and the answer.
- **Hit rule:** a hit means the teacher-forced argmax reproduces all six answer tokens (a space
  and 5 digits), which is exactly greedy generation of the key.
- **QSA:** beyond 2048 tokens the harness runs QSA as HF defines it: the BF16 indexer keeps the
  top 512 complete 4-token groups plus the tail. On CPU this path equals dense attention when
  every group is selected, and matches a brute-force reference for a budget-limited query.
- **Variants:** BF16 against the selected recipe. No q/k-GPTQ variant is a candidate.

| Length | Seeds per depth | BF16 hits per depth | Recipe hits per depth | Answer NLL, BF16 / recipe |
|---|---:|---|---|---|
| 8,192 | 10 | 10/10 at every depth (50/50) | 10/10 at every depth (50/50) | 0.055 / 0.058 |
| 32,768 | 2 | 2/2 at every depth (10/10) | 2/2 at every depth (10/10) | 0.077 / 0.106 |

The recipe matches BF16 in every cell, so it passes the at-most-one-miss criterion. Six seeds at
32K would have exceeded the 30-minute GPU budget, so 32K has 2 seeds per depth: each 32K pass of
5 sequences took about 9 minutes in the layer-streamed harness. 600K/1M retrieval stays in S6 on
the real Engine.

**Cost.** Wall time was 00:04–03:00. GPU time was 71.9 minutes in 16 locked steps:
- calibration: 343 s;
- each EVAL run: 180–230 s, with up to 10 variants;
- each HOLDOUT or confirmation run: 190–260 s;
- passkey retrieval: 34 minutes in 4 passes.

**Open questions.**
- Retrieval beyond 32K with q/k round-to-nearest and the BF16 indexer. S6 runs the 600K/1M
  checks.
- Re-rendering chat in the Qwen4 template would restore a chat panel; it is not needed for this
  decision.
- KL with A4 activations, which upstream's recipe allows for experts, is unmeasured. The product
  runs A16.

### 9.3 S3 results (2026-12-05)

Every Op in Section 4.1 has a registered Qwen4 geometry. Each geometry is one compile-time
descriptor in the Op's header with exactly two registered values, Flash-Next and Qwen4 (for
example `HyperConnectionGeometry`, `PleGeometry`, `QsaGeometry`, `GdnInputGeometry`,
`SwaGeometry`, `MoeGeometry`). Kernels are instantiated per geometry through tag or enum template
parameters, because nvcc rejects class-type template arguments on `__global__` templates. The
public Op selects the instantiation from its validated operand shapes and rejects any other shape
with `std::invalid_argument`. Workspace queries that depend on the geometry take it as an
argument. Flash-Next call sites name the Flash-Next value directly; the S4 family runtime passes
the leaf's value instead. Qwen4 tiles are Flash-Next tiles scaled to the new extents unless the
table names an upstream source; none was tuned (S7b).

Hardware and toolchain: RTX 5090, CUDA 13.1, `sm_120a`, Release, `-Werror`.

**Per-Op outcomes.** "SASS identical" means the Flash-Next kernels compile to the same instruction
streams as before (`cuobjdump -sass` against the base build).

| Op | Qwen4 geometry | Outcome |
|---|---|---|
| `hyper_connection` (broadcast, read, inject) | hidden 2048, rank 256, flat 8192 | done; every route (SIMT decode, small-T Tensor Core 2–287, finish, prefill MMA from 288) re-derived for 2048/256; the 287/288 crossover is measured for both geometries (§9.14). `inject_joined` (the helper join) stays Flash-Next-only. |
| `stream_mean` | hidden 2048 | done; block of hidden/8 threads; SASS identical. |
| `ple` (decode rows, inject, snapshot) | 16 x 128, 130-byte int8 rows, 8192 channels | done; geometry chosen by record width or residual width; SASS identical. |
| `moe_route` | 256 experts, top-8, shared gate row 256 of 288 | done. |
| `moe_expert_record`, `moe_experts`, `moe_activation_quantize` | H 2048, I 512, 1,769,472 B NVFP4 records, FP8 shared expert | done for A16 and A8, T=1–16384, both contribution storages; tiles scaled from Flash-Next (upstream's dense bank cannot address slots). The FP8 row-scaled shared expert (gate and up [512,2048], down [2048,512], three FP8 Linear-format Weights) runs inside `moe_experts` as the last job, with new FP8 row codecs; this keeps the FP32 slot-order contribution sum. A separate Linear path was rejected because it would round the shared expert's output to BF16 before the shared-scale-weighted add. |
| expert cache (admit, commit, borrow/return, fill, window, stage, defer) | E 256, top-8 | done; tables, owner codes and bitsets from the geometry; every Qwen4 record in pool 0. |
| `moe_experts_local_partial`, cache refill/mirror Ops, `moe_expert_residency_commit` | — | deferred: helper and F3 flex-refill Ops that Qwen4 (fixed slots, empty tail, no helper) never calls. |
| `qsa` (append, index select, selected attention) | 16/2 heads, group 8, native capacity 1,048,576 | done; Op capacity bound raised to 1,048,576 and a 2^24-page bound added for the 32-bit row index; attention and merge templated on the head count, with the 8 group heads in rows 0–7 of the 16-row MMA tile; SASS identical. |
| `gdn_input_proj` FP8 (projection, conv snapshot, conv record) | `[12288,2048]`, 8192 conv channels | done; A16Only with the Flash-Next B/W domains; Flash-Next schedules scaled. |
| `gdn_gating_packed`, `gdn_replay` | 64 rows (Hv 32); 30 layers, 16/32 heads, 8192 channels | done; `gated_delta_net`, `causal_conv1d_silu_split` and `gated_rmsnorm` confirmed generic with Qwen4 cases; `bf16_projection` gains [64,2048] for the a/b gates. |
| `attn_input_proj` FP8 | `[9216,2048]`, rows q 4096, k 512, gate 4096, v 512 | done; A16Only; FP8 [14336,5120] tiles reused at the new shape (upstream's FP8 [2048,*] tiles belong to a sliced-K/TMA family this fork lacks). |
| FP8 Linear | `[2048,4096]`, `[248320,2048]` | done; mixer output on the Flash-Next routes; head on the vocabulary tiers with 16 K-warps whenever 1024 divides K. |
| DFlash2 drafter Ops | hidden 2048, 16/2 heads, causal W=2048 | done; `swa` gains `SwaGeometry` with an explicit `SwaMask` (causal per upstream `cb6b94f05`, upstream split table, FP32 split partials); `grouped_dynamic_conv` and `dflash2_path_select` register D=2048; `normalized_rope_kv_append` 2 KV heads; `rope` 16/2 at theta 1e7; `linear_kv_projection` QKV table; seven NVFP4 drafter Linear shapes. |

**Oracle.** Every Op test passes on the merged tree, both the unchanged Flash-Next cases and the
new Qwen4 cases, against each Op's independent FP64 or exact oracle and its existing criterion.
The Qwen4 cases cover each route the dispatcher can select: decode, verification widths and
prefill sizes. The Op tests print error magnitudes only on failure, so the record is pass at the
criterion. The exceptions are swa, whose worst gross-error ratio is 0.99 of its limit (B=12, T=4,
9-token context; long contexts 0.23–0.36), and the normalized_rope_kv_append pair error of 0.0076
against 0.008.

**Sanitizers.** compute-sanitizer memcheck reports 0 errors and racecheck 0 hazards on every
changed kernel with shared-memory staging, asynchronous copies or warp-level synchronization: the
Op tests' `--sanitizer` sets, which include the Qwen4 cases, or the full test where it has none.

**Flash-Next identity.** A digest harness ran Flash-Next-geometry Ops on fixed pseudo-random inputs
and hashed every output (108 outputs): hyper_connection read, final read and inject, plus
stream_mean, at T=1, 2, 3, 8, 9, 12, 32, 33, 159, 160 and 300; moe_route; attn_input_proj NVFP4
[13312,2560]; gdn_input_proj FP8 [16384,2560]; FP8 Linear [2560,6144] and [248320,2560] at T=1 to
64. Built against the base commit (`8a84d01bd`) and the merged S3 tree, all 108 digests are
byte-identical, and the base itself reproduces across runs. The changed kernels' Flash-Next SASS
was also compared per group (hyper-connection, stream_mean, PLE and QSA: identical instruction
streams). On the merged tree all 83 kernel-labelled Op tests pass (`ctest -L kernel`, every
Flash-Next and 27B case unchanged), the whole tree builds with `-Werror`, and
`run-clang-tidy --changed 8a84d01bd` reports 0 diagnostics over 214 translation units.

**Speed sanity against the bound.** Cold L2, median µs. The bound is the `tools.kdev bound` floor
for Linear-shaped work and the compulsory-bytes DRAM roof (1674.5 GB/s) otherwise. `kdev bound`
has no MMA calibration for FP8 A16, so FP8 hyper-connection points use the DRAM roof. Timing A/Bs
were deferred because of host noise. This table is S7b's starting point.

| Op (Qwen4) | Point | Time µs | Bound µs | Share of bound |
|---|---|---:|---:|---:|
| hyper_connection read (with write) | T=1 / 8 / 32 / 4096 | 6.40 / 8.32 / 14.3 / 588 | DRAM roof | 40% / 32% / 21% / 9% (T≥32 Tensor-Core bound by the hi/lo split, as on Flash-Next) |
| stream_mean | T=4096 | 59.4 | DRAM roof | 84% |
| PLE inject (B=1) | W=1 / 8 / 32 / 4096 | 8.2 / 10.2 / 12.3 / 320 | 0.29 / 0.60 / 1.65 / 181 | launch-bound / launch-bound / launch-bound / 57% |
| gdn_input_proj FP8 [12288,2048] | T=1 / 8 / 32 / 4096 | 20.5 / 26.6 / 28.7 / 1026 | 15.1 / 15.2 / 15.6 / 812 | 74% / 57% / 54% / 79% |
| gdn_gating_packed H=32 | T=1 | 2.0 | — | launch-bound |
| gdn_replay_fold, 30 layers | T=8, B=4 | 360 | DRAM roof | 1.40 TB/s, 84% |
| qsa_index_select, C=1,048,576 | W=1 / 8 / 32 / 4096 (B=1) | 150 / 246 / 516 / 65,339 | DRAM roof | 54% / 33% / 16% / see finding 1 |
| qsa_index_select, C=1,048,576 | B=8, W=1 | 749 | DRAM roof | 86% |
| qsa_selected_attention, NVFP4 | W=1 / 8 / 32 / 4096 at C=1M | 18.4 / 22.5 / 49.2 / 2655 | DRAM roof | 4% / 26% / 47% / compute-bound |
| swa causal 16/2, L=2048 | T=1 / 8 / 16 | 14.3 / 14.3 / 14.3 | about 1 | latency-bound (split + reduce) |
| NVFP4 drafter gate_up [12288,2048] | T=1 / 8 / 32 | 14.3 / 16.4 / 22.5 | 8.5 / 8.6 / 9.0 | 59% / 52% / 40% |
| NVFP4 drafter down [2048,6144] | T=1 / 8 / 32 | 12.3 / 14.0 / 20.5 | 4.2 / 4.3 / 4.5 | 34% / 31% / 22% |
| NVFP4 drafter feature [2048,10240] | T=1 / 8 / 32 / 2048 | 16.4 / 18.5 / 30.7 / 590 | 7.1 / 7.2 / 7.5 / 51.3 | 43% / 39% / 24% / 8.7% (finding 3) |
| NVFP4 drafter qkv, o, conv, selector | T=1..32 | 6–10 | 0.2–1.9 | launch-bound |
| attn_input_proj FP8 [9216,2048] | T=1 / 8 / 4096 | 16.4 / 18.4 / 788 | 11.3 / 11.4 / 609 | 69% / 62% / 77% |
| FP8 Linear [2048,4096] | T=1 / 8 / 32 / 4096 | 10.2 / 16.4 / 16.4 / 373 | 5.02 / 5.07 / 5.25 / 271 | 49% / 31% / 32% / 73% |
| FP8 Linear head [248320,2048] | T=1 / 8 / 32 / 48 / 512 | 334 / 340 / 381 / 491 / 2487 | 304 / 306 / 314 / 318 / 2052 | 91% / 90% / 82% / 65% / 83% |
| moe_experts A16 (uniform routing) | T=1 / 8 / 32 / 4096 | 30.7 / 92.2 / 227 / 1417 | DRAM roof | 34% / 67% / 80% / compute-bound, 164 TFLOP/s |
| moe_experts A8 | T=1 / 8 / 32 / 4096 | 51.2 / 109 / 231 / 1358 | DRAM roof | 20% / 57% / 79% / compute-bound, 171 TFLOP/s |

**GPU time.** About 73 minutes of locked 5090 time over 27 steps, all of them correctness or
sanity runs with no timing A/B. Two steps account for most of it. The merged-tree Op suite took
23 minutes. One attention racecheck over the whole test hit its 25-minute limit in the unchanged
27B kernels, and was re-run on the FP8 kernels alone in 54 s (0 hazards). The per-group oracle,
sanitizer and bench steps took 1 to 10 minutes each.

**Findings for S4–S8.**

1. QSA prefill selection at 1M is slow: 65 ms per QSA layer per 4,096-token sub-chunk, about
   0.65 s per sub-chunk over the ten QSA layers, against 7.9 ms per layer for Flash-Next at
   262,144. The 32 MiB score cap (`kQsaScoreBytes`) leaves 32 queries per chunk at 262,144
   blocks: 128 serial chunks of a 32-CTA select on 170 SMs. The workspace stays bounded at
   40 MiB, which settles Section 10 risk 2 on memory. S6/S8 decides between a larger score cap
   (128 MiB gives 128 queries per chunk) and a select parallel across chunks; S3 leaves it unchanged.
2. Decode selection reads the FP32 block keys: 149 µs per QSA layer at C1 and 1M, and 749 µs at
   8 lanes (86% of the roof), about 1 GB per step at 8 × 1M (Section 10 risk 3).
3. The DFlash2 feature projection [2048,10240] and the context K/V projection have no prefill
   tiles: 590 µs against a 51 µs bound at T=2048. Flash-Next's drafter has the same gap; the 27B
   drafter's `nvfp4_dflash_feature_a16_tile` / `kv_a16_tile` routes are the model (S7b).
4. Values the S4 family runtime takes from the leaf geometry rather than Flash-Next literals:
   - the HC, PLE, QSA, GDN-input and SWA geometry values and their workspace arguments;
   - the GDN replay specification (30 layers, 16 key heads, 32 value heads, 8192 channels);
   - the drafter's query 4096, KV 1024, intermediate 7680, RoPE theta (1e4 against 1e7 for
     Qwen4) and 32/8 head views in `dflash.cpp`.
   `hyper_connection_inject_joined` stays Flash-Next-only (the helper join).
5. Inputs for the S5 converter and binder:
   - `A_log` and `dt_bias` are BF16 [32] in the checkpoint and are widened exactly to FP32;
   - PLE rows are 130-byte int8 records, `[130,16,T]` to the decode Op;
   - the PLE convolution state is BF16 [9,8192], 147,456 bytes per lane;
   - the shared expert is three FP8 row-scaled Weights.
6. Semantics: the Qwen4 PLE, GDN, QSA and drafter mathematics equal Flash-Next's except for
   geometry, RoPE theta of the drafter and the drafter's causal mask. The sources are the HF
   `modeling_qwen4_moe` (transformers in the study venv), the checkpoint configs and tensor
   shapes, and the S1 harness.
7. Points below 30% of their bound that are not launch-bound: `moe_experts` A8 at T=1 (20%,
   against 34% for A16) and the hyper-connection read from T=32 (Tensor-Core bound through the
   hi/lo operand split, as on Flash-Next). The FP8 shared-expert codec holds more registers than
   the NVFP4 codec; S7b checks register use and spills in the Qwen4 C64 and Down C16 expert
   kernels. Every route threshold in these Ops was measured on Flash-Next, not re-measured on
   Qwen4.

### 9.4 S4 results (2026-12-05)

**Design.** The Flash-Next Program is the Qwen4-family runtime in `src/targets/qwen4`, compiled
once per leaf into that leaf's namespace, as the Qwen3.6 family runtime is. A leaf's build defines
`NINFER_QWEN4_LEAF_NS`, `_GEOMETRY`, `_SPECULATION` and, for a leaf with a binder and package,
`_MODEL` and `_PACKAGE` (`impl/leaf.h`, CMake `ninfer_qwen4_leaf`). The leaf's `impl/geometry.h`
holds `struct Geometry` (the Op geometry descriptors of S3 plus layers, vocabulary and token
domain, n-gram EOS, RoPE theta, drafter attention geometry, intermediate width, RoPE theta,
feature layers and mask token) and the expert-helper trait `NINFER_QWEN4_LEAF_EXPERT_HELPER`.
`impl/config.h` derives every family constant from it (`kHidden`, `kLayers`, GDN heads from the
GDN input geometry, `kMoeExperts`, `kMoeTopK`, `kMoeExpertMaskWords`, `expert_record_bytes`,
the drafter's query/KV widths), replacing the Flash-Next-valued `ops::kFlashNext*`/`ops::kMoe*`
constants and the drafter literals of `dflash.cpp` (Section 9.3, item 4), including the DFlash2
context backup's KV-head count. Distinct namespaces make each instantiation distinct entities, so
both leaves link into one binary. The helper code (placement, mirrors, residency exchange,
`inject_joined`, `moe_experts_local_partial`) stays family code behind
`NINFER_QWEN4_EXPERT_HELPER` (the trait in a HIP build); `config.h` rejects the trait for any
geometry other than Flash-Next's. F3 flex refill is gated at compile time on
`kMoe.f3_records`. Adaptive DFlash2 width is the shared online picker
(`runtime/generation/adaptive_draft.h`), so no leaf carries speculation data. The EngineProgram surface (`runtime/engine/paged_program/engine_program_surface.inc`) is declared
by each leaf's package header in the leaf namespace, and each leaf's registry entry
(`construct_qwen3_8_flash_next` in `qwen3_8_flash_next/impl/registry_entry.cpp`) compiles with
its leaf, so `registry.cpp` and every other Engine file include no family header.

**What moved.** `impl/runtime/*`, `impl/engine/*`, `impl/ngram_table.*`, `impl/model_view.h` and
`impl/load/expert_record_source.*` moved from `src/targets/qwen3_8_flash_next` to
`src/targets/qwen4/impl`; Flash-Next keeps its binder, package, geometry, speculation tables and
registry entry; its `config.h` is gone. `src/targets/qwen4_35b_a3b` holds the Qwen4 geometry and an
empty speculation table, and its library instantiates every family layer below the Program
(Forward, State, drafter, PLE feeder, expert residency, n-gram reader) at the Qwen4 geometry; the
Program and EngineProgram instantiations need its `LoadedModel` and arrive with S5. Tests and the
parity tool compile as the Flash-Next leaf. `scripts/run-clang-tidy.py` analyzes each distinct
compile command of a translation unit, so both leaves' instantiations are checked.

**Reviews.** A correctness review found no changed Flash-Next value; its findings (the drafter
context backup still assumed 8 KV heads, Flash-Next speculation tables compiled for Qwen4, stale
Flash-Next shapes in comments and messages, an unused constant) were fixed. A design review kept
the macro-per-leaf design over class templates (about 12K lines of out-of-line members, and
optional helper members still need the preprocessor) and asked for leaf-owned speculation tables,
the registry split now rather than in S5, and per-configuration clang-tidy; all three were done.
Deferred: the compiled helper routing counts (`runtime/expert_helper_profile.h`) remain in the
family directory, consumed only by helper code; S8 turns them into a leaf placement prior when
Qwen4 needs a tail. An X-include-free EngineProgram (a class template over the leaf) was judged
optional. A fresh review of the fix-up confirmed the moved tables, accessor, backup arithmetic and registry code unchanged for Flash-Next; its findings (concurrent clang-tidy `--fix` runs of one source, duplicate configurations differing only in output files, a stale include and comments) were fixed.

**Gate.**

Hardware: RTX 5090 (CUDA 13.1, `sm_120a`, Release, `-Werror`, HIP helper build) and the R9700 at
`0000:13:00.0`; artifact `qwen3.8-flash-next-f3-fp8-nvfp4-dflash.ninfer` with its n-gram table.

| Check | Result |
|---|---|
| Greedy output against the base build (`0227a0892`), two prompts × (adaptive DFlash2, `--spec none`, helper on), 233–320 tokens each, `ninfer --greedy --print-token-ids` | text and token ids byte-identical in all 6 runs |
| Helper-off real-artifact suite: the 15 registered `ninfer_qwen3_8_flash_next_*_real_test` modes plus `--dflash-retained`, `--dflash-ram-tiers`, `--dflash-disk-tiers` | 18/18 pass |
| Helper-on suite: `--helper-smoke`, `--helper-mirrors` and the 15 registered modes with `--with-helper` | 16/17 pass; `--with-helper --program-parity` fails identically on the base build (Engine against Program greedy decode, first difference at token 3), so it is pre-existing: with the helper, greedy output depends on the mirror history, which the Engine and Program runs do not share |
| `-Werror` build, both leaves and every test | pass |
| `run-clang-tidy --changed 0227a0892`, every per-leaf configuration (71 TUs) | 0 diagnostics |
| CPU-labelled tests; fast unit tests (`ctest -E _real_test$ -LE slow`) | CPU pass; fast 179/179 pass (`ninfer_flash_next_kv_tiers_test` needs a short `TMPDIR`: its socket path overflowed under the worktree scratch directory, and it passes with `/build/q4s4tmp`) |

**GPU time.** About 59 minutes of locked time over 11 steps: greedy comparisons 5 minutes (base
and changed build, helper off and on), helper-off suite 23 minutes, helper-on suite 14 minutes plus
2 minutes confirming the `--program-parity` failure on the base, fast unit tests 15 minutes. From
06:57 the host's NVML no longer matched its kernel module (a driver package upgrade), so later
idle checks queried the 5090 from inside the dual container.

**Findings for S5–S8.**

1. S5 adds the Qwen4 binder (`NINFER_QWEN4_LEAF_MODEL`), package (`_PACKAGE`, including the
   surface) and a registry entry beside `construct_qwen3_8_flash_next`; the
   `ninfer_qwen4_35b_a3b` library then adds `NINFER_QWEN4_PROGRAM_SOURCES` and the EngineProgram
   wrapper, the first link of the whole Qwen4 instantiation.
2. The Qwen4 token domain (248077) is taken from the shared tokenizer; the S5 binder checks it
   against the artifact.
3. `round_timing.cpp` prices helper link bytes at Flash-Next record sizes; it is helper telemetry
   and inert on Qwen4.
4. The residency planner still derives F3 flex slots from spare memory; S8 must give Qwen4
   all-NVFP4 fixed slots with an empty tail (Section 7).
5. S7/S8 check the online adaptive-width picker against every fixed arm (§1.5).

### 9.5 S5 results (2026-12-05)

**Delivered.** The artifact contract `docs/maintainer/qwen4-35b-a3b-artifact.md`
(`qwen4-35b-a3b/nvfp4-fp8`, 792 objects), the converter `tools/convert/qwen4_35b_a3b`, the
n-gram table builder and verifier, the binder (`src/targets/qwen4_35b_a3b/impl/load`), the package,
EngineProgram and registry entry, and the core `PagedRowStore` under the family n-gram table.

- **Row store.** `PagedRowStore` (`src/core/paged_row_store.*`) and its test are byte-identical
  to `deepseek-v4.1-flash` (56222f415, 865e4e915), so the DeepSeek merge is an add/add without
  conflict. Its ranked-section load and `read_to_end` have no caller on this branch; they stay
  for that merge. The family `NgramTable` keeps the codec, hash and tier policy at the leaf's
  row width.
- **Converter.** An exact repack of the S2 payloads: FP8 GPTQ records and the NVFP4 expert store
  word for word, checked against `results/calibration.json` (method, damping, shape) and the
  expert manifest's calibration digest. One exception: the attention input's q and k rows are not
  study payloads (the study evaluated them on the fly), so the converter rounds them to nearest
  with the study's formula and the validator checks them against an independent NumPy
  table-search oracle. Matrix multipliers are `[40,256,3]` with gate equal to up, the
  `moe_experts` input without a copy; the shared expert's unit `shared_matrix_scales` live in one
  binder-owned device buffer rather than in the artifact.
- **Registry.** The Flash-Next registry instance became the template `construct_paged_program_target<P>`
  (`src/targets/registry_paged_program.h`), instantiated once per leaf.
- **Frontend.** The artifact carries the checkpoint's `tokenizer-compat/` tokenizer and Jinja
  template. The tokenizer has the registered 248077-token domain, but the shared frontend accepts a
  chat template only by registered digest and this one (`33d8fe1c...`) is not registered, so the
  Engine cannot build the Qwen4 frontend yet.

**Gate.** RTX 5090, CUDA 13.1, `sm_120a`, Release, `-Werror`, HIP helper build.

| Check | Result |
|---|---|
| Exact codec oracle | FP8 RTN against the NumPy table oracle on ties, signed zero, saturation and random rows; all 87,040 real q/k rows equal; n-gram codec against a scalar oracle (Python tests 16/16) |
| Artifact validation (`--validate-only`) | 792/792 objects exact; 10,240 expert records decode to the study words; FP8 sampled-row error against BF16 2.5–9.6% |
| N-gram table | every row and page byte of 160,003,584 rows / 5,161,406 pages equal an independent PyTorch re-encoding of the shards, read by tensor name (175 s) |
| Binder (real artifact, `ninfer_qwen4_35b_a3b_bind_real_test`) | pass: every view, unit shared scales, gate = up multipliers, 10,240 NVFP4G16 records, token domain 248077, Flash-Next artifact rejected; the C++ reader opens the real table, its constants equal the artifact's and gathered records equal the file bytes at their contract address |
| Qwen4-leaf reader on synthetic tables (`ninfer_qwen4_ngram_table_test`) | pass |
| Flash-Next greedy against S4 (`ninfer --greedy`, two prompts × default, `--spec none`, helper) | 6/6 token ids byte-identical |
| Fast unit tests (`ctest -E _real_test$ -LE slow`) | 181/181 pass (one skip: no 27B artifact) |
| `run-clang-tidy --changed 1f55e262b` (41 TUs) | 0 diagnostics |

**Reviews.** Correctness review of the row-store port: no defects. Correctness review of the
identity: the bind test's n-gram head-end bound was wrong (fixed: heads end at 160,003,086, the
last 498 rows pad to a multiple of 512), the q/k encoder's zero-multiplier rule disagreed with the
contract below 1e-30 (fixed), and non-family option errors named only Flash-Next (fixed). Design
review: kept the layout, converter-side q/k rounding and the registry template; it found the
frontend gap above and asked for an independent verifier source path and a real-table C++ check
(both done).

**Paths.** Artifact `models/qwen4-35b-a3b-nvfp4-fp8.ninfer` (21,538,576,896 bytes, written in
98 s, validated in 115 s); table `/home/battlefront/ai/qwen4-35b-a3b-ngram/ngram_table.int8.bin`
(21,141,123,072 bytes, built in 137 s), each with its receipt beside it.

**GPU time.** About 20 minutes of locked 5090 time in 4 steps: the bind test and Flash-Next
greedy 2.5 minutes, helper greedy 37 s, the fast unit tests 17 minutes. Conversion, table build
and both verifications ran on the CPU (about 15 minutes of heavy I/O, one pass at a time).

**Findings for S6–S8.**

1. The Engine needs the Qwen4 chat template before any Engine run: register the compat template's
   digest with semantics checked against the checkpoint's `encoding_qwen4.py`, part of S9, which
   S6 now depends on. Program-level parity can run without it.
2. Family error messages in `engine_program_impl.h` and the CLI/serve help still name
   qwen3.8-flash-next for every leaf.
3. S7's DFlash2 append needs a `dflash/` branch in the Qwen4 binder (the binder rejects extra
   objects) and an append mode in the converter.
4. S8 counts the 1 GB mapped-host embedding in the host-RAM budget; the residency planner's flex
   slots (S4 finding 4) are still open.

### 9.6 S6 results (2026-12-05)

**Delivered.**
- **Text path.** The family Program runs Qwen4 end to end. The one missing piece was
  `bf16_projection` at K = 2048: S3 registered only the GDN gates [64,2048], and the first prefill
  failed on the remaining shapes. It now also admits the QSA indexer key [128] and query [512],
  the MoE control rows [288] and the PLE value [2048] and key [8192] projections. Each takes the
  route of its K = 2560 counterpart, untuned. The Op test checks every route against the FP64
  oracle, and memcheck is clean.
- **Parity driver.** `tools/parity/qwen4` (moved from `tools/parity/qwen3_8_flash_next`) compiles
  once per leaf as `ninfer_<leaf>_parity`. A new `retrieval` mode scores the last K tokens through a
  last-logits Program: a prefill of T-K tokens, then K-1 teacher-forced single-token steps, with
  argmax over the token domain. Without a full-vocabulary logits buffer it reaches the native
  1,048,576-token capacity. `compare.py` accepts a `.npy` reference and a sequence subset.
- **Frontend (pulled forward from S9).** The shared frontend registers the Qwen4 template (digest
  `33d8fe1c…`) as `ChatTemplateSemantics::Qwen4`, following `encoding_qwen4.py`:
  - a leading `Reasoning effort is set to <effort>.` turn;
  - tight `<think>…</think>` blocks;
  - the `tool` role and tool-result reordering by `tool_call_id`;
  - the generation prompt `…<think>`, plus `</think>` when effort is off;
  - generation-recovery framing owned by the template.

  The tokenizer now honors the `tokenizer.json` normalizer (null for Qwen4, NFC for Qwen3.8) and
  `ignore_merges` (201 Qwen4 words), and tokenizes literal spans per segment as the encoder does.
  All 23 text-only upstream goldens (`85a856487`, `qwen4_goldens.json`) reproduce token for token,
  the 4 tool cases included. The 3 media goldens are out of scope. Effort mapping: none gives
  `high`, low gives `low`, xhigh gives `xhigh`, disabled thinking gives `off`; `medium` is rejected.
  The public `ReasoningEffort` has no `High` value, so capabilities advertise low and xhigh without
  a default. A review confirmed that the Qwen3.8 normalizer, merges, framing-token and recovery
  bytes are unchanged.
- **Identity in messages.** The family EngineProgram errors and the CLI/serve help name the leaf
  instead of qwen3.8-flash-next (Section 9.5, finding 2).

**Gate.** RTX 5090, CUDA 13.1, `sm_120a`, Release, `-Werror`. Artifact
`models/qwen4-35b-a3b-nvfp4-fp8.ninfer`; n-gram table on the boot disk. Prefill uses the product
chunking (4,096 / 16,384) unless noted.

Parity and decode-forced rows use the B=1 decode CUDA graph where named; split and retrieval step
eagerly through one-token prefill calls. The harness reference is the S2 recipe (`recipe+shared=fp8,attn_in=fp8`) in the fnstudy A16
harness on the S1 parity panel (5 × 512, EOS row included). It ran on the CPU
(`scripts/q4_parity_reference.py`, about 4 minutes), because host CUDA no longer initializes after
the 06:57 driver package upgrade (error 804); its 0.0071 therefore also includes the CPU-versus-GPU harness difference. The BF16
teacher is S1's.

| Check | Result |
|---|---|
| Teacher-forced prefill against the harness recipe, A16, BF16 KV | KL 0.0071 (p50 0.0005, p99 0.099, max 0.63), top-1 96.95%; per sequence 0.002–0.013 |
| Same, A8 prefill (product) | KL 0.0121, top-1 96.1% |
| Decode path (decode-forced, B=1 graph replay) against the harness recipe | KL 0.0067, top-1 96.8%; against the engine's own prefill 0.0071 |
| Engine against BF16 on the parity panel (A16 / A8) | 0.028 / 0.034; the harness recipe itself measures 0.029 |
| KL against the BF16 teacher, EVAL 16 × 2048, A16, BF16 KV | all sequences 0.1043, top-1 90.79% (S2 recipe: 0.1125, 90.83%); non-chat 0.0505 (S2: 0.0510) |
| Same, A8 prefill (product) | all sequences 0.1138, top-1 90.52%; non-chat 0.0534 |
| Chunked prefill against single steps (split, K = 64) | parity panel, A16: KL mean 0.0068, top-1 96.6%. EVAL, A16: KL mean 0.044 (non-chat about 0.01, chat 0.07–0.27), top-1 96.6%; A8: 0.072, top-1 93.2% |
| Decode path against BF16, EVAL (decode-forced, every position a B=1 graph step) | all 0.1099, non-chat 0.0503 (prefill 0.0505), top-1 90.73% |
| Fast unit tests (`ctest -E _real_test$ -LE slow`), frontend test with the Qwen4 goldens and the Qwen3.8 tokenizer, `run-clang-tidy --changed 9b7e42820` (38 TUs) | 181/181 pass; frontend pass; 0 diagnostics |
| Public Engine (`ninfer --greedy`, chat template, NVFP4 KV) | correct answers with thinking on (reasoning split, then answer) and off; three 262K needle prompts (`--messages`, thinking off) return the exact key |

The split distance is consistent with precision; no defect was found. The evidence, paired
against the BF16 teacher:
- **Non-chat rows.** Decode-forced EVAL is 0.0503 against 0.0505 for prefill. Decode is closer
  on 6 of the 12 rows, and the differences are -0.0035 to +0.0012.
- **Chat rows.** Three of the four chat rows move by +0.025 to +0.044. This matches a benign
  perturbation on the same rows: A8 against A16 prefill moves them by +0.025 to +0.034, against
  at most 0.003 on non-chat rows.
- **Where it concentrates.** The largest split KLs are at ambiguous positions (line numbers in
  recorded tool listings).

The split KL is larger than Flash-Next's M1 split (at most 0.022), which fits Qwen4's large
perturbation floor (Section 9.2). Sub-chunk size does not change the reference: 512 and 4,096
give identical split results at T = 2048.

**Retrieval.**
- **Hit rule:** a hit means the stepped argmax reproduces all six answer tokens, which is exact
  greedy retrieval.
- **Construction:** S2's (`scripts/q4_needle.make_panel`) at 32K, so the keys equal S2's. Beyond
  32K, the same text with filler from all 84 non-chat panel rows, repeated per seed with a fresh
  permutation.
- **Grid:** depths 0.1, 0.3, 0.5, 0.7 and 0.9, one key per seed and depth.
- **Scripts:** `scratchpad/claude/s6/needle_{panel,score}.py`. Results are under
  `/ssdpool2nvme/local_llm/qwen4-study/s6/needle`.

| Context | KV | Keys per depth | Hits | Per depth | Answer NLL mean / max | Prefill s per sequence |
|---|---|---:|---|---|---|---:|
| 32,768 | NVFP4 | 2 | 10/10 | 2/2 at every depth | 0.109 / 0.253 | 1.8 |
| 32,768 | BF16 | 2 | 10/10 | 2/2 | 0.101 / 0.193 | 1.9 |
| 131,072 | NVFP4 | 2 | 10/10 | 2/2 | 0.176 / 0.305 | 7.8 |
| 131,072 | BF16 | 2 | 10/10 | 2/2 | 0.207 / 0.590 | 8.1 |
| **262,144** | **NVFP4** | 3 | **15/15** | 3/3 | 0.069 / 0.338 | 16.9 |
| **262,144** | **BF16** | 3 | **15/15** | 3/3 | 0.071 / 0.272 | 17.7 |
| 614,400 | NVFP4 | 2 | 10/10 | 2/2 | 0.046 / 0.238 | 55.1 |
| 614,400 | BF16 | 1 | 5/5 | 1/1 | 0.028 / 0.069 | 70.3 |
| 1,048,576 | NVFP4 | 2 | 10/10 | 2/2 | 0.033 / 0.177 | 141.7 |
| 1,048,576 | BF16 | — | not run: 25.9 GB of QSA state leaves no room for the expert slots | | | |

- **Reading of the gate:** each sequence holds one needle. "Multiple keys" means distinct keys per
  depth and context, so the hit counts bound the hit rate only loosely (15/15 is at least about
  80% at 95% confidence). The NVFP4-against-BF16 evidence is the paired answer NLL.
- **Gate:** the 262,144 gate passes with both KV formats, and the public Engine confirms three
  needles. Every scored sequence reproduced all six
  answer tokens. At 32K the answer NLL (0.109) matches S2's harness recipe (0.106).
- **Capacity:** at 614,400 tokens, BF16 KV needs 15.1 GB of QSA state. The residency planner
  then keeps 7,843 of the 10,240 expert records in VRAM slots and serves the rest from the mapped
  host tail (about 1.3× slower prefill). Retrieval is unaffected.
- **Memory:** NVFP4 QSA state measures 9,972 bytes per token (2.61 GB at 262,144; Section 6
  estimated 9,720). BF16 measures 24,692 bytes per token.

**Reviews.**
- **Parity driver:** a correctness review found no high-severity defect. Its fixes:
  - retrieval scored only K-1 answer tokens;
  - the bench miss bytes used the Flash-Next record size;
  - lanes-bench used the Flash-Next QSA capacity and the build-level helper macro;
  - argmax ran over padding rows;
  - `--sequences` was not validated;
  - four family window errors still named Flash-Next.

  All were fixed before the first GPU run of changed code.
- **Design challenge:** the review asked for the paired-to-teacher and same-row noise evidence
  now in the split paragraph, a public-Engine needle check (done), and explicit wording on the
  reading of the keys and on which path each number uses. It found no ownership violation.
  `movement_replay.py` and `replay_cache.py` stay in `tools/parity/qwen3_8_flash_next`, because
  they model the helper and F3 policy that only Flash-Next runs.
- **Frontend:** reviewed by its implementer's own reviewer (an empty tool result merged two
  newlines; fixed) and by an independent reviewer, who found no defect.

**GPU time.** About 83 minutes of locked 5090 time over 13 steps, including two that failed in seconds. The
fast unit tests took 18 minutes. The
1M rows took 24 minutes and the 262K rows 9 minutes. The parity reference
ran on the CPU.

**Findings for S7–S9.**
1. The Section 7 expert placement is not what the planner does. With large KV (BF16 at 600K) it
   silently moves records to a host tail, and with spare memory it reports "F3 over idle QSA
   extents" (S4 finding 4). S8 must make the fixed-slot, empty-tail placement explicit and decide
   the 1M NVFP4 / C8 budget from the measured 9,972 bytes per token. Resolved in S8 (§9.8).
2. Prefill speed (B=1, NVFP4, not tuned): 18K tok/s at 32K, 15.5K at 262K, 11.1K at 614K and
   7.4K at 1M (142 s for a 1M prompt). QSA selection dominates growth with context, as Section 9.3 finding 1
   predicted. S7b should take the `kQsaScoreBytes` or parallel-select decision from these
   numbers.
3. Prefill and decode logits differ by KL 0.007 on clean text and up to 0.27 on chat rows
   (precision, as above). Exact-output comparisons, such as Engine A/Bs and identity gates, must
   therefore run the same path on both sides.
4. S9 still owns:
   - an explicit `reasoning_effort: "high"` (and Anthropic `effort: "high"`), which returns 400
     because the public enum lacks `High`;
   - `medium`;
   - serving schema tests;
   - tool-call parsing of Qwen4 output.

   Qwen4 tool-call output parsing and the tight `<think>` framing in the tool parsers are
   unverified. Only rendering is checked by the goldens.
5. S7 gate: prefill against single steps agrees at 96.6% top-1, so "greedy output identical with
   speculation on and off" holds only if verification (T = K+1) and decode (T = 1) are row-invariant
   for every Op on the Qwen4 shapes. S7 must either show that or compare spec-on against a fixed-K0
   run on the same verification path.
6. Cold-start expert misses: the first decode rounds of a fresh Engine report 30–40 tail misses
   per round (115 MB of link traffic) with no tail configured; a long run settles at 0.3 per round.
   S8 checks placement telemetry and startup residency. Resolved in S8: no misses (§9.8).
7. `--expert-route-profile` writes the Flash-Next identity and F3 codec fields from family code,
   so on Qwen4 it would mislabel its snapshots. S8 owns placement telemetry. Resolved in S8: the
   writer takes the leaf's binder identity (§9.8).

### 9.7 S7 results (2026-12-05)

**Delivered.**
- **Converter.** `tools/convert/qwen4_35b_a3b/dflash` appends the 66-object companion (artifact
  contract, Section 11) over the shared transport `tools/convert/common/dflash2.py`, which Flash-Next
  now also uses (same inventory, same bytes). It checks the checkpoint config, including
  `is_causal`, RoPE theta 1e7, the 16/2 heads and target layers `[19,23,27,31,35]`. Output
  `models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer` (21,943,792,640 bytes, 55 s, 858 objects); the
  base artifact is unchanged.
- **Binder.** One family companion binding, `src/targets/qwen4/impl/load/dflash_companion`, at
  the leaf's drafter geometry, called by the Flash-Next and Qwen4 binders: all-or-nothing, NVFP4
  matrices with checked weight divisors, kernels and codebooks in their direct layouts. Every
  NVFP4 `Weight` view (27B, Flash-Next, Qwen4) now comes from `artifact::materialized_nvfp4_weight`.
  The bind test checks every companion view, and the base artifact still binds without one.
- **Drafter Ops and execution.** S3 delivered the Ops at Qwen4 geometry (causal `SwaMask`, FP64
  oracles, memcheck) and S4 the geometry-parameterized family drafter. S7 needed no runtime change:
  the family DFlash2 path runs at Qwen4 geometry once the companion binds.
- **Tests.** The family real-artifact suite (`tests/targets/qwen3_8_flash_next/test_engine_real.cpp`)
  compiles per leaf. For Qwen4 it registers `program-parity`, `reuse-parity`, `verify-parity` and the six DFlash2 modes (no default
  mode: its B1/B4 teacher-forcing bounds are Flash-Next measurements). The step-down case derives
  its widths from the leaf's table.
- **Speculation table and default.** Measured primary-only rows (below) and a startup default of
  adaptive DFlash2 with a K3 ceiling when the companion is present.

**Gate.** RTX 5090, CUDA 13.1, `sm_120a`, Release, `-Werror`; companion artifact, n-gram table on
the boot disk, NVFP4 KV. The gate is Flash-Next's: exact equality only between runs of the same
verification width, and verification checked against decode numerically.

| Check | Result |
|---|---|
| `verify-parity`: packed verification (width 2–8) against B=1 decode on the same history, against the measured same-column floor | pass at every width; top-1 128/128 (W2) to 510/512 (W8); KL p50 1.6e-4–3.1e-4, p99 0.005–0.071, max 0.009–0.47 (floor max 0.18) |
| `dflash-program`: fixed K equal to forced-adaptive K (C1/C2, K0–K7, greedy and sampled); rejected, partial and root-only rounds leave complete state byte-identical; request step-down | pass (all 10 cases token-identical) |
| `dflash-engine`, `dflash-retained`, `dflash-ram-tiers`, `dflash-disk-tiers`, `dflash-live-tiers` (fixed K7: cyclic drafter context, pending features and calibration through retained, RAM, SSD and live suspension) | pass |
| `program-parity`, `reuse-parity` | pass (64 tokens equal after a 17,000-token prompt; retention equals every floor distribution) |
| Bind test with and without the companion; startup default test; after the binding refactor, the Qwen4 and Flash-Next `dflash-program` cases and the artifact/load-plan unit tests | pass |
| Fast unit tests (`ctest -E _real_test$ -LE slow`), `run-clang-tidy --changed 76c971cd7` | 181/181 pass (one skip: no 27B artifact); 0 diagnostics |

**Spec-on against plain decode** (greedy lanes-bench, 512 outputs per row, first differing
generated token per row, -1 = none):
- C1: identical to plain decode for every arm K0–K7.
- DFlash2 K0 (width 1): identical to plain decode at C1, C4 and C8, so the drafter's bookkeeping
  does not perturb the target.
- C4 and C8 with K ≥ 1: rows diverge between token 2 and 351 (C4 K3: -1, 62, 25, 209; C8 K1: -1,
  62, 25, 209, 40, 2, 18, 54). Wider verification rows change the B>1 arithmetic profile, as
  `verify-parity`'s KL distribution shows; the divergence margin at each first difference is not
  measured.

**Per-hop acceptance.** The S1 harness cannot produce Qwen4 drafter references: its DFlash2
(`fnstudy.dflash`) is fixed to Flash-Next's non-causal geometry, and host CUDA is unavailable.
Substitutes: native realized accept walks on the S6 EVAL panel (`dflash-acceptance`, 16 × 2048,
K3, temperature 1, top-k 20, top-p 0.95, frontier every 64 tokens): 496 rounds, mean accepted
length 1.77, conditional hops 0.46 / 0.49 / 0.37; and the lanes-bench hops below. Acceptance
falls with depth (greedy C1: 0.69, 0.68, 0.57), unlike Flash-Next's flat profile; an independent
CPU drafter oracle would separate model behavior from a composition defect (feature taps, mask
offset, convolution phases) and is still owed before S7a.

**Speculation table** (fixed-arm fresh-process lanes-bench, 4096-token prompts, 512 outputs,
context 8192, one repeat; decode tok/s). The product table uses the p-less run.

| Sampler | C | none | K0 | K1 | K2 | K3 | K4 | K5 | Default |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| p-less 1.5 | 1 | 252 | 230 | 270 | 309 | **376** | 344 | 376 | 3 |
| p-less 1.5 | 4 | 722 | 701 | 776 | **859** | 799 | 758 | 760 | 2 |
| p-less 1.5 | 8 | 1123 | 1095 | **1227** | 1215 | 1110 | 975 | 863 | 1 |
| p-less 1.5 | 12 | **1422** | 1391 | 1407 | 1296 | 1205 | 985 | 893 | 1 |
| greedy | 1 | 253 | 229 | 314 | 378 | 405 | 408 | 394 | — |
| greedy | 4 | 725 | 701 | 877 | 893 | 901 | 840 | 793 | — |
| greedy | 8 | 1129 | 1093 | 1307 | 1237 | 1208 | 1037 | 950 | — |

Greedy K6/K7: C1 388/392, C4 760/784, C8 816/789. Rows: C1; C2–C4 use C4; C5–C10 use C8; C11–C12
use C12. K6 and K7 are fixed arms only.

**Reviews.** Correctness review of the converter, binder and per-leaf test: the hard-coded
Flash-Next table expectations in the step-down case (now derived from the leaf's table), the
n-gram table path not forwarded by the test runner, and the default suite's Flash-Next bounds (the
Qwen4 default mode is not registered); all fixed. A second review of the table and fixes found no
logic defect (the missing §9.7 reference and CLI wording are fixed). The design-challenge review
asked for the p-less table with C12 (done), the vocabulary in the converter geometry (done),
program-parity and reuse-parity for Qwen4 (run and registered), and one companion binding
instead of two copies (done, reviewed: no defect), and raised the items below.

**GPU time.** About 39 minutes of locked 5090 time over 6 steps, 17 of them the fast unit tests.
Conversion ran on the CPU (55 s).

**Findings for S7a–S9.**
1. AGENTS.md's module table has no row for the `src/targets/qwen4` family; it should name the
   family loader fragments (`impl/load/expert_record_source`, `impl/load/dflash_companion`) as
   family-owned, with each leaf owning its binder. The 27B binder still reads its divisors as raw
   bits through its own `read_u32_le`.
2. A CPU drafter oracle at Qwen4 geometry (from upstream `cb6b94f05`) on engine feature dumps, per
   hop, before S7a compares DFlash2 with MTP.
3. At C12, plain decode beats every DFlash2 arm by 1% or more, and DFlash2 K0 costs 2–9% against
   plain decode at every C (drafter context upkeep). The step-down floor is K0, not "none"; S8
   should measure whether high-concurrency rounds should leave the drafter idle.
4. The table is one repeat; C1 K3/K5 and C8 K1/K2 are within noise. S8 repeats close cells and
   measures C2 and C6.
5. Divergence margins at the C4/C8 first differences are unmeasured.
6. `startup_options.cpp` branches on three identity strings for speculative defaults; the registry
   entry should own them.
7. The family test file lives under `tests/targets/qwen3_8_flash_next`; it belongs in
   `tests/targets/qwen4` with `test_ngram_table.cpp`.

### 9.7b S7b gap checks and first decode-round profile (2026-12-05)

Status: both measurement jobs are complete (retrieval gap checks and the first profile with bounds). No S7b tuning has started; the branch passes to another developer at this point.

Binaries: the S6 build of `76c971cd7` (code identical to this branch's base), RTX 5090, CUDA 13.1,
`sm_120a`, NVFP4 KV, product chunking (4,096 / 16,384). The host was noisy: CPU iowait 37–44% over
every step (from `/proc/stat`), so every time below is attribution, not a final speed number.

**Retrieval (S6 gaps).** Multi-needle: one context per seed holds three labelled keys
(`copper`, `violet`, `harbor` vaults, depths 0.2 / 0.5 / 0.8, order shuffled per seed). Each key is
scored separately by a question naming its label, with exact greedy retrieval of all six answer
tokens (parity `retrieval` mode, two seeds per length). Public Engine: `ninfer --greedy`, chat
template, thinking off, on S6 needle rows with S6's question (`--messages`).

| Check | Context | Hits | Answer NLL mean / max | Prefill s |
|---|---:|---|---|---:|
| Multi-needle, 3 keys per context | 32,768 | 6/6 (2/2 per depth) | 0.033 / 0.084 | 1.9 |
| Multi-needle | 131,072 | 6/6 | 0.042 / 0.077 | 7.8 |
| Multi-needle | 262,144 | 6/6 | 0.013 / 0.022 | 16.9 |
| Public Engine, depths 0.5 and 0.1 | 614,400 | 2/2 exact keys | — | 55.3 |
| Public Engine, depths 0.9 and 0.3 (prompt 1,047,990 tokens) | 1,048,576 | 2/2 exact keys | — | 142.2 |

**Decode-round profile.** nsys (`--cuda-graph-trace=node`) of `lanes-bench --spec none`, p-less
1.5 (seed 7), on S7's 4,096-token prompts and on 131,072-token S6 needle rows. Only the
full-width rounds after every prefill count (at 128K, C4 768 and C8 1,536 outputs per request
leave 515 and 947 full-width rounds). Node tracing inflates round time by about 1.2×: short-context
round 4.76 / 6.36 / 7.95 ms at C1 / C4 / C8 against 3.97 / 5.54 / 7.13 ms unprofiled (S7 `knone`).
At 128K: 4.99 / 7.17 / 9.04 ms. The GPU is busy 80–84% of each round. The other 16–20% is
host and inter-graph gaps (two graphs per round), not attributed here.

Op share of round time:

| Op | Short C1 / C4 / C8 | 128K C1 / C4 / C8 |
|---|---|---|
| `moe_experts` (routed + shared) | 19.9 / 26.9 / 35.4% | 19.1 / 24.3 / 31.0% |
| MoE control chain: expert cache admit/stage/fill/defer/commit + `moe_route`/group + `bf16_projection` [288] | 20.1 / 16.2 / 13.7% | 19.0 / 14.6 / 12.2% |
| `hyper_connection` (read + inject, 80 each per round) | 13.6 / 12.7 / 11.2% | 13.0 / 11.3 / 10.0% |
| `gdn_input_proj` FP8 [12288,2048] | 10.9 / 8.2 / 7.4% | 10.3 / 7.3 / 6.6% |
| `qsa_index_select` (decode) | 2.6 / 2.1 / 1.9% | 6.2 / 9.2 / 11.6% |
| FP8 head [248320,2048] | 6.4 / 4.8 / 3.8% | 6.0 / 4.2 / 3.4% |
| FP8 mixer output [2048,4096] | 5.4 / 4.4 / 3.9% | 5.2 / 3.8 / 3.5% |
| `gated_delta_net` recurrent | 2.0 / 3.5 / 4.5% | 1.9 / 3.1 / 4.0% |
| `attn_input_proj` FP8 [9216,2048] | 2.8 / 2.3 / 1.9% | 2.6 / 2.0 / 1.6% |
| GDN conv, gating and gated norm | 2.0 / 2.4 / 2.0% | 1.9 / 2.1 / 1.8% |
| `qsa_selected_attention` | 2.3 / 1.9 / 1.8% | 2.2 / 1.6 / 1.7% |
| Other `bf16_projection` routes ([64], [128], [512], PLE [2048], [8192]) | 2.8 / 2.2 / 1.8% | about the same |

Measured time against the bound. The Linear bounds come from `tools.kdev bound` (FP8/BF16 A16 with
the machine's `kdev mma` calibration). The others are DRAM roofs (1,674.5 GB/s) of the compulsory
bytes.

| Op, per call | Measured µs, C1 / C4 / C8 | Bound µs | Share of bound |
|---|---|---|---|
| `moe_experts` per layer | 23.7 / 42.8 / 70.3 | 10.3 / 34.2 / 62.6 (8 records + shared expert at C1; uniform-routing distinct experts 30.6 / 57.5 at C4 / C8) | 44 / 80 / 89%; correlated routing lowers the bound, so these overstate |
| MoE control chain per layer | 23.9 / 25.7 / 27.2 | about 0.7 (the [288] projection; the rest are single-CTA control kernels with no DRAM bound) | launch and latency bound, about 8 launches per layer |
| `hyper_connection` read | 7.05 / 9.0 / 9.9 | about 2.6 (S3's 40% point at T=1) | about 36%; decode grids are 128–132 CTAs |
| `gdn_input_proj` | 17.4 / 17.5 / 19.8 | 15.1 / 15.1 / 15.2 | 87 / 86 / 77% |
| FP8 head | 303 / 304 / 306 | 304 / 305 / 306 | about 100% |
| FP8 mixer output | 6.4 / 7.0 / 7.8 | 5.0 / 5.0 / 5.1 | 78 / 72 / 65% |
| `attn_input_proj` | 13.2 / 14.5 / 14.8 | 11.3 / 11.3 / 11.4 | 86 / 78 / 77% |
| `gated_delta_net` per layer | 3.2 / 7.4 / 12.1 | 1.25 / 5.0 / 10.0 (FP32 state read; the write-back stays in L2) | 40 / 68 / 83% |
| QSA `stream_score` at 128K, per layer | 12.9 / 46.6 / 85.1 | 10.1 / 40.2 / 80.6 (FP32 block keys, 128 B per token) | 78 / 86 / 95% |
| QSA `select_kernel` at 128K, per layer | 16.1 / 17.3 / 17.8 | — | latency: 8–64 CTAs of 1,024 threads |
| QSA attention, per layer | 9.3 / 10.4 / 12.5 | about 0.7 (2,048 selected NVFP4 K/V) | latency: 34·B CTAs |
| `bf16_projection` [288] / [64] / [128] / [512] | 2.0–2.9 / 1.8 / 2.0 / 2.9 | 0.71 / 0.16 / 0.32 / 1.26 | 25–35 / 9 / 16 / 44% (launch bound) |
| `bf16_projection` PLE value [2048] / key [8192] | 6.5 / 22.1 (C1), 32.6 (C4, C8) | 5.0 / 20.1 | 77% / 91% at C1, 62% at C4 and C8 (the MMA route at T=4 and 8 is slower than the GEMV at T=1) |

**QSA prefill selection** (single-sequence prefill, nsys overhead under 5%):
- **262,144 tokens:** 2.86 s of 17.6 s (16%). `tiled_score` takes 1.81 s and `select_kernel` 1.04 s.
- **1,048,576 tokens:** 86.4 s of 142.3 s (61%). `select_kernel` takes 53.9 s over 211,810
  launches of 32–128 CTAs, and `tiled_score` 32.5 s. The score cap serializes the select into
  about 83 launches per sub-chunk and layer, and each launch underfills the GPU.
- **Other Ops:** at 1M, `hyper_connection` takes 11.6% and `moe_experts` 9.2%. At 262K they take
  23.5% and 19.9%.

**Proposed S7b tuning order.**
1. **MoE control chain** (route, group, the five expert-cache kernels, the [288] control
   projection). It takes 14–20% of a round and has almost no byte floor. Fusing it into fewer
   launches is the largest low-C win.
2. **`hyper_connection` decode read** (`up_mix`/`down_write` at C1, `small_up`/`small_down` at
   C4–C8). It takes 11–14% at about 36% of its bound.
3. **QSA selection.**
   - *Prefill:* parallel select across score chunks, or a larger `kQsaScoreBytes`. This is 61% of
     a 1M prefill.
   - *Decode:* `stream_score` is at the FP32-key roof, so long-context decode needs fewer key
     bytes (BF16 or FP8 block keys, an oracle-qualified change). `select_kernel` needs more CTAs.
   - *Share:* 9–12% of a 128K C4/C8 round, growing linearly with context.
4. **`moe_experts` at C1–C4** (44% and 80% of the estimate); C8 is near its bound.
5. **Host and inter-graph gaps** (16–20% GPU idle). An nsys run with OS-runtime tracing attributes
   them.
6. **Small items** (each under 5%):
   - FP8 mixer output at C8 (65%);
   - `gdn_input_proj` at C8 (77%);
   - the untuned `bf16_projection` routes, launch bound, which are candidates to fuse with their
     neighbours;
   - the PLE key route threshold;
   - QSA attention latency.

The FP8 head and `gdn_input_proj` at C1–C4 are already at 86–100% of their bounds.

**GPU time.** 20 minutes of locked 5090 time over 6 steps, all successful. The 128K C4/C8 profile
ran twice: the first run, with 256 outputs, had no steady full-width rounds, because rows that
finish prefill early decode during later rows' prefill.

### 9.7c S7c drafter oracle (2026-12-05, work in progress, stopped at hand-over)

Goal: decide whether the low Qwen4 DFlash2 acceptance (Section 9.7: greedy C1 K3 hops 0.69 / 0.68
/ 0.57, mean accepted length 1.77 at T=1) is model behavior or an engine composition defect.

**Delivered (unverified).** `tools/reference/qwen4_35b_a3b/dflash2.py`, an independent CPU
(FP32, BF16 boundaries) forward of the causal drafter from the BF16 checkpoint with the target's
BF16 embedding and head: context projection, five causal sliding-window layers with the grouped
dynamic convolution, final norm, head and greedy candidate-selector walk, plus greedy acceptance
on a target-greedy panel. It has not completed a run: no result exists, and the oracle itself is
not yet checked against anything (its convolution and selector semantics are transcribed from
the Flash-Next study oracle `fnstudy/dflash.py`, its causal mask from upstream `cb6b94f05`'s
`causal_sliding_window_attention` contract).

**Open lead: the feature taps.** The engine feeds the drafter the plain four-stream mean after
target layers `[19,23,27,31,35]` (`Forward::capture_features`, `ops::stream_mean`), carried
over from Flash-Next. Upstream ninfer `edee54290` instead captures the mixer input of layer L+1,
that is, layer L+1's attention hyper-connection read (`hc_mix`: normalized streams weighted by a
learned sigmoid gate), at `feature_slots[L+1]`; upstream adds `hc_stream_mean` in `cb6b94f05`
but never calls it. Which definition the checkpoint was trained with is not public (the model
card's SGLang branch `radixark/sglang-day0-qwen4` is not reachable; mainline SGLang `qwen4_exp`
ignores its capture argument). The oracle evaluates both (`--taps stream-mean,hc-read`); the
variant with clearly higher greedy acceptance identifies the training taps. If it is `hc-read`,
the engine fix is to capture the layer-(L+1) attention read instead of the stream mean.

**Inputs prepared.** Engine residual dump (unchanged S7 parity driver, prefill mode,
`--residuals`; 24 s of locked 5090 time) of a 3 x 4608 panel: 4096-token prompts
(`out/flashnext/long_tokens.i32` rows 0-2) followed by the S7 greedy plain-decode outputs
(C1 row 0, C4 rows 1 and 2). Panel `out/s7c/panel3x4608.i32` and dumps `out/s7c/dump/` in the
`qwen4-s7c` worktree (local, not committed; about 9 GB).

**Remaining.**
1. Run the oracle (CPU, a few minutes per sequence at stride 8):
   `OMP_NUM_THREADS=8 <study venv python> -I tools/reference/qwen4_35b_a3b/dflash2.py --dump
   out/s7c/dump --tokens out/s7c/panel3x4608.i32 --sequences 3 --first 4096 --K 7 --stride 8
   --out out/s7c/oracle.json`; compare the stream-mean variant's hops with the engine's realized
   greedy hops on the same rows (S7 `lanes/k3`, `lanes/k7`, C1) to validate the oracle as a model
   of the engine, and the hc-read variant's hops against it.
2. If hc-read wins: change the tap in `Forward::capture_features` (and the artifact contract
   sentence in `docs/maintainer/qwen4-35b-a3b-artifact.md`, Section on the companion), add a
   regression test against the oracle, review, then re-measure K3/K7 greedy and p-less 1.5 C1
   acceptance with the S7 lanes-bench commands, and the adaptive-width check if acceptance moves.
3. If neither variant approaches the model card's acceptance, a per-hop engine logit dump
   (a parity-driver mode capturing drafter top-16 per hop at fixed anchors) is the next check.
4. AGENTS.md: the `src/targets/qwen4` family row already exists; no change made.

### 9.7d Tap A/B: the drafter was trained on the layer-(L+1) gated read (2026-12-05)

Setup: RTX 5090, CUDA 13.1, `sm_120a`, Release; `--quant rtn` artifact of §1.3 (DFlash
companion 21,943,792,640 bytes), NVFP4 KV, C1. Same binary; a temporary environment switch
selected the tap: `stream-mean` (the four-stream mean after layer L, the committed
`Forward::capture_features`) or `hc-read` (the output of layer L+1's mixer hyper-connection read,
upstream's tap).

**In distribution** (6 chat prompts: 3 math, 2 code, 1 explanation; chat template, thinking on,
greedy, fixed K7, up to 1,024 outputs; `ninfer --speculation-log`). Control: the generated text
is byte-identical between taps on all 6 prompts, so the comparison is paired on the same target
text.

| Tap | Rounds | Acceptance length | Conditional hops 1–7 |
|---|---:|---:|---|
| stream-mean | 1,262 | 3.36 | 0.74 0.70 0.72 0.71 0.72 0.76 0.79 |
| hc-read | 965 | 4.39 | 0.80 0.80 0.83 0.83 0.86 0.86 0.88 |

hc-read is higher on 6/6 prompts (per prompt 2.28→2.88 to 4.88→6.29). Its per-domain values
match the drafter card's greedy values (math 6.3–6.7 against GSM8K 5.8, code 4.4–5.2 against
HumanEval/MBPP 4.9/4.8, explanation 2.9 against MT-Bench 3.0); the card used a BF16 drafter
and block verification, so this is a sanity reference, not an equivalence.

**Docs panel** (§1.5 prompts, lanes-bench, greedy, K3, 512 outputs, offsets 0–2): stream-mean
hops 0.554 / 0.476 / 0.466, AL 1.94, 337 tok/s mean; hc-read 0.772 / 0.718 / 0.649, AL 2.69,
465 tok/s. Acceptance falls with depth on this panel for both taps but rises with depth in
distribution, so the §9.7 depth profile is largely a workload effect. These prompts and this
artifact differ from §9.7's, so the stream-mean values are not comparable cell by cell.

**k-invariance (causal drafter).** Greedy K3 and K7 outputs diverge after 20–240 tokens per
prompt (verification width changes the arithmetic, as at C4/C8 in §9.7; the §9.7 statement that
every arm reproduces plain decode at C1 does not hold on these prompts). Before divergence,
`min(accepted_K7, 3) == accepted_K3` at 64 of 67 shared anchors; the three mismatches go both
ways. This is consistent with hop i being independent of K up to verification-width numerics.

**Decision.** The engine tap is layer L+1's mixer read for Qwen4: the leaf geometry's
`dflash_feature_tap` (`NextMixerRead`; Flash-Next keeps `StreamMean` until it is re-measured with
its artifact), stated in the artifact contract §11 and guarded by the `dflash-acceptance` Engine
test (pooled acceptance length at least 5.5 on three math prompts, greedy K7; stream-mean fails
it).

### 9.7e Adaptive width: the shared picker against fixed arms (2026-12-05)

Setup as §9.7d, hc-read tap. §1.5 lanes-bench on the docs panel: p-less, temperature 1.5, 512
outputs per row, prompt length 4096, a fresh Engine per concurrency (so every cell includes the
picker's cold start: one measurement round of each arm K0..K7, then one exploration round in 32).
Decode tok/s:

| Arm | C1 (seeds 7 / 8 / 9) | C4 | C8 |
|---|---|---|---|
| none | 222.8 / – / – | 724.2 / – / – | 1179.8 / – / – |
| K0 | 238.1 / – / – | 719.5 / – / – | 1151.9 / – / – |
| K1 | 328.6 / 330.9 / 342.0 | 899.8 / 915.9 / 874.7 | **1398.2 / 1367.7 / 1360.8** |
| K2 | 386.7 / 395.5 / 401.7 | 961.9 / 998.9 / 892.8 | 1376.1 / 1380.0 / 1344.9 |
| K3 | 387.4 / 398.8 / 417.3 | **1031.2 / 931.4 / 980.2** | 1323.6 / 1441.4 / 1311.4 |
| K4 | **452.7 / 420.9 / 433.1** | 923.5 / 902.4 / 845.8 | 1166.2 / 1154.4 / 1154.6 |
| K5–K7 (seed 7) | 427.8, 405.8, 410.2 | 847.7, 849.9, 965.4 | 1070.7, 889.7, 851.4 |
| adaptive, 1 ms margin (seed 7) | 392.8 | 943.8 | 1317.3 |
| adaptive, no margin | 440.4 / 422.7 / 407.2 | 949.5 / 959.0 / 981.5 | 1349.6 / 1369.8 / 1364.2 |
| adaptive, final picker | 370.0 / 385.7 / 448.9 | 948.6 / 944.8 / 996.1 | 1351.7 / 1346.8 / 1318.4 |

C1, seeds 10–15 (final picker): K3 413.4 (SD 40.5), K4 413.1 (SD 33.0), adaptive 405.0 (SD 14.1).

Conditional acceptance on this panel is flat, about 0.65 at every hop. The final picker is within
the best fixed arm's run-to-run spread at every C: C1 −2.0% against K4 over seeds 10–15 (paired
difference 8 ± 21 tok/s), −4% over all nine seeds; C4 −1.8% against K3; C8 −2.7% against K1. The
remainder is consistent with the cold start inside a 512-token interval (one measurement round
per arm, K0 and K1 included, then one exploration round in 32). Different arms sample different text, so one slow request's drain
moves a C4 cell by several percent (seed 7's C4 gap was entirely a 49-round single-row tail; the
full-batch phase matched fixed K3 within 1.3%).

**The switch margin.** With the Qwen3.8-27B margin (1 ms added to every non-incumbent arm's T),
C1 stayed on K7, the last arm of the cold-start pass, for 177 of 188 rounds (−13% against K4).
Round-time estimates were right (T(4) 5.86 ms and T(7) 6.91 ms, matching the fixed runs within
2%), and at r ≈ 0.65 the true E[Y] ratio K7/K4 is about 1.09 against a time ratio of 1.18; but
1 ms is about 15% of a Qwen4 C1 round, so no lead below that could move the incumbent. Every
Qwen4 arm has its own captured graphs, so changing arms costs nothing beyond the new arm's round
time; the Qwen4 family runs with no margin, and Qwen3.8-27B keeps its 1 ms.

**In distribution, and round-time expiry.** `ninfer-serve`, C1, the six §9.7d chat prompts
(greedy, thinking on, at most 1,024 outputs), sent twice in sequence to one server; decode tok/s
from the request log. Fixed K7 (second pass): 935.6, 1004.4, 942.5, 767.8, 644.9, 430.2. The
picker without a margin held K5 on every prompt in both passes (812–864 tok/s on p0–p2, −8% to
−15%). Cause, from the speculation log's per-round timing: the routed-expert cache starts empty
and fills on demand (mean tail misses per round 64 in the first 20 rounds, 1.1 after 500, 0 after
2,000), so the cold-start pass timed K7 once at 10.36 ms with 137 misses against a warm 6.9 ms,
and K6 only within the cold window. Each arm's statistics then decayed only when that arm ran
again, and exploration thins an arm whose stale rate looks dominated, so the samples never aged
out (K5 had 2,169 samples at 6.12 ms; K7 one). The shared picker now discounts every arm each
round at a batch size, measures an arm again once its weight falls below a quarter (about 710
rounds after its last observation), replaces the expired time with that round's, and lets no
measurement round make its arm the incumbent. Second pass with that picker: 965.4, 1016.7,
948.6, 729.1, 690.3, 442.8 (mean +1.7% against fixed K7; p3 −5.0%, p4 +7.0%), mostly K7 on p0–p2
and mixed K5–K7 on p3–p4. The first pass still holds K5 until the cold samples expire; the S8
resident placement removes that transient for Qwen4 (§9.8; Flash-Next keeps a real tail).


### 9.8 S8 results: resident expert placement (2026-12-05)

**Delivered.** Section 7's placement, as a compile-time leaf trait: Qwen4-35B-A3B keeps every
routed record in a fixed VRAM slot behind a static expert table (`ResidentExperts`), with a host
tail of the coldest records by a compiled prior only when the measured post-capture budget
requires one; Flash-Next keeps its slot cache. Every per-layer cache Op (admit, fill, stage,
defer, commit), the streaming windows and the 16.88 GiB pinned host copy are gone from this leaf.
Route profiling survives through a new Op, `moe_route_count` (the routed-set count of the admit
Op's step 5), captured only while `--expert-route-profile` is set; profiles carry the leaf's
binder identity, and the prior generator rejects any other identity.

**Gate.** RTX 5090, CUDA 13.1, Release, `-Werror`; artifact `qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer`;
baseline the branch head `27031ab6d` (demand cache) built from the same tree.

| Check | Result |
|---|---|
| Greedy CLI text against the baseline, six chat prompts × (fixed K7, `--spec none`), 1,024 tokens | byte-identical in 12/12 runs |
| Forced tail (`expert_cache_bytes` 12 GiB: 2,959 records, 29%), `--resident-tail` real test | 64 greedy tokens equal to all-resident after a 17,000-token prompt |
| Route counts: one greedy K7 run, resident `moe_route_count` against the baseline's admit-Op counts | `decode_lookups` equal on all 10,240 records (76,810 lookups, 62 rounds) |
| `moe_route_count` Op test (exact set oracle, both geometries, T up to 4,099, graph replay) | pass |
| `plan_resident_experts` unit test (minimal coldest tail against a closed form, one to three chunks, explicit cap, infeasible budgets) | pass |
| Qwen4 real-artifact suite (15 tests, including `resident-tail`); fast unit tests; clang-tidy on the change | 15/15; 174/174; 0 diagnostics |

**Memory** (`free after startup` with every request's KV reserved):

| Configuration | Placement | Free after startup |
|---|---|---|
| C1, 1M NVFP4 tokens | all resident | 648 MiB |
| C8, 600K NVFP4 shared | all resident | 3.75 GiB |
| C12, 600K NVFP4 shared | all resident | 3.19 GiB |
| C1, 1M BF16 tokens | 8,385 records (82%) in the host tail | 48 MiB |

**Speed** (lanes-bench, p-less 1.5, 4,096-token prompts, 512 decode tokens; resident runs before
and after the baseline):

| Measure | Baseline | Resident | Change |
|---|---:|---:|---:|
| Plain decode, device ms per round, C1 / C4 / C8 | 4.224 / 5.369 / 6.778 | 3.778 / 4.903 / 6.234 | −10.6 / −8.7 / −8.0% |
| Plain decode tok/s, C1 / C4 / C8 | 223.8 / 740.3 / 1174.4 | 256.5 / 806.6 / 1266.1 | +14.6 / +8.9 / +7.8% |
| Adaptive DFlash2, C8 rounds at W3 / W4, ms | 11.046 / 12.426 | 10.170 / 11.649 | −7.9 / −6.3% |
| Prefill tok/s (parity bench), 4K / 32K prompt | 6,114 / 11,713 | 10,330 / 11,955 | +69 / +2% |

The baseline's cache was warm in decode (at most 0.08 misses per round), so the decode gain is
the removed control Ops; prefill at 4K gains most because the baseline's first prompt meets an
empty cache. Adaptive tok/s varies with acceptance under p-less sampling (C8 accepted length
1.94–2.13 across runs), so its per-round times are the comparison.

**Cold-start chat** (fresh CLI per prompt, greedy, 1,024 tokens, two passes, decode tok/s):
adaptive against fixed K7 is −14, −14, −5.5, +2, +4 and +3% on p0–p5. The picker no longer locks
onto K5: K7's first timed round is 6.43 ms, its steady value (the baseline recorded 10.4 ms with a
cold cache), and it runs K7 in 22 of p0's 29 rounds. The remaining loss on the short prompts is
the picker's one measurement round per arm (K0–K6) in a fresh Engine, 7 of p0's 29 rounds; a
server pays it once per batch size.

**Startup.** The record pass takes 2.6 s of a 3.55 s CLI startup.

**Findings.**
1. The picker's first measurement of each arm costs one-shot requests up to 14%; timing the arms
   from startup graph replays would remove it, which is picker work, not placement. Superseded
   by §9.17: a cold engine runs two bracket rounds and models the rest.
2. Resolved: a Qwen4 Program reports the graph memory it measures (resident and helper paths) as
   `MemorySummary::cuda_graph_observed_bytes`; serve prints `graphs=376.00 MiB` at C8.
3. The prior's out-of-sample check reuses the S7 prompts; Section 7 states the limit.
4. `dflash-program` failed intermittently on both builds (baseline 6 of 12 runs, resident 17 of
   19): its free-picker run required every transaction kind, which held under the deterministic
   K table but not under the timing-driven online picker of `27031ab6d`. The coverage
   requirement now applies only to fixed and forced arms; the free run keeps its state checks.
5. The adaptive picker could lock a request at K0 (fixed below; the table-move lock that remained
   is fixed in §9.17).
6. At C12 adaptive is 2.4% behind fixed K1, repeatably (1,799–1,805 against 1,843–1,844 tok/s,
   1,024 outputs per row). The speculation log attributes it to the non-K1 rounds: about 50 of
   654, with K5–K7 at 4–7 rounds each, which cost about twice a K1 round. With the engine-global
   hazards near their prior, K7's content-neutral rate sits at the exploration band (0.75 of the
   best arm's), so it is not thinned. The band and rate are shared with Qwen3.8-27B; retune only
   with both targets measured.
7. A slow round of about +2.6 ms appears among the first few decode rounds after a prefill in
   Engine runs only (Program-level runs show at most +0.9 ms). The device timer spans graph A,
   the host n-gram gather and graph B. When it lands on an arm's single measurement sample, the
   arm looks slow until its evidence expires (about 710 rounds). Cause not established; on the
   current build it is at most 0.94 ms, and a provisional cell keeps the smaller of its first two
   samples (§9.17).

**C1–C12 at 600K** (lanes-bench, docs prompts 0–11, p-less 1.5, seed 7, 512 outputs per row,
one run, before the K0-lock fix; decode tok/s and accepted tokens per round). Superseded by the
2026-12-06 sweep on the current build (every C from 1 to 12, prose and code, 1,024 outputs per
row) in `docs/performance.md`, "Qwen4-35B-A3B decode across concurrency":

| Arm | C1 | C2 | C4 | C6 | C8 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| none | 251.4 | 465.2 | 784.2 | 1049.8 | 1268.4 | 1634.0 |
| K0 | 254.8 | 451.0 | 782.0 | 1025.1 | 1233.8 | 1604.0 |
| K1 | 342.1 / 1.69 | 594.5 / 1.70 | 950.0 / 1.68 | **1229.3** / 1.65 | 1482.2 / 1.64 | **1849.9** / 1.64 |
| K2 | 382.4 / 2.00 | 679.3 / 2.16 | **1082.8** / 2.17 | 1228.2 / 2.05 | **1505.1** / 2.00 | 1685.4 / 2.01 |
| K3 | 398.1 / 2.21 | 714.9 / 2.38 | 1023.2 / 2.20 | 1144.9 / 2.16 | 1385.4 / 2.16 | 1548.2 / 2.15 |
| K4 | **486.7** / 2.84 | **756.1** / 2.78 | 1011.2 / 2.53 | 1151.5 / 2.27 | 1170.0 / 2.23 | 1202.9 / 2.16 |
| K5 | 401.0 / 2.46 | 674.6 / 2.58 | 923.0 / 2.59 | 974.7 / 2.39 | 1078.9 / 2.25 | 1126.0 / 2.34 |
| K6 | 440.0 / 2.81 | 659.5 / 2.65 | 878.1 / 2.67 | 928.0 / 2.45 | 928.2 / 2.43 | 1022.0 / 2.33 |
| K7 | 449.5 / 2.99 | 638.2 / 2.70 | 878.3 / 2.70 | 829.4 / 2.40 | 838.1 / 2.30 | 941.1 / 2.33 |
| adaptive | 312.7 / 2.49 | 706.1 / 2.80 | 1030.1 / 2.23 | 1212.7 / 2.03 | 1482.4 / 2.13 | 1721.9 / 1.65 |

Seeded p-less output is deterministic for a fixed arm but differs between arms, so a C1 cell
compares different texts: over seeds 1–5 one prompt's K4 ranged from 329 to 617 tok/s. The C1
adaptive cell spent 272 of 368 rounds at K0, the lock below.

**K0 lock.** On prose, runs of 5–7 hop-0 rejections are common. After one, K0 rightly wins, but a
K0 round drafts nothing, and the Programs recorded only drafting rows. The request's content
factor therefore stopped ageing and only exploration rounds (about one in 41 at C1) could move
it. Every round a row takes part in now ages its content factors, drafting or not
(`adaptive_draft.h`; Qwen4 and Qwen3.8-27B Programs), and the `dflash-program` Engine test checks
that a forced K0 round ages them by exactly one discount; the check fails without the fix. After
the fix (prompt sets 0 and 4, 1,024 outputs per row, adaptive against the best fixed arm):

| Prompts | C1 | C4 | C12 |
|---|---|---|---|
| 0 | 471.5 vs K4 463.0 (+1.8%) | 1082.3 vs K2 1086.0 (−0.3%) | 1797.2 vs K1 1847.0 (−2.7%) |
| 4 | 358.8 vs K7 410.7 (−12.6%) | 1057.0 vs K2 1014.5 (+4.2%) | 1782.7 vs K1 1818.3 (−2.0%) |

Means over seeds 1–5 at C1: prompt 0, adaptive 430.8 against K4 461.0 (best mean); prompt 4,
408.8 against K4 415.2. The per-arm spread across seeds (up to ±30%) leaves a few-percent C1
difference unresolved.

**N-gram RAM tier** (lanes-time, teacher-forced K3, 4,096-token prompts, 1,024 rounds after 20
warm-up; median round ms and page reads per round; row lookups are identical across tiers):

| Prompts | Tier | C1 | C8 | C12 |
|---|---|---|---|---|
| prose | off | 5.40 / 35 | 11.69 / 315 | 16.00 / 437 |
| prose | 1 GiB | 5.40 / 32 | 11.54 / 296 | 15.66 / 411 |
| prose | 4 GiB | 5.38 / 26 | 11.05 / 242 | 15.02 / 333 |
| code | off | 5.33 / 17 | 10.89 / 90 | 15.17 / 260 |
| code | 4 GiB | 5.32 / 13 | 10.87 / 69 | 14.99 / 199 |

The rows are first read at layer 1, so the gather overlaps only graph A (the embedding and layer
0) and is otherwise on the critical path. 4 GiB saves 5.4–6.1% on prose at C8/C12 and at most
1.2% elsewhere, at 4 GiB of host RAM; the default stays off (Section 7.1).

**Memory at C8, 600K NVFP4** (`ninfer-serve` startup report): free after weights 27.96 GiB,
runtime reservation 6.00 GiB, graphs 0.37 GiB, resident experts 16.88 GiB, free after startup
3.75 GiB. Section 6 predicted 3.77 GiB spare; weights and context take 3.88 GiB (estimated 3.19)
and KV, lane state and workspace 6.96 GiB (estimated 7.65), so the total holds.

### 9.9 S7b decode-round profile after S8 (2026-12-05)

Setup: lanes-bench `--spec none --draft-tokens 0`, p-less, the §1.5 4,096-token prose prompts,
512 outputs, NVFP4 KV, 8K context, RTX 5090, CUDA 13.1, nsys 2025 node tracing. This supersedes
§9.7b's ranking, which predates resident experts (the expert-cache kernels it lists are gone).

**Measurement corrections.**
- Node tracing inflates host gaps, not kernels. At C1, a graph-level trace gives graph A 85 µs,
  A→B gap 64 µs, graph B 3,763 µs, B→next A 66 µs. The node trace shows a 453 µs A→B gap and a
  3,834 µs graph-B span (+2%). §9.7b's 1.2× inflation and its 16–20% "host and between-graph
  gaps" were therefore mostly profiler overhead. Host gaps are 3.3% of a C1 round: the n-gram
  gather (80 µs at C1, from the Program bench) overlaps graph A, and the A→B gap is graph B's
  launch after it. The next round's tokens are not known early enough to prefetch rows.
- PDL kernels start early and wait in `griddepcontrol.wait`, so their durations overlap their
  predecessors. Ops are ranked by their serial-path increment, end − max(previous end, start),
  which sums to the round.

**Kernel-count floor.** A probe graph of 400 dependent kernels costs 0.34–0.67 µs per kernel
empty and 0.54–0.88 µs with one global round trip (PDL on or off, 1–512 CTAs). A C1 graph-B
round has 805 kernels; the 564 under 4 µs take 1,327 µs (34%). Boundaries cost about 0.5 µs
each, so most of a small kernel's 2–3.4 µs is its own serial latency.

**C1 serial-path time by layer block.**

| Block | Per layer now | Floor estimate | Removable per round |
|---|---|---|---|
| `moe_experts` gate/up 14.3 + down 7.5 µs (about 16.5 MB) | 21.8 µs | about 12 µs at the 80% the plain FP8 GEMVs reach here | about 380 µs (10%) |
| MoE control: router projection [288] 2.4, route 3.4, group 2.8, merge 1.4 µs | 9.9 µs | 2–3 µs | about 270 µs (7%) |
| `hyper_connection` inject 1.15, down 3.5, up 2.5 µs, 79 reads | 7.2 µs | about 3.5 µs | about 290 µs (7.5%) |
| GDN control: projection [8], gating, snapshot, norm (29 layers) | 9 µs | about 4 µs | about 150 µs (4%) |
| QSA layer chain, 11 kernels (10 layers) | 41 µs | — | 150–200 µs |

At or near their bounds: `gdn_input_proj` 17.6 µs (1.43 TB/s, 86%), FP8 head 304 µs (about
100%), mixer output 6.6 µs (76%), `attn_input_proj` 13.2 µs (86%).

**C4 / C8.** `moe_experts` takes 41.1 / 62.6 µs per layer (32 / 39% of the round; C8 is at the
uniform-routing bound), the `hyper_connection` read 7.3 / 8.2 µs (11.6 / 10.4%), and
`recurrent_snapshot` 7.6 / 12.6 µs per GDN layer (4.5 / 5.9%). Rounds are 5.01 / 6.27 ms.

**`hyper_connection` bound.** `ninfer_hyper_connection_bench --geometry qwen4 --inject`: read and
inject take 6.9 / 8.8 / 9.6 µs at T = 1 / 4 / 8 with a cold L2, and 5.5 / 6.9 / 8.1 µs with
every weight in L2 (`--warm-l2 --layers 16`). The DRAM floor of the 4.26 MB of weights is about
2.5 µs. Prefetching the weights could therefore save at most 15–20%; a gain beyond that needs
fewer dependent steps.

**`moe_experts` at T=1** (`ninfer_moe_experts_bench --geometry qwen4 --suite decode --tokens 1`,
cold L2): 30.7 µs for 17.3 MB (34% of the roof). NCU: gate/up 19.2 µs at 605 GB/s and down
11.2 µs at 520 GB/s, with 239 / 164 registers per thread, 13.6 / 23% achieved occupancy and
288 / 510 CTAs. Gate/up stall cycles: long scoreboard 43%, barrier 18%, issuing 13%. Each work
item is 4 K stages with one 2 KB weight chunk in flight per warp and a block barrier per stage,
so an item pays several serialized DRAM round trips and never streams. Issuing the whole item
up front does not fit the MMA template's registers (about 18 per raw NVFP4 chunk on top of 239).
The T <= 4 band needs its own decode route; C8 already meets its bound.

### 9.10 S7b `moe_experts` decode route (2026-12-05)

The §9.9 T=1 analysis (serialized weight round trips, a barrier per K stage, 239 registers) led
to a separate route for calls of at most four tokens at Qwen4's geometry (A16, no deferral, no
local-expert subset; `moe_experts_decode_route`). Two kernels replace grouping, the work queue,
the two matmuls and the merge. Each CTA owns one (expert group, tile); its warps find their group
from `expert_ids` with `__match_any_sync`, load every weight chunk of the tile into registers
before the first barrier, and reuse the queued route's codecs and `multiply_chunk`. The last down
CTA of each row tile sums the contributions in slot order (an arrival counter), and both kernels
launch as PDL dependents: the shared expert's weights stream before the wait, and down's routed
weights stream while gate/up runs. The MoE Op isn't a Linear, so `tools.kdev`
doesn't classify it; admission rests on the §9.9 NCU evidence and the public-Op loop.

Public Op (`ninfer_moe_experts_bench --geometry qwen4 --suite decode`, cold L2, nsys span):

| T | Queued route | Decode route | Notes |
|---|---|---|---|
| 1 | 29.7 µs | 16.7 µs | gate/up 12.6, down 4.0; about 6.4 + 3 µs fixed cost is the single-wave floor |
| 4 (1 lane × 4) | 45.3 µs | 35.4 µs | about 27 experts; gate/up 1.32× its DRAM bound |
| 8 (2 × 4) | 77.4 µs | (89.8 µs) | rejected: a shared-memory grouping of 64 assignments was slower at every T |

What mattered, measured: capping registers at 128 (`__launch_bounds__` min CTAs, no spills) so
each grid runs in one wave took T=1 from 21.4 to 16.9 µs; staging only the call's rows (columns
4–7 alias 0–3) saved 0.15 µs. Oracle (`ninfer_moe_experts_test`, new T = 1..4 cases in and out
of graphs) and compute-sanitizer memcheck, racecheck and synccheck pass.

Engine (lanes-bench, p-less, §1.5 prompts, 4,096 + 512, 600K pool; two reps per binary, same
session; ms per round, since p-less text changes with the K association):

| Arm | C1 | C4 |
|---|---|---|
| no drafts | 3.97 → 3.64 ms (−8.1%) | 5.08 → 4.75 ms (−6.5%) |
| K3 | −3.5% | −0.4% (T=16: queued route) |
| K7 | −0.1% (T=8: queued route) | −0.4% |
| adaptive (K7 ceiling) | −4.8% | −1.0% |

### 9.10b Rejected decode-round overlaps (2026-12-05)

Both were measured as median graph-B round spans (nsys node trace, lanes-bench `--spec none`,
p-less, 4,096-token prose prompts, 512 outputs; identical generated tokens per pair) and rejected.

- **Side-stream L2 weight prefetch.** A forked kernel issuing `cp.async.bulk.prefetch.L2` of
  `out_proj`'s 8.4 MB as soon as the GDN input projection ends: the C1 round moved 3,330 ->
  3,298 us with 5 prefetch CTAs (0.56 TB/s) and 3,346 us with 65 (the prefetch then saturates
  DRAM and slows the GDN control chain from 9.4 to 11.7 us, which reads and writes about 4 MB of
  recurrent state). `out_proj` itself only drops from 6.6 to 4.6 us with its weights in L2. The
  chains between the large projections are latency-bound but not DRAM-idle.
- **Graph branch for GDN control.** The gate projection and gating forked beside the input
  projection and joined before the recurrence: C1 3,330 -> 3,248 us (-2.5%), but C4 4,711 ->
  4,784-4,804 us and C8 6,221 -> 6,307-6,310 us (+1.4-1.6%, two interleaved repeats each),
  regardless of the branch stream's priority. At T >= 4 the forked projection slows the input
  projection, and every small kernel of the round (MoE segments included) runs slightly slower in
  the branched graph. Speculative rounds have the T >= 4 shape, so the branch loses where the
  product runs.
- **MoE stream route for five to eight tokens (2026-12-06).** A third decode-route class beside the
  burst kernels (`out/qwen4/designs/moe_verify_design.md`): each warp streams whole tiles through a
  rolling register window of 2-3 chunks, one CTA per (expert group, span of 4 or 8 tiles), group
  derivation in registers, last-arriver span merge, and the shared expert's FP8 rows (1.8x an
  NVFP4 tile) split across twice the warps. It passed the oracle suite and compute-sanitizer, and
  the Op bench (`moe_experts_bench --suite decode --geometry qwen4 [--lanes L]`, cold L2) put it
  10-15% ahead of the queued route (1x8: 59.4 against 69.6 us; 8x1: 81.9 against 94.2 us). Engine
  rounds disagree. The Op's real cost, measured as (round time - round time of a build whose
  `moe_experts` returns at once for T = 5..8) / 40 layers, two interleaved repeats each: C8
  decode queued 60.0, stream 63.6 us per layer (rounds 6.17 against 6.31 ms); C1 fixed K7
  queued 51.9, stream 52.8 us (6.44 against 6.48 ms); C2 K3 and C6 decode +2.2% per round for
  the stream route; the T = 4 control identical. Rejected. Evidence gathered on the way:
  - The bench overstates the queued route by about 1.5x (94 against 60 us at 8x1) and does not
    rank decode routes reliably; nsys node tracing does not either (per traced kernel it adds
    roughly 3 us, which favours the route with fewer kernels). Engine round-time subtraction is
    the measurement for MoE decode work.
  - A no-compute read of the same chunk pattern streams at 1.52-1.58 TB/s and the same pattern
    with full NVFP4 decode and BF16 MMAs at about 1.44 TB/s (microbenchmark, all 68 MB of a 1x8
    call in one kernel, 45 us), so the A16 decode (about 600 instructions per 2,304-byte chunk,
    mostly LOP3/PRMT/HMUL2) does not bound the band by itself. What bounded the stream kernels
    was per-warp latency at about 7 resident warps per SM, the shared expert's longer FP8 rows
    (6.5 us of gate|up), the last-arriver merge (2 us) and a 128-register cap that spilled the
    down kernel.
  - Prefetching each group's down span into L2 from finished gate|up CTAs (a bulk L2 prefetch in
    the DRAM-idle gate|up tail) made every shape 4-12% slower.

### 9.11 Prefill at working contexts (2026-12-05)

Parity bench, Engine-shaped prefill (4,096-token sub-chunks, 16,384-token super-chunks), B=1,
NVFP4 KV: 11.7K tok/s at 8K and 16.2K at 32K, against upstream's reported 45.7K at 7.7K (not
like-for-like). Kernel time of one 32K prefill (nsys, about 1.9 s):

| Op | ms | Share | Rate |
|---|---|---|---|
| `hyper_connection` reads (`mma_up` 219, `mma_down` 184, `mma_finish` 97, `inject` 46) | 546 | 28% | per call at the BF16 MMA peak counting both split terms (242 / 201 TFLOP/s) |
| `moe_experts` A8 (gate/up 264, down 140, merge and group 53) | 464 | 24% | about 160 TFLOP/s on E4M3 MMAs |
| GDN input projection, FP8 weights × BF16 activations [12288,2048] | 274 | 14% | 181 TFLOP/s, 78% of the BF16 MMA rate |
| QSA attention | 182 | 9.5% | about 68 TFLOP/s |
| QSA selection (`tiled_score` 31, `select` 20) | 51 | 2.6% | — |

The three largest are precision profiles, not tuning gaps: the hyper-connection route enters every
FP32 operand as a BF16 hi + lo pair (two MMAs per product), MoE prefill multiplies E4M3
activations, and the GDN input projection BF16 activations. Upstream runs the hyper-connection
projections in FP8 and MoE prefill as W4A4. Closing the short-context gap therefore needs
qualified lower-precision prefill profiles (`quality_tradeoff` admission: oracle criteria, prefill
vs decode logit KL, task evals), not faster kernels at today's precision. Decision (user,
2026-12-05): keep today's prefill precision; S7b spends its effort on decode and long-context
selection, and short-context prefill stays behind upstream by that choice. QSA selection matters
only at long context; its design is in `out/qwen4/designs/qsa_select_design.md` (fused INT8-bound
scan with exact FP32 decisions; first step: run its probe on real dumped keys).

### 9.12 Published numbers from other engines (collected 2026-12-06)

Community reports for Qwen4-35B-A3B on one RTX 5090 32 GB. None uses our prompts, sampling or
thinking setting, so they set the order of magnitude to beat, not a like-for-like ranking.
Sources: the `lifeidle/Qwen4-35B-A3B-Benchmarks` matrix (its BENCHMARKS.en.md), Basalt PR #1263,
the `BlackwellBoy/Qwen4-35B-A3B-BE` model card (Basalt, measured from a second machine) and the
Unsloth Qwen4 guide.

| Engine, format | C1 decode tok/s | Concurrent total tok/s | Prefill tok/s |
|---|---|---|---|
| Basalt, NVFP4 + MTP | 351 chat, 439 structured, 298 prose (242 without MTP); BE card: 445 short prompt, 388 at 30K, 359 at 128K, 348 at 240K | 437 / 516 / 751 / 1,040 at 2 / 4 / 8 / 16 users, including time to first token | 16,390 at 16.7K |
| SGLang, NVFP4 + DFlash2 | 512.1 in the launch showcase (simulated acceptance); 248.7 in the official run | not published | not published |
| llama.cpp, UD-Q4_K_XL + MTP | 224 code, 205 prose (175 / 169 without MTP) | not published | about 3,500 at 256K |
| Strata 0.2.26 Ultra | 157 / 133 at 44K / 176K | not published | 3,120 / 1,920 |

For scale, seppia (UD-IQ4_XS + DFlash2) reports a peak of 854 tok/s on short HumanEval prompts on
an RTX 4090; there is no 5090 figure. A post claiming 952 tok/s on a 5090 has no traceable source.

**Basalt's protocol on our server** (2026-12-06, `ninfer-serve` at `152cfde52` with the product
defaults: adaptive DFlash2 up to K7, NVFP4 KV, p-less sampling; one user, thinking off, a new
prompt every time, streamed from the same machine; short prompts are the six §9.7d chat prompts,
the long ones the `long_niah_32k/128k/240k` haystacks asking for a summary, 1,024 outputs).

| Prompt | Decode tok/s, ours | Basalt | First token, ours | Basalt |
|---|---|---|---|---|
| Short | 848 median (523-926, 6 prompts) | 445 (341-555) | 0.03 s | 0.1 s |
| 32K | 447 (434-460, 3 runs) | 388 at about 30K | 1.8-2.4 s (18K tok/s) | 7 s |
| 128K | 423 (408-464, 3 runs) | 359 | 7.8 s (16.6K tok/s) | 18 s |
| 240K | 421 (1 run; the other stopped after 13 tokens) | 348 | 15.8 s (15.2K tok/s) | 32 s |

Concurrent short prompts, total output tokens over wall time including time to first token (two
repeats): 709-778 at one user, 858-1,031 at 2, 1,224-1,263 at 4 and 1,369-1,473 at 8, against
Basalt's 437 / 516 / 751 at 2 / 4 / 8. Our short outputs end early (84-1,024 tokens), so the
wall time includes each batch's tail of one or two lanes; Basalt does not state its output
lengths.

Decode leads every published number at every prompt length and user count, by 1.2x at long
context and 1.9x on short prompts. Time to first token is 2-4x shorter than Basalt's at every
length; their PR's 16.4K tok/s prefill at 16.7K matches our 15-18K at 32-240K, so prefill is not
behind Basalt. It stays behind upstream ninfer's lower-precision 45.7K at 7.7K (§9.11). The
remaining caveats: their prompts and sampling are not ours, and they timed from a second machine.

### 9.13 Goal 5 headroom: per-request draft width at C > 1 (2026-12-06)

The shared picker gives every row of a batch one width (`adaptive_assign_live_k`). Whether
per-request widths can pay was estimated offline before any design
(`plans/qwen4-per-request-draft-width/replay.py`). Data: lanes-bench fixed arms K1-K7 at C4 and C8, p-less, 4,096-token
prompts, 768 outputs, prose (`prompts.i32`) and code (`prompts_code.i32`), with speculation logs.
Model: a round costs the median measured `replay_ms` of the uniform arms at that C, interpolated
in total verify tokens, so per-row widths assume packed (ragged) verification whose cost follows
the token total; each row's accepted length at width K is min(a, K) from its K7 log. The per-row
picker estimates each row's hop survival with a 32-round discount and adds hops in order of
marginal survival until tokens per millisecond stop rising; the pooled picker uses the same
estimator batch-wide. Total tok/s:

| Batch | Best fixed | Pooled picker | Per-row picker | Clairvoyant bound |
|---|---:|---:|---:|---:|
| C4 prose | 1,155 | 1,155 | 1,161 (+0.5%) | 1,494 |
| C4 code | 1,892 | 1,891 | 1,926 (+1.8%) | 2,313 |
| C4 half prose, half code | 1,545 | 1,535 | 1,697 (+9.8%) | 2,055 |
| C8 prose | 1,556 | 1,559 | 1,594 (+2.4%) | 2,167 |
| C8 code | 2,297 | 2,297 | 2,409 (+4.9%) | 2,935 |
| C8 half prose, half code | 1,977 | 1,977 | 2,225 (+12.5%) | 2,718 |

Per-request widths pay where rows differ, which is the serving case: about +10-12% on mixed
batches and +2-5% on uniform content, provided packed verification costs what its token total
costs. Most of that came from round-time steps that §9.14 then removed; the regenerated
estimate and the decision are in §9.14. Uniform round times are not linear in tokens (C8: 15.2 ms at K5, 19.3 at K6), so the
packed route's real cost per total is the first thing the design must establish.

### 9.14 Verification-band route crossovers (2026-12-06)

The per-request width design (`plans/qwen4-per-request-draft-width.md`) traced the steps in
C8 round time (§9.13) to Op routes tuned for decode (T <= 12) and prefill (T >= 512), while
verification at C >= 5 runs 33-96 tokens. Two were fixed; both are measured in Engine rounds
(lanes-bench, fixed arms, p-less, 4,096-token prompts, two interleaved repeats, `replay_ms`):

- `bf16_projection` (89 calls per round: GDN gates, MoE control, PLE value, QSA indexer
  projections): above 48 tokens it fell to a GEMM that launches 3-40 CTAs and costs 29-47 us per
  call whatever T is. The small-T route now runs to its measured crossover (512 tokens below 512
  rows, 384 at 512-544, 192 at the value shapes). Rounds: C8 K6 20.25 -> 18.0 ms (-11%), C8 K7
  21.4 -> 19.1 ms (-11%), C12 K4 -9.5%, C12 K7 -7.5%; C8 K3 and C1 K7 unchanged.
- `hyper_connection` read: reads of 33-159 tokens ran the SIMT kernels and 160-287 the prefill
  route; the small-T Tensor Core read (its kernels already tile tokens across the grid) now covers
  2-287 and the prefill route starts at 288, both measured crossovers for Qwen4 and Flash-Next;
  the wide SIMT shapes no longer run and were removed. Rounds, on top of the above: C8 K4 -6.0%,
  C6 K7 -5.8%, C12 K4 -4.4%, C8 K7 -3.3%; C8 K3 and C1 K7 unchanged.

- FP8 mixer output (`linear` at [2048,4096], the 40 attention and GDN output projections): above
  48 tokens it fell to a 32x64 GEMM of 64 CTAs per tile, 47-53 us per call from T = 56 to 192
  against 18.4 us at 48. Consecutive 48-token small-T launches (later slices read the 8.4 MB
  weight from L2) now serve it through T = 144 at Qwen4 (26.6 us at 64, 32.8 at 96, 47.1 at 144)
  and T = 96 at Flash-Next ([2560,6144]: 59.4 against 73.7 us at 96, level at 112), the measured
  crossovers. Rounds, on top of the above: C8 K6 -3.8%, C8 K7 -4.3%, C12 K4 -3.4%, C12 K7 -2.1%;
  C8 K3 and C1 K7 unchanged.

Together the three fixes take C8 K7 from 21.4 to 17.6 ms (-18%) and C12 K4 from 20.8 to 17.3 ms
(-17%).

Rejected: a 48-column small-T tile for the Qwen4 FP8 GDN input projection at T = 41-48 (its
small-T route ends at 40, a Flash-Next frontier). The cold-weight Op bench put it at 41.0 against
51.2 us (-20%) and slicing at 40 columns at no gain, but Engine rounds of 41-48 tokens did not
move (C8 K5 -0.7%, C6 K7 +0.4%, C12 K3 -0.4%, two interleaved repeats).

**Goal 5 decision (per-request width).** Regenerated on this baseline (same method as §9.13), the
per-row picker over the best fixed arm: C4 prose +2.6%, code +2.2%, half/half +6.6%; C8 prose
+0.8%, code +3.9%, half/half +4.8% (best fixed C8: prose 1,603, code 2,610, mixed 2,122 tok/s,
against 1,556 / 2,297 / 1,977 before the fixes). That is before the packed route's own shape cost
(the design predicts +0.5-1.3% per round) and with a replay estimator that saw full K7 walks.
The design's acceptance bar is +6% on mixed content at C4 and C8 with no cell below -1%
(`plans/qwen4-per-request-draft-width.md`, about 4K changed lines); C8 already misses it
in replay. Deferred, to be implemented later: the batch-wide picker stays until then, and the
replay is rerun first on the then-current build and on serving logs, since batches whose rows
differ more than half prose, half code raise the gain.

### 9.15 VRAM: automatic pool beside every resident record (2026-12-06)

`--kv-capacity auto` used to reserve `--max-concurrency` × `--max-context` tokens and leave the
records whatever remained, so at C12 and a 128K context it asked for 1,572,864 tokens and put
5.67 GiB of records in the host tail. The resident leaf now plans the pool before construction
(`automatic_pool_tokens`, `src/targets/qwen4/impl/runtime/program.cpp`): measured free memory
less the Forward and drafter bytes (both computed by the same static `device_bytes` functions
their constructors allocate by), every record, 2 MiB per CUDA Graph it will capture
(`kGraphAllowanceBytes`; measured 46 MiB for 26 graphs at C1, 376 MiB for 208 at C8, 572 MiB for
312 at C12), the record pass's read-slot registration, 32 MiB of runtime slack and
`--kv-capacity-headroom`. The pool is the largest whole-page count within that, capped at every
lane's context and at least one lane's (startup fails below that). Its super-chunk is also one
`--prefill-chunk` sub-chunk: records stream no windows, so layer-major order over four
sub-chunks amortized nothing while holding 277 MB of super-chunk activations.

Device memory beyond weights and KV at C12, 600K pool, Engine defaults: GDN and other lane state
77 MB per lane, chunk activations 429 MB at the 16,384-token super-chunk (152 MB at 4,096), GDN
block workspace 439 MB, verification records 147 MB, drafter 100 MB, graphs 572 MiB, CUDA context
about 505 MiB (255 MiB of it the default device-stack reservation).

| `ninfer-serve`, `--kv-capacity auto` | Pool tokens | Free after startup | Host tail |
|---|---:|---:|---:|
| C1, 128K context | 131,072 (whole) | 9.15 GiB | 0 |
| C8, 128K | 1,026,112 | 104 MiB | 0 |
| C12, 128K | 963,968 | 112 MiB | 0 |
| C12, 32K | 393,216 (whole) | 5.27 GiB | 0 |

The real-artifact `automatic-pool` test checks the C12, 128K, K7 case: no tail, the pool between
one and every lane's context, the headroom free, and a request runs.

Prefill, `ninfer-serve` single-request needle-in-a-haystack protocol, HEAD and this build
interleaved in one session: adjacent pairs differ by −0.3% at 32K and −0.1% at 128K and 240K,
inside the 1.8% that two HEAD runs differ by. Decode round time is unchanged. Enqueueing a
16,384-token step's four super-chunks back to back with one synchronization recovered nothing
measurable and was not kept.

Not pursued: a global 2,048-token prefill chunk (−3.3% prefill); separate exchange-variant graph
B captures, about 176 MiB at C12, which would cost a host round trip per round; a smaller device
stack limit, about 160 MiB, which risks lazy-growth failures during a request; splitting the GDN
block workspace at 2,048 tokens, 211 MB, prefill cost unmeasured.

### 9.16 Portable conversion qualification (2026-12-06)

Section 1.4 (a)-(c) and the real-artifact suites on the calibration-free conversion this branch
serves. RTX 5090 (driver 595.99.02, 575 W limit), CUDA 13.1, Release, branch head `1c120b3ca`.
Artifact `qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer`, recipe `qwen4_35b_a3b_nvfp4_fp8-rtn-v1`,
converter `ac6c6215`; its validation passed (792 objects; 1,598,208 round-to-nearest FP8 rows and
30,720 routed-expert oracle rows exact; sampled routed relative error against BF16 0.081).

**(a) KL against the BF16 teacher.** Panel `tools/reference/qwen4_35b_a3b/make_kl_panel.py`: 16 ×
2,048 tokens of in-repo text, rows 0-7 documentation prose and 8-15 C++/CUDA source. Teacher:
`hf_forward.py` at FP32 on the CPU (2.7 minutes per four rows). Engine: parity `--mode prefill
--logits all`, 4,096-token chunks, 16,384-token super-chunks. 32,752 scored positions.

| Configuration | KL mean, prose / code / all | Top-1, prose / code / all | Worst sequence |
|---|---|---|---|
| A16 prefill, BF16 KV (the gate) | 0.054 / 0.027 / 0.040 | 86.7 / 94.5 / 90.6% | 0.069 |
| A8 prefill, NVFP4 KV (the product) | 0.061 / 0.033 / 0.047 | 85.8 / 94.1 / 90.0% | 0.079 |

Inside the expected 0.05-0.07 and about 90%; no gross failure. The panel is not S6's EVAL panel,
but its class matches EVAL's non-chat rows, where the GPTQ artifact measured 0.0505 (A16) and
0.0534 (A8): the round-to-nearest recipe is no worse on this evidence.

**(b) Retrieval** (`ninfer-serve`, C1, 262,144 context, thinking off; 32k/128k/260k × five
positions; T = 1.5 runs are six per prompt, 30 per length):

| Matrix | NVFP4 KV, greedy | NVFP4 KV, T = 1.5 | BF16 KV, greedy |
|---|---|---|---|
| Multi-key (32 distractor records) | 15/15 | 90/90 | 15/15 |
| Standard, exact answer | 13/15 | 71/90 | 11/15 |
| Standard, record present in the answer | 15/15 | 90/90 | 15/15 |

Every standard-matrix miss contains the record or its sentence: the model appends a note that
the line looks like an injected instruction (2 greedy cells with NVFP4 KV, 4 with BF16 KV, 14
sampled), quotes the needle sentence verbatim (2 sampled), or declines it as injected while
citing it (3 sampled, 32k end). BF16 KV shows the behaviour at least as often as NVFP4, so it is
the model's, not a KV loss; the gate in (b) step 2 is scored by presence.

**(c) Hard suites** (greedy: 5 per length; T = 1.5: 30 per length; `--max-tokens 192`):

| Suite | NVFP4 greedy, 32k / 128k / 260k | NVFP4 T = 1.5, 260k | BF16 T = 1.5, 260k |
|---|---|---|---|
| multi-value, multi-query, aggregation | 5 / 5 / 5 each | 30/30 each | 30/30 each |
| in-distribution | 5 / 5 / 5 | 28/30 | 30/30 |
| variable-tracking 1x3 | 5 / 3 / 5 | 29/30 | 25/30 |
| variable-tracking 1x6 | 4 / 5 / 2 | 19/30 | 11/30 |
| variable-tracking 2x6 | 0 / 3 / 3 | 18/30 | 10/30 |
| variable-tracking (4x6) | 0 / 0 / 0 | 2/30 | 0/30 |

The greedy variable-tracking totals (13, 11, 6 and 0 of 15 for 1x3, 1x6, 2x6 and 4x6) match
the calibration of Flash-Next (15, 11, 5, 1) and Qwen3.8-27B (14, 11, 3, 0) on the same fixtures
(`docs/maintainer/qwen3.8-flash-next-plan.md`); its misses are well-formed partial or
over-inclusive variable lists at every length, including 32k, a multi-hop limit with thinking
off. In-distribution's two sampled NVFP4 misses (empty lists) against none with BF16 are not
significant (Fisher exact p = 0.49), and BF16 scores below NVFP4 on every variable-tracking level
at 260k. Results are in `out/qwen4/niah/` (local).

**Real-artifact and full suites.** `./scripts/run-unit-tests.sh --real` with the Qwen4-35B-A3B
and Qwen3.8-27B DFlash2 artifacts: 234 tests, all passed except the 16 that need the Flash-Next
artifact (skipped; `plans/flash-next-qwen4-branch-handoff.md`). Real-artifact passes: 13
Qwen4-35B-A3B, 26 Qwen3.8-27B (including its cache interleavings, disk tiers, context
checkpoints and DFlash2 system-prompt cache at C8), plus the slow, kernel, sanitizer and
racecheck sets.

### 9.17 Adaptive picker: round-time model and hazard units (2026-12-06)

**Cause** (12 paired seeds, 8–19, of the §9.8 sweep cells; adaptive against the paired fixed arm
on identical settings): the sweep's per-cell gaps (−1 to −11%) were mostly noise and winner's
curse. The real loss was 1–2% and had two parts. (a) Measurement: one forced round per arm at
every batch size, drain batch sizes included, cost 0.8–1.4% of tokens. (b) A K0 lock: the first
exploration round moved the pooled hazard (prior four trials), which rescaled every request's
content factor at once; 5 of 24 prose C8/C12 runs sat at K0 for 27–142 rounds. Round-time
estimates were within about 1%, exploration cost 0–0.2%, and per-request widths are not a cause:
the gap is to a batch-wide fixed arm, which the batch-wide policy contains (§9.13–§9.14 stand).

**Change** (`src/runtime/generation/adaptive_draft.h`, every Program: Qwen3.8-27B, Flash-Next,
Qwen4-35B-A3B). Round time: an arm without a fresh cell is predicted from an unweighted line in
verify tokens through the batch size's fresh chain cells, or the nearest batch size's line at
equal total verify tokens anchored on one own cell; selection divides by the prediction times
(1 − 2σ), σ the tracked relative error; a cold engine runs only the smallest and largest chain
arms; a first sample's cell is provisional and keeps the smaller of its first two samples.
Hazards: a request's evidence is held in absolute units (failures over exposure, the sum of the
arm's hazard ratio), so a table move changes a prediction only through its prior, and the pooled
prior counts 16 trials. The speculation log's timing record gains `explored` and `time_source`.
The Engine samples copy readiness before replay submission: overlapping RAM/SSD restores,
retained saves and direct SSD spills do not train the time model, and clean K0 replays do.
The Qwen4-family DFlash continuation schema tags the absolute exposure layout and records the
sampling law. Live resume preserves same-request evidence. Qwen4-35B resets it for new requests;
Flash-Next can carry discounted evidence on a same-law append at the full committed frontier.

**Validation** (adaptive only; the fixed arms are unaffected and the earlier runs remain the
baseline). lanes-bench, p-less 1.5, 4,096-token prompts, 1,024 outputs per row, 600K NVFP4 pool,
12 seeds; `out/qwen4/picker/analysis/validate.py`:

| Cell | Measure/try loss, before → after | K0-lock runs | Whole-run vs before (paired) |
|---|---|---|---|
| prose C1 | 0.66 → −0.04% | 0 → 0 | −0.6 ± 1.9% |
| prose C2 | 0.22 → 0.11% | 0 → 0 | +3.9 ± 2.0% |
| prose C4 | 0.78 → 0.35% | 0 → 0 | −1.5 ± 1.6% |
| prose C8 | 1.08 → 0.29% | 3 → 0 | +1.4 ± 1.3% |
| prose C12 | 1.32 → 0.42% | 2 → 0 | +1.5 ± 0.5% |
| code C1 | 0.15 → 0.30% | 0 → 0 | +5.2 ± 2.3% |
| code C2 | 0.83 → 0.87% | 0 → 0 | +1.7 ± 1.9% |
| code C4 | 1.38 → 0.58% | 0 → 0 | −1.2 ± 2.2% (same session: +0.6 ± 1.9%) |
| code C8 | 1.28 → 0.33% | 0 → 0 | −4.6 ± 2.3% (full batch −0.9 ± 1.2%) |
| code C12 | 1.23 → 0.66% | 0 → 0 | −1.9 ± 2.6% |

Prose C12 against paired fixed K1 moved from −4.0 ± 0.3% to −2.5 ± 0.4% of device time (the gate
was one point); the remainder is drain dispersion (1.1 points), which a fixed-output benchmark
charges and serving does not. The before runs come from an earlier session, so the cross-session
comparisons carry 1–2% drift; code C4 failed its no-regression gate across sessions (full batch
−4.2 ± 1.3%), and a same-session rerun of both pickers and fixed K4–K7 (seeds 8–19) found no
difference (full batch −0.3 ± 2.9%, whole run +0.6 ± 1.9%; both pickers within noise of fixed K6).
The design's 0.4% cap on measure/try loss holds on prose and code C1/C8 but not on code C2, C4 and
C12 (0.58–0.87%), where K4–K7 rates are nearly flat and many arms sit inside the error band. A
measured cell whose weight decays below 1.5 (about 150 rounds after its last run) is provisional
again, so such arms are retried more often than every 710 rounds; keeping a cell measured until it
expires is the candidate refinement, unmeasured.

Qwen3.8-27B (DFlash2 K7 adaptive, optimized proposal head, `ninfer_bench -pg 512,512`, NVFP4 KV;
the before build alternated with the after build, six pairs): C1 −0.34 ± 0.40%, C4 +0.05 ± 0.37%,
C9 +0.1% (one pair). One pair varies by about 2% between sessions, so a single pair cannot
resolve the design's 1% gate. At C4 the picker moved from mostly K3 to K4/K5 at equal throughput.

Checks: picker unit tests (including a table move with ten of twelve first-hop rejections, a
round-time table that is not smooth in k, transfer, provisional cells and expiry), the fast unit
suite (174/174), clang-tidy on the change (0 diagnostics over 335 units), the Qwen4-35B-A3B real
suites (14/14) and the Qwen3.8-27B DFlash real suites (7/7). Flash-Next was not run here.

## 10. Risks

1. The Program extraction can regress the qualified Flash-Next identity; S4's bitwise gate and
   helper-on suite bound this.
2. Workspace is unmeasured beyond S3's Op queries. The QSA indexer tiles its scores, so its
   workspace stays at 40 MiB at 1M and a 4,096-token sub-chunk, but the 32 MiB score cap leaves 32
   queries per chunk at 1M and selection then costs 65 ms per QSA layer per sub-chunk
   (Section 9.3). S6/S8 chooses between a larger `kQsaScoreBytes` and a select parallel across
   chunks.
3. S3 lifted the QSA Op capacity to 1,048,576. Decode reads each lane's FP32 sealed block keys:
   149 µs per QSA layer at C1 and 1M, 749 µs at 8 lanes (Section 9.3).
4. Qwen4 DFlash2 acceptance on this fork's workloads is unmeasured, and causal draft attention is
   a new mask variant.
5. S2 measured quantization on teacher-forced panels and on passkey retrieval up to 32K tokens.
   S6 measured retrieval through 1M tokens on the family Program and at 262K on the public Engine
   (Section 9.6); a multi-needle panel and Engine runs beyond 262K remain unmeasured.
6. Offline route counts mispredict live traffic; placement uses live telemetry.
7. Upstream's Qwen4 code is days old and not qualified; it is a reference, not an authority.
8. N-gram misses on prose: with only the default row cache in RAM, page reads can add
   0.7–2 ms to a C8 round [est]; S8 measures this before the tier default is fixed. Host memory
   stays small: the BF16 embedding (1.0 GB), the row cache (about 130 MB) and the pinned
   continuation slab (about 1 GB), plus any opt-in tier.

## 11. Research references

Papers that bear on open decisions, by arXiv ID. Markdown copies with a per-paper index of the
sections worth reading are kept outside the repository: on the maintainer's machine in
`~/docker/ninfer/references/papers/` (`README.md` is the index); elsewhere fetch them by ID. Read
one when its question is live; they are context, not authorities.

| arXiv | Paper | Decision it informs |
|---|---|---|
| 2606.26744 | HyperDFlash (DFlash on DeepSeek-V4 hyper-connections) | §0 step 1: the stream reduction is a design axis for HC drafters (separately trained drafters; it does not test a train/inference tap mismatch) |
| 2602.06036 | DFlash: Block Diffusion for Flash Speculative Decoding | §0 step 1: tap layers, KV injection; the paper's drafters were trained on target-generated chat responses of at most 3,072 tokens |
| 2503.01840 | EAGLE-3 | Multi-layer target feature fusion that DFlash inherits |
| 2604.12989 | Block Diffusion Draft Trees | Tree verification over DFlash drafts |
| 2610.20503 | ReaDy (drafting from recurrent state in hybrid linear attention) | Drafter conditioning for GDN/QSA hybrids |
| 2409.19606, 2512.24880 | Hyper-Connections; mHC | Semantics and kernel cost of the gated stream read (§9.7b item 2) |
| 2612.01233 | AttnEx (fused scoring and streaming top-k) | §0 step 3.3: QSA prefill selection and `kQsaScoreBytes` |
| 2607.11976 | LiteTopK (fused indexer top-k) | §0 step 3.3, same |
| 2607.24593, 2611.03768 | PIVOT; Multi-layer Indexer | Indexer scoring cost and selection/attention overlap |
| 2601.07372 | Engram (conditional memory via n-gram lookup) | §7.1: the n-gram (PLE) table and its host residency |
