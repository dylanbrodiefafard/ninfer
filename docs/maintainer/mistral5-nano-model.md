# Mistral 5 Nano text forward pass: reference specification

Oracle definition for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Hugging Face revision
`8b1fcd46`), extracted on 2026-12-18 by reading Mistral's vLLM fork
`mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8`. Nano shares that fork's "Mistral Large
5" (ML5) model code. Citations are `file:line` at that commit:

- `nvidia/...` and `mistral_large5/...` are under `vllm/models/mistral/mistral_large5/`;
- `common/...` is under `vllm/models/mistral/common/`;
- `fetched/<name>.py` is the fork's file whose path is `<name>` with `_` read as `/` (for example
  `fetched/vllm_model_executor_layers_layernorm.py` is
  `vllm/model_executor/layers/layernorm.py`); an elided `fetched/..._x.py` is the one fetched
  file whose name ends in `_x.py` (`..._configs_mistral.py` is
  `vllm/transformers_utils/configs/mistral.py`). Where a directory name itself contains `_`, the
  first citation of the file spells out its fork path;
- `mistral_common/...` is `src/mistral_common/...` of `mistralai/mistral-common` at tag
  `v2.0.0rc1` (commit `c248fdd7`), the only release satisfying the fork's pin (Section 9.1);
- `tekken.json` and `README.md` are the checkpoint's own files at the Hugging Face revision.

Config is the checkpoint's `params.json`; tensor names, dtypes and shapes come from the four
`consolidated-*.safetensors` headers. None of the reference code was executed. The facts in
Section 5.4 come from the bytes of `layers.5.attention.wq`, `layers.5.shared_experts.w1` and
`layers.7.experts.7`, fetched by HTTP range requests.

Notation: D = 3072 (`dim`), T = tokens, σ = logistic sigmoid, `bf16(·)` = round to BF16 (RNE),
`RMSNorm_w(x) = x · rsqrt(mean(x²) + ε) · w`, computed in FP32 with BF16 output. ε = 1e-5
(`norm_eps` → `rms_norm_eps`, `fetched/..._configs_mistral.py:228`) unless stated otherwise.
Linear `y = W x` uses W of shape [out, in].

---------------------------------------------------------------------------------------------

## 0. Layer structure and checkpoint indexing

* `hybrid_layer_pattern` has 72 sublayers. It is parsed into **40 blocks**. Each block is one
  mixer (`M` = GDP, `*` = sparse MQA) plus **at most one** FFN that immediately follows it
  (`-` = dense, `E` = MoE). A mixer followed directly by another mixer has no FFN
  (`common/layer_pattern.py:19-41`). `num_hidden_layers` becomes 40
  (`fetched/..._configs_mistral.py:536-550`).
* Block inventory (block: mixer sublayer / FFN sublayer):
  - 4 × GDP + dense FFN: blocks 0, 1, 38, 39 (sublayers 0/1, 2/3, 68/69, 70/71).
  - 8 × GDP without FFN: blocks 2, 6, 11, 16, 21, 26, 31, 35 (sublayers 4, 11, 20, 29, 38, 47,
    56, 63). Each one directly precedes an attention block.
  - 8 × sparse MQA + MoE: blocks 3, 7, 12, 17, 22, 27, 32, 36 (sublayers 5, 12, 21, 30, 39,
    48, 57, 64).
  - 20 × GDP + MoE: all other blocks.
  - Total: 32 GDP, 8 attention, 28 MoE, 4 dense FFN.
* **Checkpoint `layers.N` uses the sublayer index**, mapped to a block by
  `blocks_of_sublayers` (`common/layer_pattern.py:44-52`, `nvidia/model.py:291-301`). In
  practice:
  - A dense FFN's tensors (`ffn.ffn.w1/w2`, `ffn_norm`, `ffn_connection.*`) are stored under
    the FFN's own sublayer index (for example `layers.1`, `layers.69`).
  - Everything belonging to a **MoE FFN is stored under its mixer's sublayer index**. This
    includes `ffn_norm`, `ffn_connection.*`, `gate`, `router_biases`, `experts.*`,
    `shared_experts.*`, `routed_expert_*`, `shortcut_moe_pre_norm` and
    `shortcut_moe_reader`. For example, block 3 is entirely under `layers.5`; `layers.6` does
    not exist. The checkpoint contains 44 distinct `layers.N` indices.
  - Both conventions map to the same block, so a converter must map by block and not assume
    one tensor group per sublayer.
* Name mapping to vLLM modules: `nvidia/model.py:234-273`. `attention_norm` →
  `input_layernorm`, `ffn_norm` → `post_attention_layernorm`, `shortcut_moe_pre_norm` →
  `mlp.shortcut_norm`, `attention.wo` → `self_attn.o_proj`.

## 1. Top-level dataflow

### 1.1 Embedding and stream initialisation
* `e = tok_embeddings[id]` (BF16 [262144, 3072]). There is no scaling.
* The three residual streams are initialised to copies of it:
  `S = [e, e, e]` ([T, 3·D]) (`nvidia/model.py:795-798`). `wide_embedding: false`.
* Stream dtype is the model dtype, BF16, because `residual_in_fp32` is absent from the config
  and defaults to False (`nvidia/model.py:700, 796-797`).

### 1.2 Wide-residual reader (`*_connection.reader.read_logit`, `shortcut_moe_reader.read_logit`, `wide_residual_readout.read_logit`; each BF16 [3], loaded as FP32)
```
read(S; a) = Σ_{i=0..2} σ(a_i) · S_i          then x = RMSNorm_w(read)
```
* Native path (`wide_residual.py:441-447`): `factors = σ(a.float())`, cast to the stream dtype
  (BF16), then a BF16 matmul over the 3 streams.
* Fused path (`wide_residual.py:192-196, 77-81`): `σ(a_i)` is rounded to BF16, the
  accumulation is FP32, and **the mix is rounded to BF16 before the RMSNorm**
  (`x = mix.to(w.dtype).to(fp32)`, line 77). The variance is computed in FP32 and the output
  `bf16(x · rsqrt(var + ε) · w)` (line 81).
* There is **no softmax**: each stream gets an independent sigmoid gate, and the gates need not
  sum to 1.
* All three streams are read by every reader.

### 1.3 Wide-residual writer (`*_connection.writer.write_logit`, `*_connection.writer.discount.retention_logit`, BF16 [3])
```
ω_i = 2·σ(write_logit_i)                       (range 0..2)
ρ_i = 1 − max_forget · σ(−retention_logit_i)   max_forget = 0.1  (range 0.9..1)
S_i ← bf16( ρ_i · S_i + ω_i · u )              for all i = 0,1,2
```
* Sources: `wide_residual.py:473-484` (native) and `:176-191` (fused; FP32 FMA, then one
  rounding to the stream dtype).
* All three streams are written by every writer, with per-stream gates.
* `write_init_scale = 0.01` and `retention.init = 0.999` only describe training
  initialisation; they are not used at inference (`params.json residual`).
* With an MoE, the update is `u = routed + shared`. The fused kernel adds the two in FP32
  without an intermediate rounding (`wide_residual.py:165-173`); the native path adds them in
  BF16 (`:524-526`).

### 1.4 Block b (`nvidia/model.py:447-685`)
Let `S` be the streams at block start, after block b−1's last write.

1. **Block-start reads** (`input_reads`, `model.py:415-445`), both from the same `S`:
   * `x_mix = RMSNorm_{attention_norm}( read(S; attention_connection.reader.read_logit) )`
   * MoE blocks only:
     `x_sc = RMSNorm_{shortcut_moe_pre_norm}( read(S; shortcut_moe_reader.read_logit) )`.
     `shortcut_moe_reader` has only a `read_logit`; there is no writer.
2. `u_mix = Mixer(x_mix)` (GDP, Section 2, or sparse MQA, Section 3).
3. `S ← write(S, u_mix; attention_connection.writer)` (`model.py:569-575` or `:673-678`).
4. If the block has an FFN:
   * `x_ffn = RMSNorm_{ffn_norm}( read(S; ffn_connection.reader) )`. This reads the streams
     **after** the mixer write (`model.py:553-575`).
   * Dense: `u_ffn = FFN(x_ffn)` (Section 4.5).
   * MoE: `u_ffn = Routed(x_sc) + Shared(x_ffn)` (`model.py:640-667`, `moe.py:431-453`). The
     **routed path consumes `x_sc`, read before the mixer**; the shared expert consumes
     `x_ffn`, read after the mixer.
   * `S ← write(S, u_ffn; ffn_connection.writer)`.
5. In code, the last write is fused with block b+1's reads, or with the final readout
   (`model.py:757-768, 679-685`). This is not semantic.

**`shortcut_moe_pos1` (required True, `fetched/..._configs_mistral.py:518-529`)** means the
MoE router and the routed experts read the block-input residual, at the same point as the
mixer, rather than the post-mixer residual.

Consequences for prefetching host-resident experts:
* The routing of block b (`gate`, top-10) is exactly computable as soon as block b−1's final
  write finishes, **before mixer b starts**. The same holds for `routed_expert_down_proj(x_sc)`
  and the whole routed-expert computation.
* The routed result is needed only at block b's FFN write. The exact prefetch/overlap window
  is therefore: mixer b + its write + the `ffn_connection` read + the shared expert.
* The reference exploits this directly. It forks the routed experts to a side CUDA stream at
  block start, and they "depend only on the block input (the normed shortcut), so they can
  start before the mixer" (`nvidia/routed_moe_overlap.py:1-10`, `model.py:493-522`).
* Routing for block b+1 is **not** exactly computable earlier than the end of block b,
  because block b's FFN write changes `S`. Any earlier prefetch is speculative.

### 1.5 Final readout and logits
* `h = RMSNorm_{norm}( read(S; wide_residual_readout.read_logit) )` (`model.py:750-768, 827-831`).
* `logits = output.weight · h` (`output.weight` BF16 [262144, 3072]; untied,
  `tied_embeddings: false`).
* `unemb_logits_in_fp32: true` sets `head_dtype = "float32"`
  (`fetched/..._configs_mistral.py:636-637`). On CUDA the head is
  `torch.mm(h_bf16, W_bf16ᵀ, out_dtype=float32)`: BF16 operands, FP32 accumulation and FP32
  logits; no FP32 copy of the weight is made. Other platforms cast both operands to FP32 and run
  `F.linear` (`fetched/vllm_model_executor_layers_logits_processor.py:92-96, 140-182`). Both are
  the same function, because BF16 → FP32 is exact: the oracle is
  `logits = Σ_k fp32(W[v,k]) · fp32(h[k])` with FP32 output, where `h` is the BF16-rounded normed
  readout. The logits are never rounded to BF16. A non-default head dtype is accepted only for
  an unquantized lm_head (`logits_processor.py:150-161`); the lm_head is excluded from
  quantization (`*lm_head`, `*output`, `..._configs_mistral.py:325`).
* There is no logit soft-cap: `softmax_tanh_gating: null`, `model.py:1067-1070`.

## 2. GDP mixer (Gated DeltaProduct, `nvidia/gdp.py`)

Dimensions (`gdp.py:693-726`): H = 24 heads (`n_qk_heads == n_v_heads`, so there is no GQA),
dk = 128, dv = 64, n_h = 3 Householder updates.
* q_dim = 3072
* k_dim = H·n_h·dk = 9216
* v_dim = H·n_h·dv = 4608
* out_dim = H·dv = 1536

### 2.1 Projections
All GDP projections are BF16 in the checkpoint and **served in BF16**. The checkpoint has no
`qscale_weight` for them, and `fp8_scales.py:26, 159-172` adds `*.self_attn.*` of
linear-attention blocks to the quantization exclude list.

From input `x = x_mix` (BF16, [T, 3072]):
```
[q_raw | k_raw | v_raw | z] = [wq; wk; wv; wo_gate] · x     (fused wqkv_gate, gdp.py:732-737, 1535-1542)
   q_raw [T,3072], k_raw [T,9216], v_raw [T,4608], z (gate) [T,1536]
[a | b] = [w_decay; w_beta] · x                              (gdp.py:742-748, 1544-1555)
   a (decay logits) [T,24], b (beta logits) [T,72]
```
All outputs are BF16 (BF16 GEMM with FP32 accumulation).

### 2.2 Causal depthwise conv1d (kernel 4) + SiLU on q, k and v; z is not convolved
* The conv runs over the channel concatenation `[q_raw | k_raw | v_raw]` (16896 channels).
* Its weight is `[q_conv1d; k_conv1d; v_conv1d]` ([16896, 4], BF16), with no bias
  (`gdp.py:777-785`).
* Formula (`gdp_decode_prep.py:98-108`; `gdp.py:1416-1437` with activation `"silu"`):
```
c[t] = silu( w[:,0]·x[t−3] + w[:,1]·x[t−2] + w[:,2]·x[t−1] + w[:,3]·x[t] )   (FP32 math, BF16 out)
```
* Positions before the sequence start contribute 0.
* The conv state holds the last 3 **raw, pre-conv** BF16 inputs per channel, plus `num_spec`
  extra rows for speculative rollback (`gdp.py:867-888`).

### 2.3 Head split (layout verified, `gdp.py:938-964`; `gdp_decode_prep.py:147-170`)
Channels are **head-major**:
* q channel `h·128 + d` → `q[t,h,d]`.
* k channel `(h·3 + j)·128 + d` → `k[t,h,j,d]`.
* v channel `(h·3 + j)·64 + d` → `v[t,h,j,d]`.
* beta logit index `h·3 + j` → `b[t,h,j]` (`gdp.py:961-964`).
* decay logit index `h` → `a[t,h]`.

### 2.4 Gates (`gdp.py:672-681, 930-936`)
```
g[t,h]    = −exp(A_log[h]) · softplus(a[t,h] + dt_bias[h])     FP32; lower_bound = null (no clamp)
β[t,h,j]  = σ(b[t,h,j])                                         FP32 (the logit is BF16, upcast first)
```
* `A_log` and `dt_bias` are BF16 [24] in the checkpoint, held as FP32 parameters
  (`gdp.py:786-789`).
* softplus is linear above 20 (`gdp_log_decay.py:28-30`; FLA convention).

### 2.5 Delta-product recurrence
Per (sequence, head). The state is `S_h ∈ R^{64×128}` (value × key), stored **FP32**
([24, 64, 128] per layer, `gdp.py:883-902`). Initial state is 0.

For each token t:
```
S ← exp(g[t]) · S                                        # decay once per token, before the updates
for j = 0, 1, 2:                                         # Householder updates in order j = 0,1,2
    k̂ = k[t,j] / sqrt(‖k[t,j]‖² + 1e-6)                  # per-update L2 normalisation, FP32
    S ← S + β[t,j] · (v[t,j] − S k̂) k̂ᵀ
q̂ = q[t] / sqrt(‖q[t]‖² + 1e-6)
o[t] = S q̂ · 128^(−1/2)                                  # read once, after the 3rd update
```
* Sources: `gdp.py:122-147, 160-203, 489-511`; `fetched/..._fla_ops_fused_recurrent.py:123-150`
  (L2 norm with eps 1e-6, decay `b_h *= exp(g)` before the delta step, output after the
  update).
* Scale defaults to `K^-0.5` (`fused_recurrent.py:645-646`; cuDNN `scale=q.shape[-1]**-0.5`,
  `gdp.py:344`).
* `o` [T, 24, 64] is stored BF16.

**Equivalence statement.** This is **exactly Gated DeltaNet run over an interleaved sequence of
length 3T**: for each token t, substeps 3t, 3t+1, 3t+2 use `(k[t,j], v[t,j], β[t,j])`.
* The log-decay is `g[t]` on substep 3t and **0** on substeps 3t+1 and 3t+2.
* The query is **zero** on substeps 3t and 3t+1, and `q[t]` on substep 3t+2.
* Only the outputs at substeps 3t+2 are kept.
* The reference implements prefill and fallback decode literally this way, with the stock FLA
  GDN kernels (`_expand_householder_updates`, `gdp.py:122-147`; `cu_seqlens · 3`, `:199`;
  `[:, -1]` output select, `:203, :511`).
* The zero query on the dropped substeps only affects discarded outputs. The L2 norm of a zero
  q is 0 (eps 1e-6), so it is harmless.
* Differences from Qwen3-Next-style GDN beyond the expansion:
  (i) dv = 64 ≠ dk;
  (ii) no GQA;
  (iii) the output gate order (Section 2.6).

### 2.6 Output gate and projection (`gdp.py:792-798, 1572`; `fetched/..._layernorm.py:346-394`)
`RMSNormGated(1536, eps = 1e-5, group_size = 64, norm_before_gate = False, activation = "silu")`:
```
y = o ⊙ silu(z)                                   (FP32)
y_h = y_h · rsqrt(mean_{64}(y_h²) + 1e-5)         per head (group of 64)
y = bf16( y ⊙ o_norm.weight )                     (o_norm.weight BF16 [1536])
u_mix = wo · y                                    (wo BF16 [3072, 1536], served BF16)
```
**Gate-then-norm** (`norm(x·silu(z))`) is "mamba2" style. It is not Qwen3-Next's
`norm(x)·silu(z)`.

## 3. Sparse MQA attention blocks (8 blocks)

### 3.1 Projections (`nvidia/sparse_mqa.py:740-767, 796-813`)
* `q = wq · x_mix` → [T, 16, 256]
* `k = wk · x_mix` → [T, 256] (1 KV head)
* `v = wv · x_mix` → [T, 256]
* All are MXFP8 W8A8 (Section 5); `wq` [4096,3072], `wk`/`wv` [256,3072], each with an FP32
  `qscale_weight`.
* There is **no q/k norm, no RoPE** (`nope: "nope"`). Positions are never passed to this
  module (`model.py:530`), and no rope/sink/ssmax code exists in `mistral_large5/`.
  `rope_theta` in `params.json` is unused by the text model.
* `ssmax_scaling: false`; `softmax_tanh_gating: null`.

### 3.2 Attention
For query token t, with `I_t` the selected key positions (Section 3.4; at most 2048, causal, and
always a subset of [0, t]):
```
s[h, p]  = (q[t,h] · k̂[p]) · 256^(−1/2)          (sparse_mqa.py:757 scaling = head_dim^-0.5 = 1/16)
P[h, ·]  = softmax over p ∈ I_t                  (no sink: triton kernel asserts attn_sink is None, sparse_mqa_triton.py:754-755)
out[t,h] = Σ_p P[h,p] · v̂[p]                      → [T, 16·256 = 4096]
u_mix    = wo · out                               (wo [3072, 4096], MXFP8 W8A8)
```
`k̂` and `v̂` are the cached values (Section 3.3). The current token's K/V are written to the
cache before attention, so the token can attend to itself.

### 3.3 KV cache (`dsa.fp8_kv_cache: true` → `kv_cache_dtype = "fp8_ds_mla"`)
* Source: `sparse_mqa_fp8_cache.py:5-7, 47-66`; the docstring at `sparse_mqa.py:13-19` says this
  is for "checkpoints trained with an FP8 KV cache".
* Each token's cache row is 528 bytes: `[K e4m3 ×256 | V e4m3 ×256 | 4 × FP32 scales]`.
* There is one scale per 128 values: K[0:128], K[128:256], V[0:128], V[128:256].
* Scale rule:
  `scale = 2^ceil(log2(max(amax, floor·448)/448))` (bit trick at line 57, `scale_floor = 0`);
  `x̂ = e4m3(clamp(x/scale, ±448)) · scale`.
  - Triton's default FP32→e4m3 rounding is used; this is assumed to be RNE, since the call
    passes no explicit rounding mode.
  - An all-zero group gets scale 0 and quantized value 0.
* Decode multiplies BF16-cast FP8 codes by their power-of-two scale, which is exact
  (`sparse_mqa_triton.py:195-213`).
* Prefill dequantizes into a BF16 workspace (`sparse_mqa.py:630-643`); the result is the same
  value.
* Q is not quantized.
* The softmax probabilities are rounded to BF16 before P·V in the Triton kernel
  (`sparse_mqa_triton.py:118, 212-213`). This is an implementation profile.

### 3.4 DSA lightning indexer (`nvidia/indexer.py:570-704`)
Config: `index_n_heads = 4`, `index_head_dim = 128`, `topk = 2048`, `norm_eps = 1e-6`,
`fp8_indexer: true` (`fetched/..._configs_mistral.py:599-617`).

The indexer input is `x_mix`, the BF16 normed attention input (`sparse_mqa.py:803-810`; the
read stores it, `model.py:430-434`):
```
qi   = wq_b · LayerNorm_{q_input_norm}(x_mix)       q_input_norm: weight+bias [3072], eps 1e-6;
                                                    wq_b [512,3072] MXFP8 W8A8 (quantize_indexer_q_projection: true)
                                                    → [T, 4, 128]
ki   = LayerNorm_{k_norm}( wk · x_mix )              wk [128,3072] BF16; k_norm weight+bias [128], eps 1e-6;
                                                    FP32 LN rounded to BF16 (indexer.py:340-345)
wts  = weights_proj · x_mix                          [4, 3072] BF16 → [T, 4]
```
* `wk` and `weights_proj` are a fused BF16 linear (`wk_weights_proj`, `quant_config = None`,
  `indexer.py:616-623`).

FP8 quantization (`indexer.py:92-105, 133-159, 276-296`):
* Q uses one power-of-two scale per (token, head) over 128 values.
* K uses one per token over 128 values.
* Both use the same ceil-pow2 rule, ±448 clamp and e4m3 codes.
* amax floors are `dsa_fp8_indexer_{q,k}_amax_floor = 0.0` from the config
  (`..._configs_mistral.py:610-615`); this overrides the module default 1e-10.

Score for query t and key position s ≤ t (causal, inclusive):
```
I(t,s) = Σ_{h=0..3} wts[t,h] · (128^(−1/2) · 4^(−1/2)) · ReLU( q̂i[t,h] · k̂i[s] )
```
* `q̂i` and `k̂i` are the FP8-dequantized values.
* The 1/√128 · 1/√4 factor is `weights_scale` (`indexer.py:625`).
* The q scale is folded into the weight and the k scale multiplies the dot product
  (`indexer.py:151-155`, `:703`).
* The ReLU applies **per head, before the head weighting and the sum over heads**. The fork's
  torch references for the same `fp8_mqa_logits` / `fp8_paged_mqa_logits` contract
  (`fetched/vllm_v1_attention_ops_rocm_aiter_mla_sparse.py`, fork path
  `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`) compute
  `logits[m,n] = Σ_h w[m,h] · ReLU(k_scale[n] · (q[m,h] · k[n]))` for prefill (`:994-1043`) and
  `Σ_h w[h] · ReLU(q[h] · k[n]) · k_scale[n]` for paged decode (`:527-574`). These agree because
  the scale is a nonnegative power of two (`fetched/vllm_utils_deep_gemm.py:720-724`: "relu
  commutes with a positive scale"). Both upcast the FP8 codes exactly and accumulate in FP32;
  masked positions are −∞. The DeepGEMM CUDA kernel itself was not read.
* Heads are padded to 32 with zero weights for DeepGEMM, which has no effect
  (`indexer.py:82-89, 156-159`).

Selection (`fetched/vllm_model_executor_layers_indexer_topk.py:615-630`, torch reference):
* `I_t` = the top-2048 scores over `s ∈ [0, row_end)`, where `row_end = t+1` (request-relative).
* Rows shorter than 2048 are padded with −1.
* **When the context is at most 2048 tokens, every causal position is selected, so attention is
  exactly dense causal attention over the FP8 KV.**
* Production top-k kernels may rank BF16-rounded logits, and tie order is unspecified
  (`sparse_attn_indexer.py:668`).

Indexer K cache: `[128 × e4m3 | 4-byte scale]` per token per layer (`indexer.py:459-464`).

**`sharing` string.** It is per sublayer and reduced to mixer sublayers only
(`fetched/..._configs_mistral.py:618-635`): `full` → `F` (sparse, own indexer), `shared` → `S`
(sparse, reuses the previous indexer's top-k), `off` → `D`.
* Here every attention sublayer (5, 12, 21, 30, 39, 48, 57, 64) is `full`. Each of the 8
  attention blocks runs its own indexer and its own top-k (`common/layer_pattern.py:105-108`).
* `off` occurs only at GDP and FFN positions, where it is meaningless.

## 4. FFNs

### 4.1 Activation (`hidden_act = "clamped_relu2"`, clamp C = `squared_relu_tanh_clamp_scale = 16`)
```
act(h) = ( max(0, C · tanh(h / C)) )²         (range 0..256)
```
* Dense and shared FFN kernel (`mlp.py:32-35`): FP32 math with one rounding to BF16 at the end.
* The Triton fallback for routed experts (`moe.py:195-199`) rounds `C·tanh(h/C)` to BF16
  before ReLU². This is an implementation-profile difference.
* There is **no gate** (non-GLU, "NO_MUL").

### 4.2 Router (`moe.py:51-102, 154-192, 307-318`; config `..._configs_mistral.py:579-597`)
```
ℓ   = gate.weight · x_sc              gate [512, 3072] BF16; FP32 output (GateLinear force_fp32_compute,
                                      out_dtype fp32: bf16×bf16 → fp32 accumulate)
s_e = σ(ℓ_e)                          FP32
key_e = s_e + router_biases[e]        router_bias_space "score"; router_biases F32 [512] (use_load_balancing_bias)
E_t = top-10 of key                   (num_expert_groups 1, so no group restriction); ties → lower expert id
g_k = s_{e_k} / Σ_{k'} s_{e_k'} · 3.16   (NORMALIZED_SIGMOID → sigmoid scoring + renormalise; routed_scale 3.16)
```
* The bias affects **selection only**. The weights use unbiased sigmoid scores, renormalised over
  the selected 10.
* The tie rule comes from packing `(BLOCK_E−1−col)` in the low bits (`moe.py:76-92`).

### 4.3 Routed experts (latent)
```
r   = routed_expert_down_proj · x_sc          [768, 3072] BF16, served BF16 (no qscale; fp8_scales.py:27,170-171)
y   = Σ_k g_k · W2_{e_k} · act( W1_{e_k} · r )   W1_e [4096, 768], W2_e [768, 4096], MXFP4 (Section 5)
z   = RMSNorm_{routed_expert_norm}(y)          weight [768], eps 1e-5 (expert_latent_rms_norm: true)
routed = routed_expert_up_proj · z            [3072, 768] BF16, served BF16
```
* Sources: `moe.py:319-333, 383-403, 421-429, 440-451`.
* Routing weights are applied after GEMM2 (`fetched/..._flashinfer_cutedsl_mxfp4_moe.py:325-327`).
* The expert output is BF16.
* Observation: the RMSNorm after the weighted sum makes `routed_scale = 3.16` irrelevant except
  through ε.

### 4.4 Shared expert (`moe.py:374-381`)
```
shared = W2s · act( W1s · x_ffn )      W1s [4096, 3072], W2s [3072, 4096], MXFP8 W8A8; intermediate 4096 = expert_hidden_dim × 1
```
The FFN update is `u_ffn = routed + shared`.

### 4.5 Dense FFN (blocks 0, 1, 38, 39)
```
u_ffn = W2 · act( W1 · x_ffn )          W1 [12288, 3072], W2 [3072, 12288], MXFP8 W8A8 (ffn.ffn.w1/w2 + qscale_weight)
```
Source: `mlp.py:72-109`.

## 5. Quantization semantics

### 5.1 What the reference serves for this checkpoint
The checkpoint has `qscale_weight` tensors, so the `quantization` block is kept
(`..._configs_mistral.py:287-316`). It becomes ModelOpt MXFP8 with
`packed_mxfp4_routed_experts` (`:319-339`, `mxfp4_routed_experts.py:449-509`).

| Tensor group | Served as |
|---|---|
| attention wq/wk/wv/wo; indexer wq_b; shared_experts w1/w2; dense ffn w1/w2; mtp_linear (and MTP attention/shared) | **MXFP8 W8A8**: weight e4m3 with UE8M0 scale per 1×32 along K; activation dynamically quantized per 1×32 along K |
| routed experts | **MXFP4 weights × MXFP8 activations** (W4A8) on SM100/103 (CuTe-DSL `quant_mode="w4a8"`, `fetched/..._flashinfer_cutedsl_mxfp4_moe.py:241, 328-333`); W4A16 via Humming on SM90 (`mxfp4_routed_experts.py:400-424`) |
| GDP wq/wk/wv/wo_gate/w_decay/w_beta/wo; routed_expert_down/up_proj | BF16 (excluded: no scales, `fp8_scales.py:26-27,159-172`) |
| gate (router) | BF16 weight, FP32 output (`moe.py:307-313`) |
| indexer wk/weights_proj | BF16 (`indexer.py:616-623`) |
| lm_head (output) | excluded from quantization; FP32 head dtype |
| embeddings, norms, conv, A_log, dt_bias, connection logits | BF16/FP32 as stored |

### 5.2 MXFP8 linears: weight conversion and activation quantization
* Weight conversion: `W8 = e4m3( clamp(W_bf16 / qscale, ±448) )`, with the scale stored as the
  UE8M0 exponent of the FP32 power-of-two `qscale_weight` (`model.py:133-181`).
* Activations: dynamic, per token, per 32 consecutive K elements.
  `scale = 2^ceil(log2(amax/448))` (UE8M0 with round-up), then
  `e4m3(clamp(x/scale, ±448))` with RNE.
  - Sources: `wide_residual.py:84-101` (fused into the residual read, with explicit
    `fp_downcast_rounding="rtne"`) and `fetched/..._mxfp8_utils.py:64, 162` (generic,
    `ceil(log2(amax/448))`).
  - The input to quantize is the BF16-rounded normed activation.
* `qdynamic_act: true`, `qscheme_act: BLOCK`, `qformat_act: fp8_e4m3`, `block_size_in: 32` in
  `params.json` describe this scheme. The README says it was "trained … at MXFP8 precision".

### 5.3 MXFP4 routed experts (`converted.PackMxfp4RoutedExperts: true`)
* `experts.N.w1.weight` U8 [4096, 384]: rows = out (4096), 768/2 bytes per row.
* `w1.weight_scale` U8 [4096, 24]: one UE8M0 per 32 inputs.
* `w2.weight` U8 [768, 2048] and `w2.weight_scale` U8 [768, 128] follow the same pattern.
* Row-major `[out, in/2]`. Byte `j` holds input elements `2j` (**low nibble**) and `2j+1`
  (**high nibble**) (`fetched/..._mxfp4_utils.py:256-268, 397-398`).
* E2M1 code table (sign is bit 3): `0, .5, 1, 1.5, 2, 3, 4, 6, −0, −.5, −1, −1.5, −2, −3, −4, −6`
  (`:246-249`).
* Scale = `2^(e − 127)` (E8M0 bias 127; `model.py:173` decodes the same way).
* The loader copies the bytes unchanged and only re-tiles the scales
  (`mxfp4_routed_experts.py:89-95`).
* Data check (layer 7, expert 7, w1): each 32-block's max |code| is 4 or 6, consistent with the
  OCP rule `scale = 2^(floor(log2 amax) − 2)` (`..._mxfp4_utils.py:347-353`). Scale exponents
  span −63 … −5, with about 2% of blocks below max − 17. For w2 they span −8 … −5.
* There is no FP32 global scale and no per-expert alpha (`alpha = 1`,
  `flashinfer_cutedsl_mxfp4_moe.py:106-110`).
* `experts_fake_quant: "mxfp4"` indicates that the experts were trained with MXFP4 fake-quant
  weights, so the MXFP4 values are the trained weights.

### 5.4 Are the BF16 + `qscale_weight` weights pre-quantized? No.
Measured on `layers.5.attention.wq` and `layers.5.shared_experts.w1`:
* `qscale_weight` is always a power of two and equals `2^ceil(log2(amax_block/448))` for
  **every** 1×32 block. Every block has `amax/scale ∈ (224, 448]`. The scale is therefore just
  the dynamic MXFP8 scale of the BF16 weight and carries no extra information.
* Only about **6%** of `W/scale` values are exactly representable in e4m3. Rounding to MXFP8
  gives a relative RMS error of about 2.7%. **The BF16 weights are full-precision master weights,
  not fake-quantized values.**

An oracle has two defensible definitions:
* **(A) Served/trained function (recommended).** MXFP8-quantize the weights of the Section 5.1
  MXFP8 linears with the stored scale (RNE). Quantize their inputs dynamically per 1×32 as in
  Section 5.2. Use exact MXFP4 dequantization for the experts, with expert inputs MXFP8
  (SM100 reference) or BF16 (SM90 reference). Keep everything else in BF16 with FP32 norms,
  gates and recurrence.
* **(B) BF16 oracle.** Use BF16 weights and activations everywhere except the MXFP4 experts.
  This deviates from what the reference serves by MXFP8 rounding (about 2.7% relative per
  weight).

**Losslessness (5090, sm_120a).**
* MXFP8 and MXFP4 can be stored as-is and consumed by block-scaled MMA with UE8M0 per-32
  scales (`kind::mxf8f6f4` / `mxf4`). This keeps exactly the reference-served values.
* MXFP4 → NVFP4: the E2M1 codes are identical, and a 32-block becomes two 16-blocks with the
  same scale. A UE8M0 scale `2^e` is exact as an E4M3 block scale only if
  `e − G ∈ [−9, 8]` for the chosen per-tensor FP32 global `2^G`. For the sampled w1, about 2% of
  blocks fall outside that window and would need re-rounding (they are tiny, but the conversion
  is not bit-exact). w2 fits.
* BF16 → MXFP8 is lossy relative to BF16 but exact relative to the reference.
* GDP and latent projections have no reference quantization; any quantization of them is new
  approximation.

## 6. MTP head (`nvidia/mtp.py`; config `..._configs_mistral.py:850-939`)

`n_layers 1`, `depth 3`. One shared module is applied sequentially 3 times (`n_predict = 1`,
`num_speculative_tokens = 3`). Settings: `norm_strategy "megatron"`, `is_moe`,
`shortcut_moe: true`, `nope`, its own DSA (topk 2048, 4×128, FP8 indexer,
**`fp8_kv_cache: false` → BF16 KV**). There is **no wide residual** (`num_residual_streams = 1`)
and no connection tensors. Embedding and lm_head are shared with the target
(`mtp.py:219, 360-366, 437-438`).

Step input: `h` = the target's final normed hidden for position t (`target_activation_layers "-1"`;
`model.py:827-830` returns the normed readout), and `e = embed(token_{t+1})`.
```
x0   = mtp_linear · [ RMSNorm_{mtp_norm_e}(e) ; RMSNorm_{mtp_norm_h}(h) ]   mtp_linear [3072, 6144] MXFP8; embedding half first (mtp.py:104-117, 283-288)
a    = RMSNorm_{attention_norm}(x0);  r1 = x0 + SparseMQA(a)               (own indexer, own BF16 KV cache; no RoPE)
f    = RMSNorm_{ffn_norm}(r1)
moe  = Routed( RMSNorm_{shortcut_moe_pre_norm}(x0) ) + Shared(f)           shortcut reads x0, the pre-attention residual (mtp.py:172-189)
out  = RMSNorm_{mtp_norm}(r1 + moe)                                         (mtp.py:293-296)
draft logits = output.weight · out
```
* **Shortcut aliasing.** In the fork, `shortcut_in = residual` aliases `x0`
  (`mtp.py:173-178`), and `post_attention_layernorm(attn_out, residual)` is
  `ir.ops.fused_add_rms_norm.maybe_inplace` (`fetched/vllm_model_executor_layers_layernorm.py:90-96`).
  When that op runs in place, the shortcut reads `r1 = x0 + attn` rather than `x0`. The fork's
  ROCm PR (#13) treats this as a bug and reads `x0`; llama.cpp (`src/models/nemochonk.cpp`) reads
  `x0`. This spec takes `x0`, the intent the trunk's shortcut also follows. Which value CUDA
  serving computes is unverified; teacher-forced acceptance favours `x0` (2.69 tokens per
  round against 2.55 for `r1`, measured with the reference harness).
* Weights are `mtp_layers.0.*`, `mtp_linear`, `mtp_norm{,_e,_h}`. The MTP MoE has its own 512
  MXFP4 experts (1.7 GB).
* The forward ignores positions (`del positions`, `mtp.py:280`): the MTP attention is NoPE, so a
  position only selects the KV slot and the causal extent.
* `index_share_for_mtp_iteration` is rejected for ML5 (`..._configs_mistral.py:641-644`), so
  every draft step runs the MTP's own indexer and top-k over the MTP's own indexer cache.

### 6.1 Sequential drafting (`--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`)

The proposer is `MTPSpeculator` (`fetched/..._spec_decode_mtp_speculator.py`, fork path
`vllm/v1/worker/gpu/spec_decode/mtp/speculator.py`), a `TargetDependentARSpeculator`
(`fetched/..._target_dependent_ar_speculator.py`, fork path
`vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`; cited below as `tdar:`).
The draft module is loaded from the target checkpoint (`fetched/..._spec_decode_mtp_config.py`,
fork path `.../spec_decode/mtp/config.py:44-56`). `MistralLarge5MTP.forward` returns one tensor,
the normed `out`, so the logits input and the fed-back hidden are the same tensor
(`tdar:330-337`, `mtp.py:390-397`).

Write `M(h, e)` for the MTP layer of Section 6 applied to target-or-draft hidden `h` and token
embedding `e`; it also writes one row of MTP KV (attention and indexer) at the step's position.

**Draft prefill (every engine step, after the target forward).** It runs over *all* rows of the
target's batch, reusing the target's attention metadata and slot mappings, since batch shape and
KV layout are identical (`tdar:142-147, 229-246`):
* Row j of a request whose target rows are positions `p_0 … p_{L−1}` has position `p_j` (copied,
  `tdar:494-499`) and inputs `h = h_target[p_j]` (the target's normed readout, Section 1.5) and
  token `ids_target[p_{j+1}]`; the input ids are the target's shifted left by one
  (`tdar:483-488`).
* Let `L' = L − num_rejected`. The last accepted row `j = L'−1` takes as its token
  `last_sampled`, the token the target just sampled at `p_{L'−1}+1` (the corrected or bonus
  token). During a chunked prompt prefill, where nothing was sampled, it takes the first token of
  the next chunk instead (`tdar:471-492`).
* Hence **MTP KV at position s always holds `M(h_target[s], embed(token[s+1]))`**, computed from
  the target's hidden state, for every prompt and every accepted position.
* Rows at rejected positions are still computed and write KV slots past the accepted length. The
  accepted row does not see them because they lie after it causally, and later rows overwrite
  them (`tdar:142-147`). The draft sequence length is the target's (`tdar:504`).
* With an adaptive draft length of 0 the prefill still runs, without sampling, "only to keep the
  drafter KV in sync" (`tdar:245, 370-372`).
* Draft 1 is sampled from row `L'−1`'s output; this predicts position `P+2`, where `P = p_{L'−1}`
  (`tdar:350-389`, comment at `:352-355`).

**Depth steps 2 and 3** (`fetched/..._autoregressive_speculator.py:227-267`; one query per
request, `tdar:391-439`):
* Step 2 uses position `P+1`, `h = out₁` (the normed output of the draft-1 row) and
  `e = embed(d₁)`; it writes MTP KV at `P+1` and samples `d₂` (`tdar:565-616`: input id
  `= draft_tokens[:,0]`, position `+1`, `seq_len = target_seq_len − num_rejected + 1`).
* Step 3 uses position `P+2`, `h = out₂` and `e = embed(d₂)`, writes KV at `P+2` and samples `d₃`
  (`tdar:619-689`: the fed-back hidden is copied at `:661-676`; position and seq_len advance at
  `:678-689`).
* `advance_draft_positions` is true, so each depth writes a new KV position
  (`..._autoregressive_speculator.py:113-116`).
* The KV rows at `P+1` and `P+2` depend on the drafts. They are not kept: the next draft prefill
  rewrites every row of the next verified window from target hidden states, at positions
  `P+1 … P+4`.

**Greedy drafts.** `draft_sample_method` defaults to `"greedy"`. Each draft is `argmax` of the
draft logits, and rejection sampling treats the draft distribution as one-hot
(`fetched/vllm_config_speculative.py:696-701`; `fetched/..._spec_decode_speculator.py:614-660`,
greedy branch `:658-659`). The README command sets no sampling method. `"probabilistic"` would
Gumbel-sample at the request temperature, ignore top-k/top-p (`speculator.py:733-739`) and cache
the draft logits for the ratio test. With greedy drafts, verification accepts `d` with
probability `p_target(d)` under the request's sampling distribution and resamples from `p_target`
restricted to tokens other than `d` on rejection (standard rejection sampling with a one-hot q;
the rejection-sampler file was not read).

## 7. Vision (low priority)

Pixtral-style tower (`params.json vision_encoder`; `MistralLarge5ForConditionalGeneration`,
`model.py:1212-1290`):
* `patch_conv` 14×14 → 2048 channels (`image_size` 1540, so at most 110×110 patches), then
  `ln_pre` RMSNorm.
* 30 layers of hidden 2048, 16 heads, SwiGLU 6144 (`w1/w2/w3`), RMSNorm, with Pixtral 2D RoPE
  (θ = 1e4).
* `pre_mm_projector_norm` RMSNorm(2048, eps 1e-5, `model.py:1249-1252`).
* `patch_merger.merging_layer` [2048, 8192]: 2×2 spatial merge.
* `vision_language_adapter` `w_in` [3072, 2048] → GELU (tanh approximation, `model.py:1239-1248`)
  → `w_out` [3072, 3072], with no bias.
* Image tokens: 10 (`image`), 12 (`break`), 13 (`end`).
* About 3.3 GB BF16.

## 8. Ambiguities and implementation-specific behaviour

1. **Residual stream precision.** The streams are BF16 because `residual_in_fp32` is unset.
   The fused kernel uses FP32 FMAs for the write, rounds the read-mix to BF16 before the
   RMSNorm, and adds `routed + shared` in FP32. The native path rounds the gate factors and the
   sum to BF16. Training precision is not stated. An engine may keep FP32 streams as an
   accuracy improvement, but that is not bit-faithful.
2. **Activation quantization.** MXFP8 activation quantization is part of the trained
   (MXFP8-QAT) function, but its *exact* training-side rounding (TE scale rule, RNE) is assumed
   from the inference code, not proven. Routed-expert input precision differs by platform in
   the reference: MXFP8 on SM100, BF16 on SM90 Humming.
3. **Expert intermediate after `act`.** In W4A8 mode the CuTe kernel presumably re-quantizes the
   intermediate to MXFP8 before GEMM2. The kernel source (FlashInfer) was not downloaded, so
   this is **unverified**. The Triton fallback keeps it BF16.
4. **Clamp rounding point.** `clamped_relu2` rounds the clamp result to BF16 before ReLU² in the
   Triton experts fallback (`moe.py:195-199`) but not in the dense/shared kernel (`mlp.py:32-35`).
5. **Rounding inside kernels.** FP8 cast rounding in the KV cache writer and the indexer
   quantizers uses Triton defaults, assumed RNE. The sparse-attention P is rounded to BF16
   before PV. Indexer logits may be ranked in BF16 (DeepSelect) on some paths. Top-k tie order
   is unspecified.
6. **Indexer amax floor.** The config sets 0.0 (the module default is 1e-10). An all-zero
   q-head or k row gives scale 0 and contributes 0.
7. **Interpretation of `routed_scale = 3.16`.** It multiplies the routing weights but is then
   largely cancelled by `routed_expert_norm`. Apply it as specified; do not "simplify" it away
   without accounting for ε.
8. **Dead sharing entries.** `sharing` entries at non-attention sublayers are ignored. The
   per-sublayer string is filtered to mixer positions.
9. **Unverified kernels.** The indexer score formula, FP32 lm_head and sequential MTP proposer
   are settled from the fork's Python sources (Sections 1.5, 3.4, 6.1). The DeepGEMM and
   FlashInfer CUDA kernels themselves were not read; the oracle follows the fork's torch
   references for them.
10. **Prefix caching.** GDP prefill checkpoints (`gdp.py:397-451`) and cuDNN/Cake kernel
    variants are serving mechanics, not semantics.

### Sizes (from headers)
* Routed experts: 47.9 GB, at 3,342,336 bytes per expert (w1 + scale + w2 + scale; 28 layers ×
  512 experts). The MTP experts add 1.7 GB.
* GDP and attention projections: 4.4 GB.
* Embedding and output: 1.6 GB each.
* Shared experts: 1.4 GB.
* Dense FFN: 0.6 GB.
* Router and latent projections: 0.35 GB.
* Vision: 3.3 GB.
* Total: 63.3 GB.
* Per-token KV: 8 × 528 B (MQA) + 8 × 132 B (indexer) = 5280 B, or 5.3 GB per 1M tokens.
* Per-sequence GDP state: 32 × 24 × 64 × 128 × 4 B ≈ 25 MB (FP32), plus the conv state
  (3 rows × 16896 × 2 B × 32 ≈ 3.2 MB).

## 9. Tokenizer, chat format and parsers

The reference serves with `--tokenizer-mode mistral --reasoning-parser mistral
--tool-call-parser mistral --enable-auto-tool-choice` (`README.md:220-228`). It recommends
`temperature = 1.0`, `top_p = 1.0` and `min_p = 0.005`, with `reasoning_effort` set explicitly
(`README.md:112, 233-235`).

### 9.1 Tokenizer (`tekken.json`)
* The fork pins `mistral_common[image] >= 2.0.0rc1` (`fetched/requirements_common.txt:38`,
  fork path `requirements/common.txt`). The only release satisfying that pin is the pre-release
  `2.0.0rc1`; the latest stable release on PyPI is 1.13.1. vLLM's wrapper delegates all prompt
  rendering to it (`fetched/vllm_tokenizers_mistral.py:407-440`), rejects chat-template kwargs
  (`:177-182`), and validates `reasoning_effort` against the library enum (`:184-192`).
* Tekken is a byte-level BPE, tiktoken-style, with the pre-tokenizer regex `config.pattern`.
  `config.version` is **`v15`**; the README's "n4-v6" is a product name, not this field.
  `num_vocab_tokens = default_vocab_size = 262144`, and `default_num_special_tokens = 1000`.
* Ids 0-999 are special tokens. BPE rank r has id `r + 1000`, for 261,144 ranks
  (`mistral_common/tokens/tokenizers/tekken.py:479-496`). `encode` never parses special-token
  text: a literal `[INST]` in user text is encoded as ordinary bytes.
* Named special tokens (the rest are `<SPECIAL_n>` fillers):

  | id | token | id | token |
  |---|---|---|---|
  | 0 | `<unk>` | 14-16 | `[PREFIX]` `[MIDDLE]` `[SUFFIX]` |
  | 1 | `<s>` (BOS) | 17, 18 | `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]` |
  | 2 | `</s>` (EOS) | 19 | `[TOOL_CONTENT]` |
  | 3, 4 | `[INST]`, `[/INST]` | 24, 25 | `[AUDIO]`, `[BEGIN_AUDIO]` |
  | 5, 6 | `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]` | 32 | `[ARGS]` |
  | 7, 8 | `[TOOL_RESULTS]`, `[/TOOL_RESULTS]` | 33 | `[CALL_ID]` |
  | 9 | `[TOOL_CALLS]` | 34, 35 | `[THINK]`, `[/THINK]` (`is_control: false`) |
  | 10 | `[IMG]` | 36, 37 | `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]` |
  | 11 | `<pad>` | 12, 13 | `[IMG_BREAK]`, `[IMG_END]` |

* `tekken.json` also carries `image` = {patch 14, max size 1540, spatial merge 2} and
  `model_settings_builder` = {`reasoning_effort`: enum `low | high | max`, accepts none,
  default `high`; `json_schema`}.

### 9.2 Prompt encoding (`InstructTokenizerV15` → V13 → V11 → V7; `InstructRequestNormalizerV15`)
The prompt is `<s>` followed by every message in request order, with nothing appended after the
last message (`mistral_common/tokens/tokenizers/instruct.py:90-96, 193-277`):
* **System:** `[SYSTEM_PROMPT] text [/SYSTEM_PROMPT]`, kept in its position. The V15 normalizer
  passes `system_prompt=None`, so it is not merged into a user turn
  (`mistral_common/protocol/instruct/normalize.py:685`; `instruct.py:1004-1020`). A system message
  containing thinking is rejected (`instruct.py:1541-1546`).
* **User:** `[INST] content [/INST]`, images first (`instruct.py:518-576, 1048-1084`). The
  **first** user message (V13+, `instruct.py:1405`) is preceded by:
  - `[AVAILABLE_TOOLS] json.dumps(tools) [/AVAILABLE_TOOLS]` when tools are given (`strict`
    dropped from each tool, `:543-561`);
  - then `[MODEL_SETTINGS] json [/MODEL_SETTINGS]` (`:563, 1520-1539`). The JSON is
    `model_dump(exclude_none)` with top-level keys sorted, dumped with Python's default
    separators and `ensure_ascii=False`. An absent `reasoning_effort` resolves to the builder
    default `high` (`mistral_common/tokens/tokenizers/model_settings_builder.py:82-95,
    180-203, 284-302`). So **every prompt carries a settings block**, for example
    `{"reasoning_effort": "high"}`. A `json_schema` response format adds the key `json_schema`
    first. Reasoning effort is therefore a prompt token sequence, not a sampler setting.
    Changing it, or the tools, changes the prompt from the first user turn onward.
* **Assistant:** its content chunks in order, then the tool calls, then `</s>` unless it is a
  prefix (`instruct.py:1265-1293`):
  - a thinking chunk is `[THINK] text [/THINK]` (the end token is omitted when the chunk is
    unclosed; `:825-826, 1467-1482`);
  - each tool call is `[TOOL_CALLS] name [ARGS] json.dumps(arguments, ensure_ascii=False)`,
    with no call id from v13 on (`:1425-1438`).
  - OpenAI `reasoning` / `reasoning_content` fields become one leading closed thinking chunk
    (`mistral_common/protocol/instruct/messages.py:386-440`). The normalizer does not strip
    earlier turns' thinking, so it is re-encoded whenever the client sends it back.
  - Arguments are parsed and re-dumped (`instruct.py:579-583, 754-763`). Their re-encoded tokens
    therefore need not equal the tokens the model generated, which matters for KV prefix
    reuse across turns.
* **Tool result:** `[TOOL_RESULTS] content [/TOOL_RESULTS]`, with no call id
  (`instruct.py:1440-1465`). Results are reordered to the order of the preceding calls
  (`normalize.py:593-606, 634`).
* Example:
  `<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]U[/INST]`.
  The model then generates `[THINK]…[/THINK]answer</s>`, or
  `[THINK]…[/THINK][TOOL_CALLS]f[ARGS]{…}</s>`; generation stops at EOS (id 2).

With `--kv-ram-system-prompts`, the RAM checkpoint ends after the leading system messages and
any tool list immediately following them, before `[MODEL_SETTINGS]`. Tools are emitted only
before the first user turn, including when later turns replay the history, so the boundary
stays stable. Without leading system messages there is no system checkpoint. Prefill splits at
the exact token frontier and saves the DSA pages, GDP recurrent and convolution state, and tail
logits. With MTP enabled, it also saves the draft KV planes and pending hidden state so suffix
prefill can build the next draft history row. Draft acceptance evidence starts fresh for each
request.

### 9.3 Output parsing and constrained decoding
* Both parser flags resolve to `MistralParser` (`fetched/vllm_parser_mistral.py`, fork path
  `vllm/parser/mistral.py`; adapters in `fetched/vllm_reasoning_mistral_reasoning_parser.py:1-6`
  and `fetched/..._tool_parsers_mistral_tool_parser.py:1-49`).
* `[THINK]` is in the vocabulary, so reasoning uses the special-token encoding
  (`vllm_parser_mistral.py:325-331`). The state machine starts in CONTENT (`:177-296`):
  - `[THINK]` enters REASONING; `[/THINK]` returns to CONTENT;
  - `[TOOL_CALLS]` ends reasoning implicitly and starts a call;
  - a repeated `[THINK]` or a stray `[/THINK]` is absorbed;
  - trailing reasoning whitespace is stripped, and whitespace-only content before tool calls is
    dropped.
* Tool calls are `[TOOL_CALLS]name[ARGS]{json}`, repeated for parallel calls, with argument
  JSON streamed as deltas. The client-visible call id is a random 9-character alphanumeric
  string (`:87-101`).
* **Grammar.** For a Tekken tokenizer of version 11 or later, `adjust_request` replaces
  `response_format` with a Lark grammar from mistral-common's `GrammarFactory` and runs it as a
  structured-output constraint (`vllm_parser_mistral.py:368-460`;
  `fetched/vllm_tokenizers_mistral.py:567-580`). With template
  `mistral_common/guidance/data/think_grammar.lark.jinja:1-35`:
  - `body` is `think? (content | fcalls)` for `auto`, `think? fcalls` for `required` or a named
    tool, and `think? content` for `none`;
  - `think` is `[THINK] content [/THINK]`;
  - `fcall` is `[TOOL_CALLS] SAFE_WS? name [ARGS] SAFE_WS? %json{schema} SAFE_WS?`, written
    `(…)+` when `parallel_tool_calls` is set (`mistral_common/guidance/grammar_factory.py:101,
    220-285`). Argument schemas are enforced only for `strict` tools; others accept any JSON
    object.
  - A text request with no tools and `tool_choice: auto` gets **no grammar**
    (`grammar_factory.py:127-169`). A `json_object` / `json_schema` response format gets a JSON
    grammar (`:171-200`), and its schema also appears in `[MODEL_SETTINGS]`.
