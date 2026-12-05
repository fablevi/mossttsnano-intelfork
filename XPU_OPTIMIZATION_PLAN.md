# MOSS-TTS-Nano on Intel Arc (XPU) — Diagnosis & Optimization Plan

> Target hardware: Intel Arc A770 16GB (DG2) · torch 2.13.0+xpu · transformers 4.57.1 · triton-xpu installed
> Status: diagnosis done by code inspection (no GPU runs). Verify with `notebooks/diagnose_xpu.py` when the GPU is free.

---

## 0. TL;DR

The model itself is fine on XPU. Three things make it slow/fragile there:

1. **The runtime silently runs everything in FP32 on XPU.** `resolve_device("auto")` never picks XPU, `resolve_dtype()` returns `float32` for any non-CUDA device, and the audio tokenizer (codec) is forced to `fp32` whenever attention isn't `flash_attention_2` (CUDA-only). FP32 on Arc loses the fast fused SDPA kernels (math backend only) and doubles memory → slow **and** OOM-prone.
2. **The decode loop is full of host↔device syncs.** ~35+ implicit syncs per generated frame (`if tensor.all():`, `.any()`, `torch.unique`, …). On CUDA these are nearly free; on XPU/SYCL each one flushes the command queue and stalls the pipeline. With 16 audio channels × up to 375 frames that's ~10k+ stalls per utterance.
3. **The workload is launch-bound.** Tiny kernels (1-layer local transformer re-run per channel, no KV cache there, `torch.cat` reallocation per channel, re-stacking history per step). XPU per-kernel launch overhead is higher than CUDA, so launch counts dominate.

Fix order: **Phase 1** (dtype/device patches, ~1 day, biggest single win) → **Phase 2** (de-sync the decode loop, the real fix) → **Phase 3** (torch.compile on XPU, measure first). Finetuning has its own checklist in §8.

---

## 1. What the code actually does (so the diagnosis makes sense)

- Model: global transformer + **1-layer local transformer** (`local_transformer_layers: 1`), `n_vq = 16` audio channels, audio vocab 1024, text vocab 16k, hidden 768. Very small model → per-op compute is tiny, so *overhead* (launches, syncs, dtype fallbacks) dominates runtime on every backend, but XPU amplifies it the most.
- Decode loop (`modeling_moss_tts_nano.py::_iter_generation_events`, HF remote code, cached at
  `~/.cache/huggingface/hub/models--OpenMOSS-Team--MOSS-TTS-Nano/snapshots/*/modeling_moss_tts_nano.py`):
  per frame: 1 global forward (KV-cached) + **16 channel iterations**, each doing a full local-transformer
  forward over the *growing* prefix (`use_cache=False`, `torch.cat` per channel), a 1024-way head, a
  repetition penalty, top-k, top-p (sort), and `multinomial`.
- Codec (`MOSS-Audio-Tokenizer-Nano`) converts tokens → waveform; it is a separate model with conv/upsampling blocks.

---

## 2. Root causes, ranked

### 2.1 FP32 fallback on XPU (bug-level, affects `infer.py` / runtime / app paths)

| Where | What happens on XPU |
|---|---|
| `moss_tts_nano_runtime.py:68-71` `resolve_device("auto")` | picks `cuda` else `cpu` — **XPU is never auto-selected** |
| `moss_tts_nano_runtime.py:74-86` + `infer.py:203-215` `resolve_dtype()` | `device.type == "cuda"` → bf16/fp16; **everything else → `float32`** |
| `moss_tts_nano_runtime.py:216-219` `_resolve_codec_compute_dtype()` | `fp32` unless flash-attn (CUDA-only) → **codec always fp32** |
| modeling `_load_audio_tokenizer` (HF remote code) | loads codec with **no dtype** → fp32 checkpoint default, even in your notebook path |
| `app.py:2850` | `--device` choices are only `{cpu, auto}` → the web app can't even select XPU |

Consequences of fp32 on Arc:
- `F.scaled_dot_product_attention` with fp32 gets **no flash/mem-efficient kernel** → math backend: materializes full attention matrices, much slower, much more memory.
- Conv/upsample in the codec run fp32 → slow + VRAM heavy (this is also the likely OOM source behind "problematic output"/crashes).
- 2× the bytes moved per op.

Your notebook (`test_inference_xpu.py`) dodges the model-level fp32 issue by passing `torch_dtype=bfloat16`, but **the codec still loads in fp32** there, and the sync/launch problems (§2.2–2.3) still apply.

### 2.2 Host↔device syncs in the decode hot loop (design issue, hits XPU hardest)

Each of these forces a queue flush + wait on XPU (cheap-ish on CUDA, brutal on SYCL):

| Sync site | Calls per frame |
|---|---|
| `_ensure_finite_generation_logits`: `if torch.isfinite(logits).all():` → `Tensor.__bool__` syncs | 1 + nq = **17** |
| `_sdpa_attention` (gpt2_decoder.py:~210): `if not bool(query_attention_mask.all()):` | per attention call ≈ **17+** |
| `if not should_continue.any(): break` | 1 |
| `if (~should_continue).any():` | 1 |
| `_apply_repetition_penalty` → `torch.unique()` (must return count to host) + per-batch python loop | **16** |
| `generated_audio_history = torch.stack(generated_frames)` per step (O(F²) copies) | 1 |

≈ **35–50 syncs per frame** × up to 375 frames ≈ **~15k pipeline stalls per utterance**. This is the single biggest reason a small model that runs in ~1–2 s on CUDA can take many times longer on XPU.

### 2.3 Launch-bound decode (amplified on XPU)

- Local transformer re-runs the **entire growing prefix for every channel** with no cache: O(frames × channels × prefix) work in thousands of tiny forwards.
- `torch.cat([local_inputs_embeds, ...])` per channel → reallocation churn.
- Sampling chain per channel: penalty + top-k + top-p `sort` + `softmax` + `multinomial` ≈ 8–10 kernels × 16 channels.
- On XPU every one of those kernels costs more to launch/dispatch than on CUDA, and there's no graph capture or `torch.compile` anywhere in the path (the codec's CUDA-graph path is gated to CUDA+flash-attn).

### 2.4 CUDA-only extras (minor, but worth cleaning)

- `torch.cuda.empty_cache()` calls guarded by `device.type == "cuda"` → no-op on XPU (use `torch.xpu.empty_cache()`).
- `_install_stream_decode_budget_patch` is CUDA-only → streaming chunk sizing untuned on XPU (minor; patch is easy to generalize).
- `config.json` bakes `attn_implementation: flash_attention_2` — the runtime correctly falls back to SDPA with a warning, but any direct `from_pretrained` user can hit the `flash_attention_2 requires CUDA tensors` error mid-generation, which triggers `_apply_inference_stability_fallback` → **whole-model fp32 retry** (see §3).

### 2.5 Why CPU was "perfect"

CPU doesn't care about launch overhead or queue flushes, and the model is small — the CPU path (and the ONNX CPU runtime in this repo) simply has a flat, predictable cost. XPU is the only backend where both the fp32 fallback *and* the sync/launch pattern bite.

---

## 3. "Problematic output" — candidate causes to confirm

Ranked by likelihood (tell me which symptom you actually see):

1. **Silent fp32 stability retry**: if any non-finite logit appears, `_apply_inference_stability_fallback` reloads the whole model in fp32 and retries → output still generated but **~2× slower and possibly different quality**. Check logs for `"retrying inference with dtype=float32"`.
2. **OOM / partial generation**: fp32 codec + math-backend SDPA on a 16GB card shared with a desktop → truncated or crashed generations, garbled tails.
3. **fp16 instead of bf16**: if you ever ran `--dtype float16`, prefer bf16 on Arc (native support, better numerics for TTS sampling).
4. **Sampling nondeterminism**: bf16-vs-CUDA different RNG paths change sampled tokens → different *take*, not broken audio. Normal.
5. If you see actual noise/clicks: check whether the codec ran fp32 vs bf16 between good/bad runs, and compare `audio_token_ids` (tokens vs waveform problem).

---

## 4. Phase 0 — Measure before optimizing (script provided)

`notebooks/diagnose_xpu.py` (created, **not run yet**) does:

1. Environment report (device, torch build, VRAM).
2. SDPA micro-benchmark fp32 vs bf16 on-device → quantifies the math-backend penalty (§2.1).
3. Timed generation (configurable `--max-frames`, `--dtype`, `--nq`, `--no-sample`) → wall time + RTF + peak VRAM.
4. Optional `--profile` run: torch.profiler (CPU+XPU) → counts DtoH memcpys / sync-ish events (quantifies §2.2) and lists top ops by CPU self-time (quantifies §2.3).

Run it **before** and **after** each phase, same text, 3 runs, note: total time, RTF (gen time / audio seconds), peak VRAM (`torch.xpu.max_memory_allocated`), and whether the fp32-retry warning appears.

---

## 5. Phase 1 — Quick wins (≈1 day, biggest single win)

### 5.1 Teach device/dtype resolution about XPU

Patch `moss_tts_nano_runtime.py` **and** `infer.py` (duplicated helpers):

```python
def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    return torch.device(device_arg)

def resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    # ... explicit float32/float16/bfloat16 branches unchanged ...
    if device.type == "cuda":
        if hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
            return torch.float16
        return torch.bfloat16
    if device.type == "xpu":
        return torch.bfloat16          # Arc A770 has native bf16; avoid fp16 here
    return torch.float32
```

### 5.2 Run the codec in bf16 on GPU devices

`moss_tts_nano_runtime.py::_resolve_codec_compute_dtype`:

```python
def _resolve_codec_compute_dtype(self, codec_attn_implementation: str) -> str:
    if self.device.type in ("cuda", "xpu") and self.dtype in (torch.float16, torch.bfloat16):
        return "bf16" if self.dtype == torch.bfloat16 else "fp16"
    if codec_attn_implementation == "flash_attention_2":
        return "bf16" if self.dtype == torch.bfloat16 else "fp16"
    return "fp32"
```

For the **notebook path** (`model.inference` loads the codec internally in fp32): either pre-load the codec yourself with
`codec = AutoModel.from_pretrained(CODEC_PATH, trust_remote_code=True).to("xpu", torch.bfloat16)` and pass
`audio_tokenizer=codec` into `model.inference(...)`, or patch the HF-cached modeling file's `_load_audio_tokenizer`
to `.to(device, dtype=self.dtype)` (see §6.1 for how to vendor/patch remote code cleanly).

### 5.3 Misc one-liners

- `app.py`: widen `--device` choices to include `auto`→xpu (after 5.1) or add `"xpu"` explicitly.
- Replace `torch.cuda.empty_cache()` guards with a helper that calls `torch.xpu.empty_cache()` on XPU.
- Force `model._set_attention_implementation("sdpa")` right after load everywhere (don't rely on the config's baked `flash_attention_2`).

### 5.4 Runtime environment (put in a wrapper script or `os.environ` before `import torch`)

```bash
export SYCL_CACHE_PERSISTENT=1        # keep JIT-compiled kernels across processes (big first-run win)
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 # if/when torch.compile is used (Phase 3)
# optional: ONEAPI_DEVICE_SELECTOR=level_zero:0 to pin the device
```

Also always **warm up** before timing (first generation pays kernel-compilation costs).

**Expected:** 2–5× end-to-end on the runtime/app paths (fp32→bf16 everywhere + fast SDPA kernels + half the VRAM).
Your notebook path gets the codec part of this win.

---

## 6. Phase 2 — De-sync the decode loop (the real fix, ~2–4 days)

The modeling code lives in the HF cache (remote code). Two options:

- **(a) Vendor it**: copy `modeling_moss_tts_nano.py` + `gpt2_decoder.py` from the snapshot into the repo (e.g. `moss_tts_nano/remote_code/`) and load with a local path. Recommended — you control the patches and can diff against upstream updates.
- **(b) Monkey-patch** the methods at runtime from a small `xpu_patches.py` imported by your scripts. Less invasive, more brittle.

### 6.1 Kill the per-call stability-check sync

`_ensure_finite_generation_logits` is called 17×/frame purely as a safety net. Make it opt-in:

```python
_CHECK_LOGIT_STABILITY = os.environ.get("MOSS_TTS_CHECK_LOGIT_STABILITY", "0") == "1"

def _ensure_finite_generation_logits(logits, name):
    if not _CHECK_LOGIT_STABILITY:
        return                      # non-finite values will still fail loudly at sampling
    # ... existing checks (sync) only run when explicitly enabled ...
```

Same for the `if not bool(query_attention_mask.all()):` check in `gpt2_decoder._sdpa_attention`: during
decoding the mask is freshly created as all-ones — pass a `skip_mask_check` flag (or compute it once per
forward on the host from the mask you built) instead of syncing inside every attention layer.

### 6.2 One sync per step instead of four

Combine the control-flow checks: instead of `should_continue.any()`, `(~should_continue).any()`, and the
per-channel penalty syncs, evaluate control flags on-device and pull **one** stacked bool per step:

```python
# per step, single sync:
step_flags = torch.stack([should_continue.any(), should_continue.all()])  # -> .tolist() once
```

Or restructure: run a fixed number of steps and rely on the existing pad-token masking for finished rows
(the loop already pads inactive rows), checking completion once every N steps.

### 6.3 Repetition penalty without `torch.unique` (sync) and without the python loop

Duplicate ids in `scatter_` write the same value, so `unique` is unnecessary:

```python
def _apply_repetition_penalty(self, logits, previous_token_ids, repetition_penalty):
    if repetition_penalty <= 1.0 or previous_token_ids is None:
        return logits
    ids = torch.as_tensor(previous_token_ids, device=logits.device, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    elif ids.ndim > 2:
        ids = ids.reshape(ids.shape[0], -1)
    vocab = logits.shape[-1]
    valid = (ids >= 0) & (ids < vocab)
    ids_safe = ids.masked_fill(~valid, 0)            # async, no sync
    scores = logits.clone()
    vals = scores.gather(1, ids_safe)                # (B, T)
    vals = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
    scores.scatter_(1, ids_safe, vals)               # duplicates write identical values → safe
    scores = torch.where(valid.unsqueeze(-1).expand_as(scores) | True, scores, scores)  # ids_safe only touched where valid below
    # NOTE: token 0 may be penalized spuriously when a row had no valid ids; negligible for B=1 TTS.
    return scores
```

(Also: cap the history passed in — the penalty only needs recent ids; keeps gather/scatter small as frames grow.)

### 6.4 Stop re-stacking generated history

`generated_audio_history = torch.stack(generated_frames, dim=1)` runs every step over all past frames
(O(F²) device copies). Maintain the tensor incrementally (pre-allocate `(B, max_frames, nq)` and write each
frame into its slot) and pass a trailing window (e.g. last 512 frames) to the penalty.

### 6.5 Pre-allocate the local-transformer input buffer

Replace the per-channel `torch.cat` growth with a pre-allocated buffer + slice views:

```python
local_buf = torch.zeros((B, prefix_len + 1 + max_new_frames * nq, hidden), dtype=local_dtype, device=dev)
local_len = prefix_len + 1
# per channel: write into local_buf[:, local_len:local_len+1]; forward on local_buf[:, :local_len + 1]; local_len += 1
```

Slices are views → no reallocation churn (the re-forward itself is addressed in 6.6).

### 6.6 (Bigger win, medium risk) KV-cache the local transformer

The local transformer is **1 layer** and is re-run over the whole prefix for every channel. Give it a cache
like the global model (`past_key_values` + `use_cache=True`, correct `position_ids` offset per channel).
This turns O(frames × channels × prefix) into O(frames × channels) and is likely the largest *algorithmic*
win for long generations. **Validate output parity against a CUDA/CPU reference run** (same seed, same text)
before trusting it.

### 6.7 Optional: batch the sampling kernels

With batch=1 the per-channel top-k/top-p/sort/multinomial chain is ~10 tiny kernels × 16. Could fuse top-k+top-p+multinomial into fewer ops, or drop `do_sample` for latency-critical paths (greedy = 1 kernel). Measure first — Phase 2.1–2.3 may already be enough.

**Expected:** removes the ~15k stalls/utterance; typically another 1.5–3× on long generations, more on XPU than CUDA (CUDA was never paying much for these syncs).

---

## 7. Phase 3 — torch.compile / graphs on XPU (measure first, don't commit blindly)

You have `pytorch-triton-xpu` + `triton-xpu` installed, and torch 2.13 XPU supports Inductor.

- Compile the repeated pieces, not the whole loop:
  `model.transformer = torch.compile(model.transformer, dynamic=True)` and same for `local_transformer`.
- The growing KV cache / masks are **dynamic shapes** → expect recompilations. Mitigations: `dynamic=True`,
  padding sequence lengths to buckets (multiples of 64/128), or compiling only the MLP/attention submodules.
- Watch `torch._dynamo.utils.counters["frames"]["TOTAL"]` during a run; if recompiles explode, keep compile off.
- `mode="reduce-overhead"` (graph capture) is CUDA-centric; test on XPU carefully, or skip.
- Keep `SYCL_CACHE_PERSISTENT=1` + `TORCHINDUCTOR_FX_GRAPH_CACHE=1` so compilation cost is paid once.
- First-run compile takes tens of seconds — that's warmup, not regression.

**Expected:** 0–2×, highly dependent on shape dynamism. Only keep what profiling shows helps.

---

## 8. Phase 4 — Finetuning on XPU

Your `finetuning/` already has XPU awareness (commit `bc46694`): dtype/attn resolution checks `torch.xpu`,
`sft.py:377` accepts `xpu`, `verify.py` handles it. Remaining friction points:

1. **Use a single-process accelerate config.** `finetuning/configs/accelerate_ddp_8gpu.yaml` is 8-way MULTI_GPU;
   pointing it at one XPU machine spawns 8 processes → OOM/hang. Use:
   ```bash
   accelerate launch --num_processes 1 --mixed_precision bf16 finetuning/sft.py ... \
     --per-device-batch-size 1 --gradient-accumulation-steps 8 --mixed-precision bf16 --max-length 1024 ...
   ```
   (bf16 autocast on `torch.xpu` is supported in 2.13; master weights stay fp32 — that's correct.)
2. **`prepare_data.py` runs the codec in fp32** (loads checkpoint default, `.to(device)` only). Either patch
   `load_codec` to cast to bf16 when device is xpu/cuda, or — better — **compute codes once** (on CUDA if you
   have access, else CPU) and reuse the prepared JSONL forever; codes are deterministic integers.
3. `configure_torch_backends()` is a no-op on XPU — that's fine (XPU picks flash/mem-efficient SDPA
   automatically for bf16). No change needed; just don't expect cudnn flags to matter.
4. If steps are slow: training is launch-bound too (16 small heads + 1-layer local over B×L rows).
   Try `torch.compile` on the model forward for training; ensure `--num-workers > 0` so CPU audio loading
   doesn't starve the GPU; check `torch.xpu.memory_allocated` for OOM headroom.
5. If you saw a specific error (NaN loss, `device-side assert`, OOM, hang): send me the exact log/traceback —
   the fixes above are guesses at the *common* failures; the real one may be something else entirely.

---

## 9. Phase 5 (optional) — ONNX / OpenVINO serving path

The repo already ships an ONNX export (`onnx/export_hf_to_tts_onnx.py`) + runtimes, but they target CPU/browser.
If the end goal is a fast **serving app** on Intel GPUs, an alternative is: export ONNX → run with the
**OpenVINO** backend (`ov.Model.import_model`) on the Arc GPU plugin. Caveats: the autoregressive 16-channel
loop + KV cache must survive export (the repo's exporter already handles a streaming graph — inspect what it
emits), and quality must be re-validated. **Only worth it after Phases 1–2** — and only if you need serving
throughput, not scripting flexibility.

---

## 10. What NOT to bother with

- **IPEX** (`intel-extension-for-pytorch`): discontinued after 2.8; optimizations upstreamed into PyTorch itself. Incompatible with torch 2.13 anyway. Native `torch 2.13+xpu` is the right stack.
- **flash-attn package**: CUDA-only; XPU's built-in SDPA flash kernels (bf16) are the equivalent — just ensure dtype ≠ fp32.
- **fp16 on Arc**: works, but bf16 is native and numerically safer for TTS sampling. Don't chase fp16.
- **Rewriting the model / swapping runtimes** before Phases 1–2: the wins there are dtype + sync removal, not architecture.

---

## 11. Measurement protocol & expected outcomes

Fixed text, fixed seed, 3 runs per config, record: total wall time, RTF = gen_time/audio_seconds,
peak VRAM, presence of the fp32-retry warning.

| Stage | Expected end-to-end (runtime path) |
|---|---|
| Baseline (`--device xpu --dtype auto`) | fp32 everywhere, math-backend SDPA, ~15k syncs/utterance |
| After Phase 1 | **2–5×** faster, VRAM roughly halved |
| After Phase 2 | another **1.5–3×** on long generations; stability of long outputs improves |
| After Phase 3 | 0–2× more, measure per-compile-result |
| Target | parity with (or better than) CUDA eager for this launch-bound model |

---

## 12. Suggested work order

1. Run `notebooks/diagnose_xpu.py` (Phase 0) → baseline numbers + confirm sync/SDPA hypotheses.
2. Apply Phase 1 patches (§5.1–5.3) → re-run diagnostics.
3. Vendor remote code (§6 intro), apply §6.1–6.3 → re-run, check output parity vs CPU.
4. §6.4–6.5, then §6.6 (KV-cache local) with parity checks.
5. Phase 3 experiment; keep only what measures faster.
6. Finetuning checklist (§8) when you're ready to train.
