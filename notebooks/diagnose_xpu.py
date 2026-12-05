"""Diagnostics + micro-benchmarks for MOSS-TTS-Nano on Intel XPU.

Created as part of XPU_OPTIMIZATION_PLAN.md (Phase 0). Does NOT modify anything;
only loads models, runs short generations, and profiles.

Usage (from repo root, with GPU free):
  .venv/bin/python notebooks/diagnose_xpu.py                       # bf16 baseline run
  .venv/bin/python notebooks/diagnose_xpu.py --dtype float32       # reproduce the fp32 fallback path
  .venv/bin/python notebooks/diagnose_xpu.py --max-frames 64 --profile
  .venv/bin/python notebooks/diagnose_xpu.py --no-sample --nq 8    # isolate sampling overhead

Notes:
  * First run in a process pays SYCL kernel-compilation costs; the script does a
    warmup generation before the timed one (set SYCL_CACHE_PERSISTENT=1 to keep
    compiled kernels across processes).
  * Keep --max-frames small for profiling runs; long generations are for timing runs.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# --- runtime env that must be set before torch loads -------------------------
os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModel, AutoModelForCausalLM  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "notebooks" / "generated_audio"
MODEL_PATH = os.environ.get("MOSS_TTS_MODEL", "OpenMOSS-Team/MOSS-TTS-Nano")
CODEC_PATH = os.environ.get("MOSS_TTS_CODEC", "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano")
TEXT = (
    "Hello! This is a diagnostic run of MOSS-TTS-Nano on an Intel Arc GPU. "
    "The quick brown fox jumps over the lazy dog."
)


def hr(title: str) -> None:
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def env_report(device_str: str) -> None:
    hr("Environment")
    print(f"  torch            : {torch.__version__}")
    print(f"  device requested : {device_str}")
    print(f"  xpu available    : {torch.xpu.is_available()}")
    if torch.xpu.is_available():
        props = torch.xpu.get_device_properties(0)
        print(f"  GPU              : {props.name}")
        total = getattr(props, "total_memory", 0)
        print(f"  VRAM total       : {total / 1e9:.1f} GB")
    print(f"  cuda available   : {torch.cuda.is_available()}")
    print(f"  SYCL_CACHE_PERSISTENT={os.environ.get('SYCL_CACHE_PERSISTENT')}")


def sdpa_microbenchmark(device: torch.device) -> None:
    """Quantifies the fp32-vs-bf16 SDPA penalty (the math-backend fallback)."""
    hr("SDPA micro-benchmark (16 heads x 64 dim, seq=1024, causal)")
    B, H, L, D = 1, 16, 1024, 64
    for dtype in (torch.float32, torch.bfloat16):
        q = torch.randn(B, H, L, D, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        # warmup
        for _ in range(3):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if device.type == "xpu":
            torch.xpu.synchronize()
        t0 = time.perf_counter()
        reps = 10
        for _ in range(reps):
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if device.type == "xpu":
            torch.xpu.synchronize()
        ms = (time.perf_counter() - t0) / reps * 1e3
        print(f"  {str(dtype):16s}: {ms:8.3f} ms/call")
        del q, k, v
        if device.type == "xpu":
            torch.xpu.empty_cache()


def load_model(device_str: str, dtype: torch.dtype):
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model.to(device=device_str, dtype=dtype)
    if hasattr(model, "_set_attention_implementation"):
        model._set_attention_implementation("sdpa")
    model.eval()
    return model


def run_generation(model, device_str: str, dtype: torch.dtype, args) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = OUT_DIR / f"diag_{args.dtype}_{args.nq}_{time.strftime('%H%M%S')}.wav"

    # Pre-load codec in the target dtype when possible (runtime path would do this
    # via _resolve_codec_compute_dtype; direct model.inference() loads it fp32).
    codec = None
    if not args.codec_fp32:
        codec = AutoModel.from_pretrained(CODEC_PATH, trust_remote_code=True)
        codec.to(device=device_str, dtype=dtype)
        codec.eval()

    kwargs = dict(
        text=TEXT,
        output_audio_path=str(out_wav),
        mode="continuation",
        prompt_text=None,
        prompt_audio_path=None,
        device=device_str,
        nq=args.nq,
        max_new_frames=args.max_frames,
        do_sample=not args.no_sample,
        use_kv_cache=True,
        text_temperature=1.0,
        text_top_p=1.0,
        text_top_k=50,
        audio_temperature=0.8,
        audio_top_p=0.95,
        audio_top_k=25,
        audio_repetition_penalty=1.2,
        audio_tokenizer_type="moss-audio-tokenizer-nano",
        audio_tokenizer_pretrained_name_or_path=CODEC_PATH,
    )
    if codec is not None:
        kwargs["audio_tokenizer"] = codec

    t0 = time.perf_counter()
    result = model.inference(**kwargs)
    torch.xpu.synchronize() if device_str == "xpu" else torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    n_frames = result["audio_token_ids"].shape[1] if result["audio_token_ids"].ndim == 3 else result["audio_token_ids"].shape[0]
    sr = result["sample_rate"]
    audio_s = None
    try:
        import soundfile as sf
        info = sf.info(str(out_wav))
        audio_s = info.duration
    except Exception:
        pass

    peak = 0.0
    if device_str == "xpu":
        peak = torch.xpu.max_memory_allocated(0) / 1e9
    elif torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1e9

    return {
        "elapsed_s": elapsed,
        "frames": int(n_frames),
        "audio_s": audio_s,
        "rtf": (elapsed / audio_s) if audio_s else None,
        "peak_vram_gb": peak,
        "out_wav": str(out_wav),
    }


def timed_run(model, device_str, dtype, args, label: str) -> dict:
    hr(f"Timed generation [{label}]")
    print(f"  dtype={dtype} nq={args.nq} max_frames={args.max_frames} do_sample={not args.no_sample}")
    # warmup (short) — pays SYCL JIT costs outside the timed run
    warm_args = argparse.Namespace(**vars(args))
    warm_args.max_frames = min(8, args.max_frames)
    warm_args.nq = min(4, args.nq)
    run_generation(model, device_str, dtype, warm_args)
    if device_str == "xpu":
        torch.xpu.empty_cache()
    stats = run_generation(model, device_str, dtype, args)
    print(f"  elapsed      : {stats['elapsed_s']:.2f} s")
    print(f"  frames       : {stats['frames']}")
    if stats["audio_s"]:
        print(f"  audio        : {stats['audio_s']:.2f} s")
        print(f"  RTF          : {stats['rtf']:.3f}  (<1 = faster than realtime)")
    print(f"  peak VRAM    : {stats['peak_vram_gb']:.2f} GB")
    print(f"  output       : {stats['out_wav']}")
    return stats


def profiled_run(model, device_str, dtype, args) -> None:
    hr("Profiler run (torch.profiler, CPU+XPU)")
    args = argparse.Namespace(**vars(args))
    args.max_frames = min(args.max_frames, 24)
    args.nq = min(args.nq, 8)
    print(f"  profiling with max_frames={args.max_frames} nq={args.nq} (kept small on purpose)")

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device_str == "xpu":
        xpu_act = getattr(torch.profiler.ProfilerActivity, "XPU", None)
        if xpu_act is not None:
            activities.append(xpu_act)
    try:
        with torch.profiler.profile(activities=activities, record_shapes=False) as prof:
            run_generation(model, device_str, dtype, args)
        events = list(prof.key_averages())
        dtOH = [e for e in events if "Memcpy" in e.key or "memcpy" in e.key.lower()]
        syncs = [e for e in events if "synchronize" in e.key.lower() or "Synchronize" in e.key]
        print(f"  distinct event keys      : {len(events)}")
        print(f"  Memcpy event groups      : {len(dtOH)}  (DtoH copies ~ host syncs)")
        print(f"  Sync-named event groups  : {len(syncs)}")
        for e in dtOH[:6]:
            print(f"    memcpy: {e.key} x{e.count}")
        print("\n  Top 20 ops by CPU self-time:")
        for e in sorted(events, key=lambda x: x.self_cpu_time_total, reverse=True)[:20]:
            print(f"    {e.key[:58]:58s} cpu={e.self_cpu_time_total/1e3:9.1f} ms  n={e.count}")
    except Exception as exc:  # profiling backend may differ on XPU builds
        print(f"  profiling failed ({exc!r}); falling back to plain timing")
        timed_run(model, device_str, dtype, args, "profile-fallback")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="xpu", help="xpu | cpu | cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--max-frames", type=int, default=48)
    p.add_argument("--nq", type=int, default=16, help="audio channels (default 16 = config n_vq)")
    p.add_argument("--no-sample", action="store_true", help="greedy decoding (isolates sampling overhead)")
    p.add_argument("--codec-fp32", action="store_true", help="load codec in fp32 (reproduce runtime behavior)")
    p.add_argument("--profile", action="store_true", help="also run a torch.profiler pass")
    p.add_argument("--compare-fp32", action="store_true", help="run bf16 then fp32 back-to-back for A/B")
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "xpu" and not torch.xpu.is_available():
        sys.exit("XPU not available on this machine.")
    dtype = getattr(torch, args.dtype)

    env_report(args.device)
    sdpa_microbenchmark(device)

    hr("Loading model")
    t0 = time.perf_counter()
    model = load_model(args.device, dtype)
    print(f"  loaded in {time.perf_counter() - t0:.1f} s on {args.device} as {dtype}")
    param_dtype = next(model.parameters()).dtype
    print(f"  param dtype check: {param_dtype} (expected {dtype})")

    timed_run(model, args.device, dtype, args, label=args.dtype)

    if args.compare_fp32 and dtype != torch.float32:
        hr("A/B: reloading model in float32 (the '--dtype auto' XPU behavior)")
        del model
        if args.device == "xpu":
            torch.xpu.empty_cache()
        model_fp32 = load_model(args.device, torch.float32)
        timed_run(model_fp32, args.device, torch.float32, args, label="float32 A/B")

    if args.profile:
        profiled_run(model, args.device, dtype, args)

    hr("Done")
    print("Compare against: XPU_OPTIMIZATION_PLAN.md §11 (measurement protocol).")
    print("Send the printed numbers + any 'retrying inference with dtype=float32' warnings.")


if __name__ == "__main__":
    main()
