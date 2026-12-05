"""Quick XPU inference test for MOSS-TTS-Nano.

Run this with:
  cd /home/fablevi/Documents/GitHub/mossttsnano/MOSS-TTS-Nano
  .venv/bin/python notebooks/test_inference_xpu.py
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
import numpy as np
import soundfile as sf
import torchaudio

# Patch torchaudio.save to use soundfile instead (avoid torchcodec CUDA dependency)
def patched_torchaudio_save(uri, waveform, sample_rate, *args, **kwargs):
    """Save audio using soundfile instead of torchaudio's torchcodec backend."""
    if isinstance(uri, Path):
        uri = str(uri)
    # waveform shape: (channels, samples)
    audio_np = waveform.cpu().numpy().T  # Transpose to (samples, channels)
    sf.write(uri, audio_np, int(sample_rate), subtype="FLOAT")
    print(f"  📝 Audio saved to {uri} (sample_rate={sample_rate}, frames={len(audio_np)})")

torchaudio.save = patched_torchaudio_save

# ---------------------------------------------------------------------------
# 0. Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = "OpenMOSS-Team/MOSS-TTS-Nano"   # HF repo id or local path
CODEC_PATH = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"  # HF repo id or local path
OUTPUT_WAV = Path("generated_audio/test_xpu_voice.wav")

TEXT = "Hello! This is a test of MOSS-TTS-Nano running on Intel Arc GPU. The voices sounds natural and clear."
DEVICE = "xpu"  # Force XPU; set to "cpu" to test CPU fallback
DTYPE = torch.bfloat16  # bfloat16 is preferred on Arc

# ---------------------------------------------------------------------------
# 1. Sanity check: does XPU actually work?
# ---------------------------------------------------------------------------
print("=" * 60)
print("🔍 Sanity check — XPU readiness")
print("=" * 60)
print(f"  torch.xpu.is_available(): {torch.xpu.is_available()}")
print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
if not torch.xpu.is_available() and not torch.cuda.is_available():
    raise RuntimeError("No GPU detected. Set --device xpu or install CUDA/XPU PyTorch.")
if torch.xpu.is_available():
    print(f"  GPU device: {torch.xpu.get_device_name(0)}")
print()

# ---------------------------------------------------------------------------
# 2. Load tokenizer + model
# ---------------------------------------------------------------------------
print("=" * 60)
print("📦 Loading model & tokenizer")
print("=" * 60)

# HuggingFace login token (if needed)
# from huggingface_hub import login
# login(token="YOUR_HF_TOKEN")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None and tokenizer.eos_token is not None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    torch_dtype=DTYPE,
    device_map=DEVICE,
)

# Set attention implementation to sdpa (not flash_attention_2 which requires CUDA)
if hasattr(model, "_set_attention_implementation"):
    model._set_attention_implementation("sdpa")

model.eval()
print(f"  ✅ Model loaded on {model.device}")
print(f"  ✅ dtype: {next(model.parameters()).dtype}")
print(f"  ✅ Attention: sdpa")
print()

# ---------------------------------------------------------------------------
# 3. Generate audio
# ---------------------------------------------------------------------------
print("=" * 60)
print("🗣️ Generating audio...")
print("=" * 60)
print(f"  Text: \"{TEXT}\"")
print(f"  Device: {DEVICE}")
print(f"  Dtype: {DTYPE}")
print()

# Use the model's inference method (continuation mode for plain TTS)
result = model.inference(
    text=TEXT,
    output_audio_path=str(OUTPUT_WAV),
    mode="continuation",  # Plain TTS mode (no reference audio needed)
    prompt_text=None,
    prompt_audio_path=None,
    device=DEVICE,
    nq=None,
    max_new_frames=375,
    voice_clone_max_text_tokens=75,
    do_sample=True,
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

# ---------------------------------------------------------------------------
# 4. Verify output
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("✅ Verification")
print("=" * 60)

print(f"  ✅ Saved to: {OUTPUT_WAV.resolve()}")
print(f"  ✅ Sample rate: {result['sample_rate']}")
print(f"  ✅ Audio frames: {result['audio_token_ids'].shape[0]}")
print(f"  ✅ Duration: {result['audio_token_ids'].shape[0] / result['sample_rate']:.2f}s")
print()
print("🎉 Done! Play it with:")
print(f"  $ aplay {OUTPUT_WAV}")
print(f"  $ ffplay {OUTPUT_WAV}")
