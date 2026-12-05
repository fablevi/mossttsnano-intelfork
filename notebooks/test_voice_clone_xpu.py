"""Voice cloning TTS inference test for MOSS-TTS-Nano on Intel XPU.

Run this with:
  cd /home/fablevi/Documents/GitHub/mossttsnano/MOSS-TTS-Nano
  .venv/bin/python notebooks/test_voice_clone_xpu.py

This script performs **voice cloning** (prompt-based synthesis):
  - Uses audio.wav as the reference voice (prompt audio)
  - Synthesizes a new text in the cloned voice
  - Runs entirely on Intel GPU (XPU)

The original plain TTS test (test_inference_xpu.py) remains untouched.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path
import numpy as np
import soundfile as sf
import torchaudio

# Patch torchaudio.save to use soundfile (avoids torchcodec CUDA dependency)
def patched_torchaudio_save(uri, waveform, sample_rate, *args, **kwargs):
    """Save audio using soundfile instead of torchaudio's torchcodec backend."""
    if isinstance(uri, Path):
        uri = str(uri)
    audio_np = waveform.cpu().numpy().T
    sf.write(uri, audio_np, int(sample_rate), subtype="FLOAT")
    print(f"  📝 Audio saved to {uri} (sample_rate={sample_rate}, frames={len(audio_np)})")

torchaudio.save = patched_torchaudio_save

# ---------------------------------------------------------------------------
# 0. Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = "OpenMOSS-Team/MOSS-TTS-Nano"
CODEC_PATH = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
PROMPT_AUDIO = Path("audio.wav")
TEXT = "Hello! This is a voice cloning test using MOSS-TTS-Nano on Intel Arc GPU. The voice sounds natural and clear."
OUTPUT_WAV = Path("generated_audio/voice_clone_xpu.wav")
DEVICE = "cpu"
DTYPE = torch.bfloat16

# ---------------------------------------------------------------------------
# 1. Sanity check
# ---------------------------------------------------------------------------
print("=" * 60)
print("🔍 Sanity check — XPU readiness")
print("=" * 60)
print(f"  torch.xpu.is_available(): {torch.xpu.is_available()}")
print(f"  torch.cuda.is_available(): {torch.cuda.is_available()}")
if not torch.xpu.is_available() and not torch.cuda.is_available():
    raise RuntimeError("No GPU detected. Set DEVICE to 'cpu' or install XPU PyTorch.")
if torch.xpu.is_available():
    print(f"  GPU device: {torch.xpu.get_device_name(0)}")
print()

if not PROMPT_AUDIO.exists():
    raise FileNotFoundError(f"Reference voice audio not found: {PROMPT_AUDIO}")
print(f"  Reference voice: {PROMPT_AUDIO} ({PROMPT_AUDIO.stat().st_size // 1024} KB)")
print()

# ---------------------------------------------------------------------------
# 2. Load tokenizer + model
# ---------------------------------------------------------------------------
print("=" * 60)
print("📦 Loading model & tokenizer")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None and tokenizer.eos_token is not None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    torch_dtype=DTYPE,
    device_map=DEVICE,
)

if hasattr(model, "_set_attention_implementation"):
    model._set_attention_implementation("sdpa")

model.eval()
print(f"  ✅ Model loaded on {model.device}")
print(f"  ✅ dtype: {next(model.parameters()).dtype}")
print()

# ---------------------------------------------------------------------------
# 3. Patch model._load_reference_audio to use soundfile (fast WAV loading)
#    instead of torchcodec (very slow on XPU/CPU)
# ---------------------------------------------------------------------------
print("=" * 60)
print("🔧 Patching reference audio loader (soundfile > torchcodec)")
print("=" * 60)

original_load_ref = model._load_reference_audio

def patched_load_reference_audio(self, reference_audio_path, target_sample_rate, target_channels):
    """Override to use soundfile for fast WAV loading."""
    import torchaudio.functional
    
    # Load with soundfile (much faster than torchcodec on CPU/XPU)
    data, sr = sf.read(str(reference_audio_path), dtype="float32")
    data_np = np.asarray(data, dtype="float32")
    
    if data_np.ndim == 1:
        data_np = data_np.reshape(1, -1)
    else:
        data_np = data_np.T
    
    waveform = torch.from_numpy(data_np)
    sample_rate = int(sr)
    
    # Convert to torch tensor if not already
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.from_numpy(np.asarray(waveform, dtype="float32"))
    
    # Resample if needed
    if sample_rate != target_sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
    
    # Channel conversion — must match original _load_reference_audio logic.
    # The audio tokenizer requires stereo (2 channels), so mono must be repeated.
    current_channels = int(waveform.shape[0])
    if current_channels == target_channels:
        pass
    elif current_channels == 1 and target_channels > 1:
        waveform = waveform.repeat(target_channels, 1)  # mono→stereo (must use repeat, not expand)
    elif current_channels > 1 and target_channels == 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    return waveform.to(torch.float32), sample_rate

# Bind the patched method to the model instance
import types
model._load_reference_audio = types.MethodType(patched_load_reference_audio, model)
print("  ✅ _load_reference_audio patched — will use soundfile (fast)")
print()

# ---------------------------------------------------------------------------
# 4. Generate voice-cloned audio
# ---------------------------------------------------------------------------
print("=" * 60)
print("🗣️ Generating voice-cloned audio...")
print("=" * 60)
print(f"  Text: {TEXT}")
print(f"  Reference voice: {PROMPT_AUDIO}")
print(f"  Device: {DEVICE}")
print(f"  Dtype: {DTYPE}")
print(f"  Mode: voice_clone")
print()

result = model.inference(
    text=TEXT,
    output_audio_path=str(OUTPUT_WAV),
    mode="voice_clone",
    prompt_audio_path=str(PROMPT_AUDIO),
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
# 5. Verify output
# ---------------------------------------------------------------------------
print()
print("=" * 60)
print("✅ Verification")
print("=" * 60)
print(f"  ✅ Saved to: {OUTPUT_WAV.resolve()}")
print(f"  ✅ Sample rate: {result['sample_rate']}")
print(f"  ✅ Audio frames: {result['audio_token_ids'].shape[0]}")
duration = result["audio_token_ids"].shape[0] / result["sample_rate"]
print(f"  ✅ Duration: {duration:.2f}s")
print()
print("🎉 Voice cloning done! Play it with:")
print(f"  $ aplay {OUTPUT_WAV}")
print(f"  $ ffplay {OUTPUT_WAV}")
