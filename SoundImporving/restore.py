#!/usr/bin/env python3
"""Gramophone audio restoration pipeline (mild + medium presets)."""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import noisereduce as nr
import numpy as np
import soundfile as sf
from scipy import signal


PRESETS = {
    "mild": {
        "prop_decrease": 0.45,
        "highpass_hz": 45.0,
        "highshelf_hz": 8500.0,
        "highshelf_db": -2.0,
        "declick_sigma": 9.0,
    },
    "medium": {
        "prop_decrease": 0.70,
        "highpass_hz": 55.0,
        "highshelf_hz": 8000.0,
        "highshelf_db": -3.5,
        "declick_sigma": 8.0,
    },
}


def decode_to_wav(input_mp3: Path, wav_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_mp3),
        "-acodec",
        "pcm_f32le",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True)


def encode_to_mp3(wav_path: Path, source_mp3: Path, output_mp3: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(wav_path),
        "-i",
        str(source_mp3),
        "-map",
        "0:a:0",
        "-map_metadata",
        "1",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "320k",
        str(output_mp3),
    ]
    subprocess.run(cmd, check=True)


def declick_channel(x: np.ndarray, sr: int, sigma_thresh: float = 8.5) -> tuple[np.ndarray, int]:
    """Remove short impulsive clicks/pops via local linear interpolation."""
    sos_hp = signal.butter(2, 2500.0, btype="highpass", fs=sr, output="sos")
    hp = np.abs(signal.sosfiltfilt(sos_hp, x))

    # Estimate local noise envelope with a ~15 ms moving average
    win = max(11, int(sr * 0.015) | 1)
    kernel = np.ones(win, dtype=np.float64) / win
    local_env = np.convolve(hp, kernel, mode="same") + 1e-6

    mask = hp > (sigma_thresh * local_env)
    if not np.any(mask):
        return x.copy(), 0

    out = x.copy()
    max_click_len = max(8, int(sr * 0.0006))  # <= 0.6 ms to protect musical transients
    pad = 2
    n = len(x)

    # Find contiguous True runs
    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    clicks_fixed = 0
    for s, e in zip(starts, ends):
        if (e - s) > max_click_len:
            continue
        left = max(0, s - pad)
        right = min(n - 1, e + pad)
        if right <= left + 1:
            continue
        out[left + 1 : right] = np.linspace(out[left], out[right], right - left - 1)
        clicks_fixed += 1

    return out, clicks_fixed


def extract_noise_clip(audio: np.ndarray, sr: int, target_sec: float = 1.5) -> np.ndarray:
    """Collect the quietest 100 ms frames as a stationary noise profile."""
    frame_len = int(sr * 0.1)
    num_frames = audio.shape[0] // frame_len
    if num_frames < 5:
        return audio[: min(len(audio), int(sr * target_sec))]

    trimmed = audio[: num_frames * frame_len].reshape(num_frames, frame_len, -1)
    rms = np.sqrt(np.mean(trimmed**2, axis=(1, 2)))
    k = max(3, min(num_frames // 10, int(target_sec / 0.1)))
    quiet_idx = np.argsort(rms)[:k]
    quiet_idx.sort()
    return trimmed[quiet_idx].reshape(-1, audio.shape[1])


def high_shelf_biquad(sr: int, freq_hz: float, gain_db: float, q: float = 0.707) -> tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook high-shelf biquad filter."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sr
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    sqrt_a_2_alpha = 2.0 * math.sqrt(a) * alpha

    b0 = a * ((a + 1) + (a - 1) * cos_w0 + sqrt_a_2_alpha)
    b1 = -2 * a * ((a - 1) + (a + 1) * cos_w0)
    b2 = a * ((a + 1) + (a - 1) * cos_w0 - sqrt_a_2_alpha)
    a0 = (a + 1) - (a - 1) * cos_w0 + sqrt_a_2_alpha
    a1 = 2 * ((a - 1) - (a + 1) * cos_w0)
    a2 = (a + 1) - (a - 1) * cos_w0 - sqrt_a_2_alpha

    return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])


def apply_eq(audio: np.ndarray, sr: int, highpass_hz: float, highshelf_hz: float, highshelf_db: float) -> np.ndarray:
    sos_hp = signal.butter(2, highpass_hz, btype="highpass", fs=sr, output="sos")
    out = signal.sosfiltfilt(sos_hp, audio, axis=0)
    b, a = high_shelf_biquad(sr, highshelf_hz, highshelf_db)
    out = signal.lfilter(b, a, out, axis=0)
    return out


def peak_normalize(audio: np.ndarray, target_dbfs: float = -1.0) -> np.ndarray:
    peak = np.max(np.abs(audio))
    if peak < 1e-9:
        return audio
    target_amp = 10.0 ** (target_dbfs / 20.0)
    return audio * (target_amp / peak)


def restore_preset(
    audio: np.ndarray,
    sr: int,
    preset_name: str,
    cfg: dict,
) -> tuple[np.ndarray, dict]:
    # 1. Light declick per channel
    declicked = np.empty_like(audio)
    total_clicks = 0
    for ch in range(audio.shape[1]):
        declicked[:, ch], n_clicks = declick_channel(audio[:, ch], sr, sigma_thresh=cfg["declick_sigma"])
        total_clicks += n_clicks

    # 2. Stationary spectral denoise using quietest frames
    noise_clip = extract_noise_clip(declicked, sr)
    denoised = nr.reduce_noise(
        y=declicked.T,
        sr=sr,
        y_noise=noise_clip.T,
        prop_decrease=cfg["prop_decrease"],
        stationary=True,
        n_fft=2048,
        freq_mask_smooth_hz=500,
        time_mask_smooth_ms=50,
    ).T

    # 3. Gentle EQ (rumble high-pass + high-shelf hiss taming)
    eqed = apply_eq(
        denoised,
        sr,
        highpass_hz=cfg["highpass_hz"],
        highshelf_hz=cfg["highshelf_hz"],
        highshelf_db=cfg["highshelf_db"],
    )

    # 4. Peak normalize to -1.0 dBFS
    normalized = peak_normalize(eqed, target_dbfs=-1.0)

    stats = {
        "preset": preset_name,
        "clicks_fixed": total_clicks,
        "rms_db": 20.0 * math.log10(float(np.sqrt(np.mean(normalized**2))) + 1e-12),
        "peak_db": 20.0 * math.log10(float(np.max(np.abs(normalized))) + 1e-12),
    }
    return normalized.astype(np.float32), stats


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Restore old gramophone MP3 recordings.")
    parser.add_argument(
        "--input",
        type=Path,
        default=base_dir / "input" / "9-hejaz-ii.mp3",
        help="Path to input MP3 file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=base_dir / "output",
        help="Directory for restored MP3 files",
    )
    args = parser.parse_args()

    input_mp3 = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_mp3.stem

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        decoded_wav = tmp_dir / "decoded.wav"
        print(f"Decoding {input_mp3.name}...")
        decode_to_wav(input_mp3, decoded_wav)

        audio, sr = sf.read(decoded_wav, dtype="float64", always_2d=True)
        orig_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(audio**2))) + 1e-12)
        orig_peak_db = 20.0 * math.log10(float(np.max(np.abs(audio))) + 1e-12)
        print(f"Loaded: {audio.shape[0] / sr:.2f}s, {sr} Hz, {audio.shape[1]} ch | RMS={orig_rms_db:.2f} dB, Peak={orig_peak_db:.2f} dB")

        for name, cfg in PRESETS.items():
            print(f"Processing preset: {name}...")
            restored, stats = restore_preset(audio, sr, name, cfg)
            out_wav = tmp_dir / f"{stem}_{name}.wav"
            out_mp3 = output_dir / f"{stem}_restored_{name}.mp3"
            sf.write(out_wav, restored, sr, subtype="FLOAT")
            encode_to_mp3(out_wav, input_mp3, out_mp3)
            print(
                f"Saved {out_mp3.name} | clicks_fixed={stats['clicks_fixed']}, "
                f"RMS={stats['rms_db']:.2f} dB, Peak={stats['peak_db']:.2f} dB"
            )


if __name__ == "__main__":
    main()
