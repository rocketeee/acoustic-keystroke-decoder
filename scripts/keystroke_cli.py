# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "pillow>=10.0",
# ]
# ///
"""Portable Acoustic Keystroke Blind Decoding CLI.

Implements the 6-stage forensic acoustic keystroke decoding pipeline:
  1. forensics   - Audio decoding, channel/bandwidth/clipping audit, raw transient detection
  2. deconvolve  - Burst-ending release library, joint mid-burst release/bounce filtering,
                   Spacebar & punctuation isolation, IME timing diagnostics, waveform PNG
  3. cluster     - Pure-blind RAW 20-20k Hz [-2,+16ms] NO-WIN clustering & top-K neighbors
  4. triangulate - QWERTY spatial heatmaps, release cross-checks, optional Stage-2 calibration
  5. verify      - Strict cross-block / LOO Top-1/Top-3, within-block permutation Z-score test,
                   optional trap hypothesis differential audit, annotated waveform PNG

All subcommands write structured JSON (and optional PNG) to files rather than flooding stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

QWERTY_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
ALL_LETTERS = list("abcdefghijklmnopqrstuvwxyz")


# ---------------------------------------------------------------------------
# Core Audio & DSP Utilities
# ---------------------------------------------------------------------------

def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(data: Any, output_path: Path) -> None:
    try:
        ensure_parent(output_path)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Success! Written to: {output_path}")
    except (OSError, TypeError) as exc:
        print(f"Error writing JSON to {output_path}: {exc}", file=sys.stderr)
        sys.exit(1)


def decode_to_wav(input_path: Path, wav_out: Path) -> None:
    """Decode any audio file to 44.1 kHz 16-bit PCM WAV (preserving stereo if present)."""
    if not input_path.exists():
        print(f"Error: Input audio not found: {input_path}", file=sys.stderr)
        sys.exit(1)
    ensure_parent(wav_out)
    if input_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(input_path), "rb") as w:
                if w.getframerate() == 44100 and w.getsampwidth() == 2:
                    if input_path.resolve() != wav_out.resolve():
                        shutil.copy2(input_path, wav_out)
                    return
        except wave.Error:
            pass
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print(
            "Error: ffmpeg is required on PATH to decode non-44.1kHz/non-WAV audio. "
            "Install ffmpeg or supply a 44.1 kHz 16-bit PCM .wav file.",
            file=sys.stderr,
        )
        sys.exit(1)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-i", str(input_path),
        "-ar", "44100", "-sample_fmt", "s16",
        str(wav_out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error: ffmpeg failed ({res.returncode}): {res.stderr.strip()}", file=sys.stderr)
        sys.exit(1)


def load_wav_signals(wav_path: Path) -> dict[str, Any]:
    """Load WAV and compute DC-removed raw signal (20+ Hz) and HP onset anchor (250-8500 Hz)."""
    if not wav_path.exists():
        print(f"Error: WAV file not found: {wav_path}", file=sys.stderr)
        sys.exit(1)
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n_frames = w.getnframes()
        if sw != 2:
            print(f"Error: Expected 16-bit PCM WAV, got sampwidth={sw}.", file=sys.stderr)
            sys.exit(1)
        raw = np.frombuffer(w.readframes(n_frames), dtype=np.int16).astype(np.float64) / 32768.0
    if ch > 1:
        mat = raw.reshape(-1, ch)
        max_lr_diff = float(np.max(np.abs(mat[:, 0] - mat[:, 1])))
        x = mat[:, 0].copy()
    else:
        max_lr_diff = 0.0
        x = raw.copy()
    n = len(x)
    if n < sr // 2:
        print("Error: Audio is shorter than 0.5 seconds.", file=sys.stderr)
        sys.exit(1)
    xf = np.fft.rfft(x)
    fr = np.fft.rfftfreq(n, 1.0 / sr)
    x_raw = np.fft.irfft(np.where(fr >= 20.0, xf, 0.0), n=n)
    x_hp = np.fft.irfft(np.where((fr >= 250.0) & (fr <= 8500.0), xf, 0.0), n=n)
    return {
        "sr": sr,
        "ch": ch,
        "n": n,
        "duration_s": n / sr,
        "max_lr_diff": max_lr_diff,
        "x": x,
        "x_raw": x_raw,
        "x_hp": x_hp,
    }


def make_mel_fb(nfft: int, sr: int, n_mels: int = 48, fmin: float = 150.0, fmax: float = 7600.0) -> np.ndarray:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    hz = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.floor((nfft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1), dtype=np.float64)
    for i in range(1, n_mels + 1):
        l, c, r = int(bins[i - 1]), int(bins[i]), int(bins[i + 1])
        if c > l:
            fb[i - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[i - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


def extract_raw_segment(
    x_raw: np.ndarray,
    x_hp: np.ndarray,
    sr: int,
    t_sec: float,
    pre_ms: float = 2.0,
    post_ms: float = 16.0,
) -> tuple[np.ndarray, int]:
    """Extract unwindowed RAW 20-20k Hz [-2,+16ms] segment aligned on HP peak."""
    n = len(x_raw)
    c = int(round(t_sec * sr))
    r0 = max(0, c - int(0.003 * sr))
    r1 = min(n, c + int(0.003 * sr))
    sp = r0 + int(np.argmax(np.abs(x_hp[r0:r1]))) if r1 > r0 else max(0, min(n - 1, c))
    pre = int(round(pre_ms * 1e-3 * sr))
    post = int(round(post_ms * 1e-3 * sr))
    seg_len = pre + post
    a = sp - pre
    b = sp + post
    s = np.zeros(seg_len, dtype=np.float64)
    sa = max(0, a)
    sb = min(n, b)
    if sb > sa:
        s[sa - a : sb - a] = x_raw[sa:sb]
    s -= np.mean(s)
    norm = float(np.linalg.norm(s))
    if norm > 1e-12:
        s /= norm
    return s, sp


def extract_mel_vec(
    x: np.ndarray,
    sp: int,
    sr: int,
    fb: np.ndarray,
    nfft: int = 4096,
    pre_ms: float = 2.5,
    post_ms: float = 15.0,
) -> np.ndarray:
    a = max(0, sp - int(round(pre_ms * 1e-3 * sr)))
    b = min(len(x), sp + int(round(post_ms * 1e-3 * sr)))
    seg = x[a:b]
    if len(seg) < 16:
        return np.zeros(fb.shape[0], dtype=np.float64)
    p = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=nfft)) ** 2
    lm = np.log(fb @ p + 1e-12)
    lm -= np.mean(lm)
    return lm


def compute_xcorr_matrix(W_a: np.ndarray, W_b: np.ndarray, sr: int, lag_ms: float = 2.5) -> np.ndarray:
    """Compute signed max-lag FFT cross-correlation matrix between W_a and W_b."""
    n_xc = 2048
    ml = int(round(lag_ms * 1e-3 * sr))
    Fa = np.fft.rfft(W_a, n=n_xc, axis=1)
    Fb = np.fft.rfft(W_b, n=n_xc, axis=1)
    C = np.zeros((len(W_a), len(W_b)), dtype=np.float64)
    for i in range(len(W_a)):
        cc = np.fft.irfft(Fa[i : i + 1] * np.conj(Fb), n=n_xc, axis=1)
        C[i] = np.max(np.concatenate([cc[:, -ml:], cc[:, : ml + 1]], axis=1), axis=1)
    return C


def zscore_cmvn(M: np.ndarray) -> np.ndarray:
    mu = np.mean(M, axis=0)
    sd = np.std(M, axis=0) + 1e-9
    Mc = (M - mu) / sd
    norms = np.linalg.norm(Mc, axis=1, keepdims=True) + 1e-9
    return Mc / norms


# ---------------------------------------------------------------------------
# Subcommand 1: forensics
# ---------------------------------------------------------------------------

def cmd_forensics(args: argparse.Namespace) -> None:
    inp = Path(args.input)
    wav_out = Path(args.wav_out)
    decode_to_wav(inp, wav_out)
    sig = load_wav_signals(wav_out)
    sr = sig["sr"]
    x, x_raw, x_hp = sig["x"], sig["x_raw"], sig["x_hp"]
    n = sig["n"]

    # Clipping & global spectral bands
    clipped = int(np.sum(np.abs(x) >= 0.999))
    clip_pct = 100.0 * clipped / n
    xf_mag2 = np.abs(np.fft.rfft(x)) ** 2
    fr = np.fft.rfftfreq(n, 1.0 / sr)
    bands = [
        ("0.02-1k", 20, 1000),
        ("1k-4k", 1000, 4000),
        ("4k-7.5k", 4000, 7500),
        ("7.5k-8k", 7500, 8000),
        ("8k-8.5k", 8000, 8500),
        ("8.5k-12k", 8500, 12000),
        ("12k-20k", 12000, 20000),
    ]
    ref_e = float(np.mean(xf_mag2[(fr >= 250) & (fr <= 4000)]) + 1e-18)
    band_db = {}
    for bname, f0, f1 in bands:
        mask = (fr >= f0) & (fr < f1)
        e = float(np.mean(xf_mag2[mask]) + 1e-18) if np.any(mask) else 1e-18
        band_db[bname] = round(10.0 * math.log10(e / ref_e), 2)

    # Noise floor estimation (10th percentile of 20ms HP RMS frames)
    win = int(0.020 * sr)
    n_frames_rms = n // win
    rms_frames = np.sqrt(np.mean(x_hp[: n_frames_rms * win].reshape(n_frames_rms, win) ** 2, axis=1) + 1e-15)
    noise_rms = float(np.percentile(rms_frames, 15))
    noise_db = round(20.0 * math.log10(noise_rms + 1e-12), 2)

    # Transient extraction via 2ms RMS envelope on x_hp with 18ms refractory window
    t_start = max(0.0, args.start if args.start is not None else 0.0)
    t_end = min(sig["duration_s"], args.end if args.end is not None else sig["duration_s"])
    i0, i1 = int(t_start * sr), int(t_end * sr)

    env_w = max(1, int(0.002 * sr))
    sq = x_hp[i0:i1] ** 2
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    env = np.sqrt((cs[env_w:] - cs[:-env_w]) / env_w + 1e-15)

    # Greedy peak picking on |x_hp| with 18ms refractory period
    abs_hp = np.abs(x_hp[i0:i1]).copy()
    refractory = int(0.018 * sr)
    min_pk = float(args.min_pk)
    peaks: list[int] = []
    while True:
        idx = int(np.argmax(abs_hp))
        val = float(abs_hp[idx])
        if val < min_pk:
            break
        peaks.append(i0 + idx)
        lo = max(0, idx - refractory)
        hi = min(len(abs_hp), idx + refractory + 1)
        abs_hp[lo:hi] = 0.0
    peaks.sort()

    events = []
    nfft_ev = 2048
    fr_ev = np.fft.rfftfreq(nfft_ev, 1.0 / sr)
    for k, sp in enumerate(peaks):
        t_pk = sp / sr
        pk = float(np.abs(x_hp[sp]))
        a = max(0, sp - int(0.002 * sr))
        b = min(n, sp + int(0.018 * sr))
        seg_hp = x_hp[a:b]
        ev_rms = float(np.sqrt(np.mean(seg_hp ** 2) + 1e-15))
        hp_db = round(20.0 * math.log10(ev_rms / (noise_rms + 1e-12)), 2)

        # Low-frequency energy ratio (150-550 Hz) on raw signal (Spacebar release detector)
        ar = max(0, sp - int(0.003 * sr))
        br = min(n, sp + int(0.025 * sr))
        seg_raw = x_raw[ar:br]
        P = np.abs(np.fft.rfft(seg_raw * np.hanning(len(seg_raw)), n=nfft_ev)) ** 2
        e_tot = float(np.sum(P[(fr_ev >= 120) & (fr_ev <= 7500)]) + 1e-18)
        e_lo = float(np.sum(P[(fr_ev >= 150) & (fr_ev <= 550)]))
        r_lo = round(e_lo / e_tot, 4)
        mask_f = (fr_ev >= 150) & (fr_ev <= 7500)
        f_dom = float(fr_ev[mask_f][int(np.argmax(P[mask_f]))])

        dt_prev_ms = round((t_pk - peaks[k - 1] / sr) * 1000.0, 1) if k > 0 else 9999.0
        events.append({
            "idx": k,
            "t_pk": round(t_pk, 4),
            "sp": int(sp),
            "pk": round(pk, 4),
            "hp_db": hp_db,
            "r_lo": r_lo,
            "f_dom": round(f_dom, 1),
            "dt_prev_ms": dt_prev_ms,
        })

    warnings: list[str] = []
    if clip_pct > 5.0:
        warnings.append(f"High clipping rate ({clip_pct:.2f}% samples clipped); waveform correlation may degrade.")
    if noise_db > -25.0:
        warnings.append(f"Elevated HP noise floor ({noise_db} dB); soft keystrokes may be buried.")
    if len(events) < 10:
        warnings.append(f"Only {len(events)} raw transients detected above min_pk={min_pk}.")
    if band_db["7.5k-8k"] - band_db["8k-8.5k"] > 12.0:
        warnings.append("Detected sharp ~8 kHz brickwall cutoff (typical mobile/voice-note codec); keep HP anchor <=8500 Hz.")

    out = {
        "input_file": str(inp),
        "wav_file": str(wav_out),
        "audio_meta": {
            "sample_rate": sr,
            "channels": sig["ch"],
            "duration_s": round(sig["duration_s"], 4),
            "max_lr_diff": round(sig["max_lr_diff"], 6),
            "is_dual_mono": bool(sig["ch"] == 1 or sig["max_lr_diff"] < 1e-6),
            "clipped_samples": clipped,
            "clipped_pct": round(clip_pct, 4),
            "hp_noise_floor_db": noise_db,
            "spectrum_rel_db": band_db,
        },
        "warnings": warnings,
        "min_pk": min_pk,
        "event_count": len(events),
        "events": events,
    }
    write_json(out, Path(args.output))


# ---------------------------------------------------------------------------
# Subcommand 2: deconvolve
# ---------------------------------------------------------------------------

def cmd_deconvolve(args: argparse.Namespace) -> None:
    sig = load_wav_signals(Path(args.wav))
    sr, x, x_raw, x_hp = sig["sr"], sig["x"], sig["x_raw"], sig["x_hp"]
    with open(args.events, "r", encoding="utf-8-sig") as f:
        ev_doc = json.load(f)
    raw_events = ev_doc["events"] if isinstance(ev_doc, dict) else ev_doc

    t_lo = args.start if args.start is not None else 0.0
    t_hi = args.end if args.end is not None else sig["duration_s"]
    evs = [dict(e) for e in raw_events if t_lo <= e["t_pk"] <= t_hi]
    K = len(evs)
    if K == 0:
        print("Error: No events found in specified time window.", file=sys.stderr)
        sys.exit(1)

    # Extract RAW segments for joint release-waveform verification
    W = np.array([extract_raw_segment(x_raw, x_hp, sr, e["t_pk"])[0] for e in evs])
    S = compute_xcorr_matrix(W, W, sr, lag_ms=2.5)

    # Pass 1: Noise & mechanical bounce (<36ms soft peak, or <52ms quiet switch ringing)
    for e in evs:
        e["role"] = "UNKNOWN"
        if e["pk"] < 0.075 and e["hp_db"] < 21.0:
            e["role"] = "NOISE"

    for i in range(1, K):
        if evs[i]["role"] == "NOISE":
            continue
        j = i - 1
        while j >= 0 and evs[j]["role"] in ("NOISE", "BOUNCE"):
            j -= 1
        if j >= 0:
            dt = (evs[i]["t_pk"] - evs[j]["t_pk"]) * 1000.0
            ratio = evs[i]["pk"] / (evs[j]["pk"] + 1e-9)
            if (dt <= 36.0 and ratio < 0.38) or (dt <= 52.0 and ratio < 0.27 and evs[i]["pk"] < 0.16):
                evs[i]["role"] = "BOUNCE"
                evs[i]["parent_idx"] = j

    # Pass 2: Unambiguous burst-ending release library
    unamb_rels: list[tuple[int, int]] = []
    cand_indices = [i for i, e in enumerate(evs) if e["role"] == "UNKNOWN"]
    for pos, i in enumerate(cand_indices):
        dt_next = (evs[cand_indices[pos + 1]]["t_pk"] - evs[i]["t_pk"]) * 1000.0 if pos + 1 < len(cand_indices) else 9999.0
        if dt_next >= 145.0 and evs[i]["pk"] >= 0.07:
            for prev_pos in range(pos - 1, -1, -1):
                j = cand_indices[prev_pos]
                dt_p = (evs[i]["t_pk"] - evs[j]["t_pk"]) * 1000.0
                if dt_p > 125.0:
                    break
                if 52.0 <= dt_p <= 122.0 and evs[j]["pk"] > evs[i]["pk"] * 1.25:
                    unamb_rels.append((i, j))
                    break

    # Unambiguous loud/burst-start press reference set
    unamb_press = set()
    for pos, i in enumerate(cand_indices):
        dt_p = (evs[i]["t_pk"] - evs[cand_indices[pos - 1]]["t_pk"]) * 1000.0 if pos > 0 else 9999.0
        if evs[i]["pk"] >= 0.50 or (dt_p >= 145.0 and evs[i]["pk"] >= 0.20):
            unamb_press.add(i)
    unamb_rel_set = {ri for ri, _ in unamb_rels}

    # Pass 3: Joint heuristic + release-waveform deconvolution
    active_p: list[int] = []
    suspects: list[dict[str, Any]] = []

    for pos, i in enumerate(cand_indices):
        ev = evs[i]
        dt_next = (evs[cand_indices[pos + 1]]["t_pk"] - ev["t_pk"]) * 1000.0 if pos + 1 < len(cand_indices) else 9999.0

        # Active candidate parent presses within 45..135 ms
        matches = sorted(
            [
                (abs((ev["t_pk"] - evs[pi]["t_pk"]) * 1000.0 - 85.0), pi, (ev["t_pk"] - evs[pi]["t_pk"]) * 1000.0)
                for pi in active_p
                if 45.0 <= (ev["t_pk"] - evs[pi]["t_pk"]) * 1000.0 <= 135.0
            ]
        )

        # Check joint release-waveform proof against burst-ending release library
        best_joint_rel = (-1.0, -1.0, -1, -1, 0.0)  # (rR, parent_rP, ri, pi_local, dt_p)
        for _, pi_local, dt_p in matches:
            for ri, par_ref in unamb_rels:
                if abs(evs[ri]["t_pk"] - ev["t_pk"]) < 0.03:
                    continue
                rr = float(S[i, ri])
                rp = float(S[pi_local, par_ref])
                if rr + 0.35 * rp > best_joint_rel[0] + 0.35 * best_joint_rel[1]:
                    best_joint_rel = (rr, rp, ri, pi_local, dt_p)

        # Best match against unambiguous presses (excluding self & immediate neighbor)
        best_p_match = max(
            (float(S[i, u]) for u in unamb_press if abs(evs[u]["t_pk"] - ev["t_pk"]) > 0.03 and u not in unamb_rel_set),
            default=0.0,
        )

        # Check if event itself has a plausible downstream release 55-120ms later
        has_own_rel = False
        for nxt_i in cand_indices[pos + 1 :]:
            dtn = (evs[nxt_i]["t_pk"] - ev["t_pk"]) * 1000.0
            if dtn > 125.0:
                break
            if 55.0 <= dtn <= 120.0 and evs[nxt_i]["pk"] < ev["pk"] * 0.68 and evs[nxt_i]["pk"] < 0.38:
                mid_loud = any(
                    evs[m]["pk"] > ev["pk"] * 1.25
                    for m in cand_indices[pos + 1 :]
                    if ev["t_pk"] < evs[m]["t_pk"] < evs[nxt_i]["t_pk"] - 0.048
                )
                if not mid_loud:
                    has_own_rel = True
                    break

        is_rel = False
        chosen_p = None
        rel_reason = ""

        # Rule A: Unambiguous burst-end release
        if i in unamb_rel_set:
            for ri, par_ref in unamb_rels:
                if ri == i:
                    is_rel, chosen_p, rel_reason = True, par_ref, "burst_end_release"
                    break

        # Rule B: Joint release-waveform proof (catches loud mid-burst u/i/o/n releases & distorted-parent releases!)
        if not is_rel and matches:
            rr, rp, ri, pi_local, dt_p = best_joint_rel
            if rr >= 0.62 and rp >= 0.50 and ev["pk"] <= evs[pi_local]["pk"] * 1.05 and rr >= best_p_match - 0.04:
                is_rel, chosen_p, rel_reason = True, pi_local, f"joint_waveform(rR={rr:.2f},pR={rp:.2f})"
            elif rr >= 0.60 and rr >= best_p_match + 0.03 and ev["pk"] < 0.30 and not has_own_rel:
                is_rel, chosen_p, rel_reason = True, pi_local, f"rel_template_dom(rR={rr:.2f},pM={best_p_match:.2f})"

        # Rule C: Structural release heuristics
        if not is_rel and matches:
            for _, pi, dt_p in matches:
                p = evs[pi]
                ratio = ev["pk"] / (p["pk"] + 1e-9)
                if ev["r_lo"] >= 0.24 and ratio < 0.65 and 55.0 <= dt_p <= 122.0:
                    is_rel, chosen_p, rel_reason = True, pi, "lowfreq_space_release"
                    break
                if dt_next >= 145.0 and ratio < 0.72 and 45.0 <= dt_p <= 128.0:
                    is_rel, chosen_p, rel_reason = True, pi, "tail_release"
                    break
                if ev["pk"] < 0.42 and ratio < 0.65 and 55.0 <= dt_p <= 130.0 and not has_own_rel and best_p_match < 0.72:
                    is_rel, chosen_p, rel_reason = True, pi, "midburst_release"
                    break
                if ev["pk"] < 0.26 and ratio < 0.85 and 55.0 <= dt_p <= 130.0 and not has_own_rel and best_p_match < 0.68:
                    is_rel, chosen_p, rel_reason = True, pi, "soft_midburst_release"
                    break

        if is_rel and chosen_p is not None:
            ev["role"] = "RELEASE"
            ev["parent_idx"] = chosen_p
            ev["rel_reason"] = rel_reason
            if chosen_p in active_p:
                active_p.remove(chosen_p)
            # Flag borderline releases with moderate press match for visual audit
            if best_p_match >= 0.65 and rel_reason not in ("burst_end_release", "lowfreq_space_release"):
                suspects.append({
                    "t_pk": ev["t_pk"],
                    "classified_as": "RELEASE",
                    "reason": rel_reason,
                    "pk": ev["pk"],
                    "best_press_r": round(best_p_match, 3),
                    "best_joint_rel_r": round(best_joint_rel[0], 3),
                })
        else:
            ev["role"] = "PRESS"
            active_p.append(i)
            active_p = [pi for pi in active_p if (ev["t_pk"] - evs[pi]["t_pk"]) * 1000.0 <= 135.0]
            # Flag borderline presses that look somewhat release-like
            if matches and ev["pk"] < 0.36 and best_joint_rel[0] >= 0.56 and best_p_match < 0.70:
                suspects.append({
                    "t_pk": ev["t_pk"],
                    "classified_as": "PRESS",
                    "reason": "borderline_soft_press",
                    "pk": ev["pk"],
                    "best_press_r": round(best_p_match, 3),
                    "best_joint_rel_r": round(best_joint_rel[0], 3),
                })

    # Attach release index to each press
    rel_of_press: dict[int, int] = {}
    for i, e in enumerate(evs):
        if e["role"] == "RELEASE" and "parent_idx" in e:
            rel_of_press[e["parent_idx"]] = i

    presses = [i for i, e in enumerate(evs) if e["role"] == "PRESS"]

    # Pass 4: Detect Spacebars & Post-Spacebar Punctuations
    spacebars: list[int] = []
    punctuations: list[int] = []
    for ppos, pi in enumerate(presses):
        ev = evs[pi]
        dt_prev = (ev["t_pk"] - evs[presses[ppos - 1]]["t_pk"]) * 1000.0 if ppos > 0 else 9999.0
        ri = rel_of_press.get(pi)
        rel_r_lo = evs[ri]["r_lo"] if ri is not None else 0.0
        rel_fdom = evs[ri]["f_dom"] if ri is not None else 9999.0
        # Spacebar signature: preceded by >=480ms pause AND low-frequency stabilizer release
        if dt_prev >= 480.0 and (rel_r_lo >= 0.22 or (rel_r_lo >= 0.14 and rel_fdom <= 550.0)):
            spacebars.append(pi)
            ev["key_class"] = "SPACE"

    space_set = set(spacebars)
    for ppos, pi in enumerate(presses):
        if pi in space_set:
            continue
        # Isolated single press immediately after a Spacebar, followed by a clause pause >=250ms
        if ppos > 0 and presses[ppos - 1] in space_set:
            dt_after = (evs[presses[ppos + 1]]["t_pk"] - evs[pi]["t_pk"]) * 1000.0 if ppos + 1 < len(presses) else 9999.0
            dt_from_sp = (evs[pi]["t_pk"] - evs[presses[ppos - 1]]["t_pk"]) * 1000.0
            if dt_after >= 240.0 and dt_from_sp <= 2000.0:
                punctuations.append(pi)
                evs[pi]["key_class"] = "PUNCT"

    special_set = space_set | set(punctuations)
    body_presses_idx = [pi for pi in presses if pi not in special_set]

    # Segment body presses into blocks split by Spacebars (or >700ms silence if no Spacebars detected)
    blocks: list[list[int]] = []
    cur_blk: list[int] = []
    for ppos, pi in enumerate(presses):
        if pi in space_set:
            if cur_blk:
                blocks.append(cur_blk)
                cur_blk = []
        elif pi not in special_set:
            if not spacebars and cur_blk and (evs[pi]["t_pk"] - evs[cur_blk[-1]]["t_pk"]) * 1000.0 >= 700.0:
                blocks.append(cur_blk)
                cur_blk = []
            cur_blk.append(pi)
    if cur_blk:
        blocks.append(cur_blk)

    # Punctuation mutual similarity
    punct_matrix = {}
    if len(punctuations) >= 2:
        for a_i in range(len(punctuations)):
            for b_i in range(a_i + 1, len(punctuations)):
                pa, pb = punctuations[a_i], punctuations[b_i]
                punct_matrix[f"{evs[pa]['t_pk']:.2f}_vs_{evs[pb]['t_pk']:.2f}"] = round(float(S[pa, pb]), 3)

    # IME timing diagnostics
    even_ikis, odd_ikis = [], []
    for blk in blocks:
        for bi in range(1, len(blk)):
            dt = (evs[blk[bi]]["t_pk"] - evs[blk[bi - 1]]["t_pk"]) * 1000.0
            if dt <= 450.0:
                if bi % 2 == 1:
                    odd_ikis.append(dt)
                else:
                    even_ikis.append(dt)
    blk_lens = [len(b) for b in blocks]
    med_odd = round(float(np.median(odd_ikis)), 1) if odd_ikis else 0.0
    med_even = round(float(np.median(even_ikis)), 1) if even_ikis else 0.0
    all_even = bool(blk_lens and all(L % 2 == 0 for L in blk_lens))
    if all_even and med_even > med_odd * 1.25:
        ime_hint = "Likely Shuangpin (all even block lengths + bimodal IKI)"
    elif len(spacebars) >= 1 and any(L % 2 == 1 for L in blk_lens):
        ime_hint = "Likely Chinese Full Pinyin (odd block lengths + pre-Spacebar confirmation pauses)"
    else:
        ime_hint = "Ambiguous (inspect block lengths & pre-Space pauses manually)"

    # Build clean body_presses list with sequential 0..M-1 indices
    body_records = []
    pos_counter = 0
    for b_num, blk in enumerate(blocks, start=1):
        for k_in_b, pi in enumerate(blk):
            ev = evs[pi]
            ri = rel_of_press.get(pi)
            dt_prev_b = round((ev["t_pk"] - evs[blk[k_in_b - 1]]["t_pk"]) * 1000.0, 1) if k_in_b > 0 else 9999.0
            body_records.append({
                "pos": pos_counter,
                "block": b_num,
                "raw_idx": pi,
                "t_pk": ev["t_pk"],
                "pk": ev["pk"],
                "dt_prev_ms": dt_prev_b,
                "rel_t_pk": evs[ri]["t_pk"] if ri is not None else None,
                "rel_pk": evs[ri]["pk"] if ri is not None else None,
            })
            pos_counter += 1

    # Render zoomed multi-panel waveform PNG
    if args.plot_out:
        plot_path = Path(args.plot_out)
        ensure_parent(plot_path)
        panels = []
        for b_num, blk in enumerate(blocks, start=1):
            t0 = max(0.0, evs[blk[0]]["t_pk"] - 0.15)
            t1 = min(sig["duration_s"], evs[blk[-1]]["t_pk"] + 0.25)
            panels.append((f"Block {b_num} ({t0:.2f}-{t1:.2f}s, n={len(blk)})", t0, t1))
        if not panels:
            panels.append((f"Full Audio (0-{sig['duration_s']:.2f}s)", 0.0, sig["duration_s"]))

        w_img = 1800
        row_h = 220
        h_img = 30 + len(panels) * row_h
        img = Image.new("RGB", (w_img, h_img), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        pw = w_img - 60
        suspect_ts = {s["t_pk"] for s in suspects}

        for p_idx, (title, t0, t1) in enumerate(panels):
            y0 = 15 + p_idx * row_h
            ym = y0 + 120
            dr.rectangle([40, y0 + 20, w_img - 20, y0 + row_h - 10], outline=(210, 210, 210))
            dr.text((48, y0 + 4), title, fill=(20, 20, 20))
            s0, s1 = int(t0 * sr), int(t1 * sr)
            seg = x[s0:s1]
            step = max(1, len(seg) // pw)
            for px in range(pw):
                a = px * step
                b = min(len(seg), a + step)
                if a >= len(seg):
                    break
                mn, mx = float(np.min(seg[a:b])), float(np.max(seg[a:b]))
                dr.line([(40 + px, int(ym - mx * 80)), (40 + px, int(ym - mn * 80))], fill=(140, 175, 210))
            for e in evs:
                tp = e["t_pk"]
                if not (t0 <= tp <= t1):
                    continue
                px = 40 + int((tp - t0) / max(1e-6, t1 - t0) * pw)
                if e["role"] == "RELEASE":
                    dr.line([(px, y0 + 170), (px, y0 + row_h - 12)], fill=(170, 170, 170))
                elif e["role"] == "PRESS":
                    col = (220, 120, 0) if tp in suspect_ts else (210, 30, 30)
                    dr.line([(px, y0 + 22), (px, y0 + row_h - 12)], fill=col)
            for rec in body_records:
                if t0 <= rec["t_pk"] <= t1:
                    px = 40 + int((rec["t_pk"] - t0) / max(1e-6, t1 - t0) * pw)
                    dr.text((px + 2, y0 + 24 + (rec["pos"] % 2) * 14), f"#{rec['pos']}", fill=(190, 20, 20))
        img.save(str(plot_path))

    out = {
        "wav_file": str(args.wav),
        "plot_file": str(args.plot_out) if args.plot_out else None,
        "summary": {
            "raw_events": K,
            "body_presses": len(body_records),
            "blocks": len(blocks),
            "block_lengths": blk_lens,
            "spacebars": len(spacebars),
            "punctuations": len(punctuations),
            "unambiguous_burst_end_releases": len(unamb_rels),
            "suspects_count": len(suspects),
        },
        "ime_diagnostics": {
            "all_even_blocks": all_even,
            "median_odd_iki_ms": med_odd,
            "median_even_iki_ms": med_even,
            "hint": ime_hint,
        },
        "spacebars": [
            {
                "t_pk": evs[i]["t_pk"],
                "pk": evs[i]["pk"],
                "rel_t_pk": evs[rel_of_press[i]]["t_pk"] if i in rel_of_press else None,
                "rel_r_lo": evs[rel_of_press[i]]["r_lo"] if i in rel_of_press else None,
                "rel_f_dom": evs[rel_of_press[i]]["f_dom"] if i in rel_of_press else None,
            }
            for i in spacebars
        ],
        "punctuations": [
            {
                "t_pk": evs[i]["t_pk"],
                "pk": evs[i]["pk"],
                "rel_t_pk": evs[rel_of_press[i]]["t_pk"] if i in rel_of_press else None,
            }
            for i in punctuations
        ],
        "punctuation_pairwise_raw_xcorr": punct_matrix,
        "suspects": suspects,
        "body_presses": body_records,
    }
    write_json(out, Path(args.output))


# ---------------------------------------------------------------------------
# Subcommand 3: cluster
# ---------------------------------------------------------------------------

def cmd_cluster(args: argparse.Namespace) -> None:
    sig = load_wav_signals(Path(args.wav))
    sr, x_raw, x_hp = sig["sr"], sig["x_raw"], sig["x_hp"]
    with open(args.clean, "r", encoding="utf-8-sig") as f:
        clean_doc = json.load(f)
    presses = clean_doc["body_presses"]
    M = len(presses)
    if M < 2:
        print("Error: Need at least 2 body presses to cluster.", file=sys.stderr)
        sys.exit(1)

    W = np.array([extract_raw_segment(x_raw, x_hp, sr, p["t_pk"])[0] for p in presses])
    S = compute_xcorr_matrix(W, W, sr, lag_ms=float(args.lag_ms))
    np.fill_diagonal(S, -1.0)

    # Average-linkage agglomerative clustering above threshold
    clusters: list[list[int]] = [[i] for i in range(M)]
    thr = float(args.threshold)
    while len(clusters) > 1:
        best_sim = -1.0
        best_pair = (-1, -1)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                sub = S[np.ix_(clusters[a], clusters[b])]
                sim = float(np.mean(sub))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (a, b)
        if best_sim < thr:
            break
        a, b = best_pair
        clusters[a] = sorted(clusters[a] + clusters[b])
        del clusters[b]

    # Sort multi-member clusters first by size descending
    clusters.sort(key=lambda c: (-len(c), c[0]))
    cluster_id_of = {}
    cluster_records = []
    multi_idx = 0
    for c in clusters:
        if len(c) >= 2:
            cid = f"C{multi_idx:02d}"
            multi_idx += 1
            intra = [float(S[i, j]) for xi, i in enumerate(c) for j in c[xi + 1 :]]
            for m in c:
                cluster_id_of[m] = cid
            cluster_records.append({
                "cluster_id": cid,
                "size": len(c),
                "mean_intra_r": round(float(np.mean(intra)), 3),
                "min_intra_r": round(float(np.min(intra)), 3),
                "members": [
                    {"pos": m, "block": presses[m]["block"], "t_pk": presses[m]["t_pk"]}
                    for m in c
                ],
            })
        else:
            cluster_id_of[c[0]] = "SINGLE"

    # Per-key top-K neighbors & syllable bursts (gap >= 150ms)
    top_k = int(args.top_k)
    per_key = []
    for i, p in enumerate(presses):
        order = np.argsort(S[i])[::-1][:top_k]
        nbrs = [
            {
                "pos": int(j),
                "block": presses[int(j)]["block"],
                "t_pk": presses[int(j)]["t_pk"],
                "cluster": cluster_id_of[int(j)],
                "raw_r": round(float(S[i, int(j)]), 3),
            }
            for j in order
        ]
        per_key.append({
            "pos": p["pos"],
            "block": p["block"],
            "t_pk": p["t_pk"],
            "dt_prev_ms": p["dt_prev_ms"],
            "pk": p["pk"],
            "cluster": cluster_id_of[i],
            "top_neighbors": nbrs,
        })

    # Syllable bursts by block
    bursts_by_block: dict[str, list[list[dict[str, Any]]]] = {}
    for p in per_key:
        bk = f"block_{p['block']}"
        lst = bursts_by_block.setdefault(bk, [])
        if not lst or p["dt_prev_ms"] >= 150.0:
            lst.append([])
        lst[-1].append({"pos": p["pos"], "t_pk": p["t_pk"], "cluster": p["cluster"]})

    out = {
        "wav_file": str(args.wav),
        "threshold": thr,
        "lag_ms": float(args.lag_ms),
        "total_keys": M,
        "multi_member_clusters": len(cluster_records),
        "clusters": cluster_records,
        "bursts_by_block": bursts_by_block,
        "per_key_neighbors": per_key,
    }
    write_json(out, Path(args.output))


# ---------------------------------------------------------------------------
# Label Loading Helper
# ---------------------------------------------------------------------------

def load_labels(labels_path: Path, body_presses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load labels JSON as either:
       - list of {"block": int, "char": str, "t_pk": float} or [block, char, t_pk]
       - {"labels": ["y", "i", ...]} or flat list of single-char strings matching body_presses
    """
    with open(labels_path, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "labels" in raw:
        raw = raw["labels"]
    if not isinstance(raw, list) or not raw:
        print(f"Error: Labels JSON must be a non-empty list: {labels_path}", file=sys.stderr)
        sys.exit(1)

    records = []
    if isinstance(raw[0], str):
        if len(raw) != len(body_presses):
            print(
                f"Error: Label list length ({len(raw)}) != body_presses length ({len(body_presses)}).",
                file=sys.stderr,
            )
            sys.exit(1)
        for p, ch in zip(body_presses, raw):
            records.append({
                "pos": p["pos"],
                "block": p["block"],
                "char": ch.lower(),
                "t_pk": p["t_pk"],
                "rel_t_pk": p.get("rel_t_pk"),
            })
    elif isinstance(raw[0], list):
        for idx, row in enumerate(raw):
            records.append({
                "pos": idx,
                "block": int(row[0]),
                "char": str(row[1]).lower(),
                "t_pk": float(row[2]),
                "rel_t_pk": float(row[3]) if len(row) > 3 and row[3] is not None else None,
            })
    elif isinstance(raw[0], dict):
        for idx, row in enumerate(raw):
            records.append({
                "pos": int(row.get("pos", idx)),
                "block": int(row["block"]),
                "char": str(row["char"]).lower(),
                "t_pk": float(row["t_pk"]),
                "rel_t_pk": row.get("rel_t_pk"),
            })
    else:
        print(f"Error: Unsupported label format in {labels_path}", file=sys.stderr)
        sys.exit(1)
    return records


# ---------------------------------------------------------------------------
# Subcommand 4: triangulate
# ---------------------------------------------------------------------------

def cmd_triangulate(args: argparse.Namespace) -> None:
    sig = load_wav_signals(Path(args.wav))
    sr, x, x_raw, x_hp = sig["sr"], sig["x"], sig["x_raw"], sig["x_hp"]
    body_presses = []
    if args.clean:
        with open(args.clean, "r", encoding="utf-8-sig") as f:
            body_presses = json.load(f)["body_presses"]
    records = load_labels(Path(args.labels), body_presses)
    M = len(records)

    fb = make_mel_fb(4096, sr, 48, 150.0, 7600.0)
    W, M_mel = [], []
    for r in records:
        s, sp = extract_raw_segment(x_raw, x_hp, sr, r["t_pk"])
        W.append(s)
        M_mel.append(extract_mel_vec(x, sp, sr, fb))
    W_arr = np.array(W)
    M_c = zscore_cmvn(np.array(M_mel))
    S = compute_xcorr_matrix(W_arr, W_arr, sr, lag_ms=2.5)
    S_cmv = M_c @ M_c.T

    # Target positions
    if args.positions.strip().lower() == "unknown":
        target_pos = [i for i, r in enumerate(records) if r["char"] == "?"]
    else:
        target_pos = [int(p.strip()) for p in args.positions.split(",") if p.strip()]
    for p in target_pos:
        if not (0 <= p < M):
            print(f"Error: Position {p} out of range 0..{M-1}.", file=sys.stderr)
            sys.exit(1)

    # Group locked internal keys by letter
    locked_by_c: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        if r["char"] != "?":
            locked_by_c.setdefault(r["char"], []).append(i)

    # Optional Stage-2 same-keyboard calibration
    cal_present = bool(args.cal_wav and args.cal_labels)
    cal_by_c: dict[str, list[int]] = {}
    Cw = Cm = None
    absent_from_cal: list[str] = []
    if cal_present:
        sig_c = load_wav_signals(Path(args.cal_wav))
        cal_recs = load_labels(Path(args.cal_labels), [])
        Wc, Mc_raw = [], []
        fb_c = make_mel_fb(4096, sig_c["sr"], 48, 150.0, 7600.0)
        for r in cal_recs:
            sc, spc = extract_raw_segment(sig_c["x_raw"], sig_c["x_hp"], sig_c["sr"], r["t_pk"])
            Wc.append(sc)
            Mc_raw.append(extract_mel_vec(sig_c["x"], spc, sig_c["sr"], fb_c))
        Wc_arr = np.array(Wc)
        Mc_c = zscore_cmvn(np.array(Mc_raw))
        Cw = compute_xcorr_matrix(W_arr, Wc_arr, sr, lag_ms=2.5)
        Cm = M_c @ Mc_c.T
        for j, r in enumerate(cal_recs):
            if r["char"] != "?":
                cal_by_c.setdefault(r["char"], []).append(j)
        absent_from_cal = sorted(c for c in ALL_LETTERS if c not in cal_by_c)

    # Known release segments grouped by letter (when rel_t_pk available)
    rel_segs_by_c: dict[str, list[tuple[float, np.ndarray]]] = {}
    for r in records:
        if r["char"] != "?" and r.get("rel_t_pk") is not None:
            rs, _ = extract_raw_segment(x_raw, x_hp, sr, float(r["rel_t_pk"]))
            rel_segs_by_c.setdefault(r["char"], []).append((float(r["rel_t_pk"]), rs))

    results = []
    for pos in target_pos:
        rec = records[pos]
        # Internal QWERTY heatmap
        int_map = {}
        for ch in ALL_LETTERS:
            js = [j for j in locked_by_c.get(ch, []) if j != pos]
            if js:
                int_map[ch] = {
                    "n": len(js),
                    "max_raw": round(float(np.max(S[pos, js])), 3),
                    "mean_raw": round(float(np.mean(S[pos, js])), 3),
                    "max_cmvn": round(float(np.max(S_cmv[pos, js])), 3),
                }

        # Render ASCII QWERTY grid for quick reading
        int_grid = []
        for ri, row in enumerate(QWERTY_ROWS):
            pad = " " * (ri * 2)
            cells = [f"{ch.upper()}:{int_map[ch]['max_raw']:.2f}" if ch in int_map else f"{ch.upper()}: .. " for ch in row]
            int_grid.append(pad + " ".join(cells))

        # Release waveform check if target has rel_t_pk
        rel_check = None
        if rec.get("rel_t_pk") is not None and rel_segs_by_c:
            rt = float(rec["rel_t_pk"])
            rs_q, _ = extract_raw_segment(x_raw, x_hp, sr, rt)
            rc_scores = []
            for ch, rlist in rel_segs_by_c.items():
                vs = [
                    float(compute_xcorr_matrix(rs_q[None, :], rs_ref[None, :], sr, lag_ms=2.5)[0, 0])
                    for t_ref, rs_ref in rlist
                    if abs(t_ref - rt) > 0.03
                ]
                if vs:
                    rc_scores.append({
                        "char": ch,
                        "mean_rel_r": round(float(np.mean(vs)), 3),
                        "max_rel_r": round(float(np.max(vs)), 3),
                        "n": len(vs),
                    })
            rc_scores.sort(key=lambda d: d["mean_rel_r"], reverse=True)
            rel_check = {"rel_t_pk": rt, "ranked_letters": rc_scores[:8]}

        # Optional Stage-2 calibration ranking & QWERTY grid
        cal_ranking = None
        cal_grid = None
        if cal_present and Cw is not None and Cm is not None:
            cal_map = {}
            ranked = []
            for ch, js in cal_by_c.items():
                rws = sorted([float(Cw[pos, j]) for j in js], reverse=True)
                cms = sorted([float(Cm[pos, j]) for j in js], reverse=True)
                ens = 0.65 * float(np.mean(rws[:2])) + 0.35 * float(np.mean(cms[:2]))
                item = {
                    "char": ch,
                    "n": len(js),
                    "max_raw": round(rws[0], 3),
                    "mean_raw": round(float(np.mean(rws)), 3),
                    "max_cmvn": round(cms[0], 3),
                    "mean_cmvn": round(float(np.mean(cms)), 3),
                    "ens": round(ens, 3),
                }
                cal_map[ch] = item
                ranked.append(item)
            ranked.sort(key=lambda d: d["ens"], reverse=True)
            cal_ranking = ranked[:12]
            cal_grid = []
            for ri, row in enumerate(QWERTY_ROWS):
                pad = " " * (ri * 2)
                cells = [f"{ch.upper()}:{cal_map[ch]['max_raw']:.2f}" if ch in cal_map else f"{ch.upper()}: XX " for ch in row]
                cal_grid.append(pad + " ".join(cells))

        results.append({
            "pos": pos,
            "block": rec["block"],
            "t_pk": rec["t_pk"],
            "current_label": rec["char"],
            "internal_qwerty_grid": int_grid,
            "internal_top_letters": sorted(
                [{"char": ch, **v} for ch, v in int_map.items()],
                key=lambda d: d["max_raw"],
                reverse=True,
            )[:10],
            "release_check": rel_check,
            "stage2_calibration_grid": cal_grid,
            "stage2_calibration_top": cal_ranking,
        })

    out = {
        "wav_file": str(args.wav),
        "stage2_calibration_used": cal_present,
        "absent_from_calibration": absent_from_cal if cal_present else None,
        "targets": results,
    }
    write_json(out, Path(args.output))


# ---------------------------------------------------------------------------
# Subcommand 5: verify
# ---------------------------------------------------------------------------

def evaluate_consistency(S: np.ndarray, blocks: list[int], labels: list[str], cross_block: bool) -> tuple[int, int, int]:
    M = len(labels)
    hits1 = 0
    hits3 = 0
    tot = 0
    for i in range(M):
        ci = labels[i]
        if ci == "?":
            continue
        bi = blocks[i]
        pool = [j for j in range(M) if j != i and labels[j] != "?" and (not cross_block or blocks[j] != bi)]
        if not any(labels[j] == ci for j in pool):
            continue
        tot += 1
        # Argmax via numpy slice
        sims = S[i, pool]
        order = np.argsort(sims)[::-1]
        if labels[pool[int(order[0])]] == ci:
            hits1 += 1
        seen: list[str] = []
        for oi in order:
            ch = labels[pool[int(oi)]]
            if ch not in seen:
                seen.append(ch)
                if len(seen) == 3:
                    break
        if ci in seen:
            hits3 += 1
    return hits1, hits3, tot


def cmd_verify(args: argparse.Namespace) -> None:
    sig = load_wav_signals(Path(args.wav))
    sr, x, x_raw, x_hp = sig["sr"], sig["x"], sig["x_raw"], sig["x_hp"]
    body_presses = []
    if args.clean:
        with open(args.clean, "r", encoding="utf-8-sig") as f:
            body_presses = json.load(f)["body_presses"]
    records = load_labels(Path(args.labels), body_presses)
    M = len(records)
    trials = int(args.trials)
    if trials < 500:
        print("Error: --trials must be >= 500 (recommended >= 3000).", file=sys.stderr)
        sys.exit(1)

    W = np.array([extract_raw_segment(x_raw, x_hp, sr, r["t_pk"])[0] for r in records])
    S = compute_xcorr_matrix(W, W, sr, lag_ms=2.5)
    np.fill_diagonal(S, -1.0)

    blocks = [r["block"] for r in records]
    labels = [r["char"] for r in records]

    cb1, cb3, cbtot = evaluate_consistency(S, blocks, labels, cross_block=True)
    loo1, loo3, lootot = evaluate_consistency(S, blocks, labels, cross_block=False)

    # Every LOO miss with physical diagnostics
    counts: dict[str, int] = {}
    for ch in labels:
        if ch != "?":
            counts[ch] = counts.get(ch, 0) + 1
    loo_misses = []
    for i in range(M):
        ci = labels[i]
        if ci == "?" or counts.get(ci, 0) < 2:
            continue
        pool = [j for j in range(M) if j != i and labels[j] != "?"]
        ranked = sorted([(float(S[i, j]), j, labels[j]) for j in pool], reverse=True)
        if ranked[0][2] != ci:
            same_rank = next(rk + 1 for rk, (_, _, ch) in enumerate(ranked) if ch == ci)
            same_best = next((sc, j) for sc, j, ch in ranked if ch == ci)
            loo_misses.append({
                "pos": i,
                "block": blocks[i],
                "t_pk": records[i]["t_pk"],
                "label": ci,
                "best_same_rank": same_rank,
                "best_same_r": round(same_best[0], 3),
                "best_same_pos": same_best[1],
                "top3_competitors": [
                    {"pos": j, "char": ch, "r": round(sc, 3)}
                    for sc, j, ch in ranked[:3]
                ],
            })

    # Fast vectorized within-block permutation test
    rng = np.random.default_rng(int(args.seed))
    bmap: dict[int, list[int]] = {}
    for i, (b, ch) in enumerate(zip(blocks, labels)):
        if ch != "?":
            bmap.setdefault(b, []).append(i)

    # Precompute cross-block nearest-neighbor index per position (for speed!)
    # Wait: under permutation, pool depends only on block membership (which is FIXED!),
    # so the sorted neighbor order per position i across other blocks is CONSTANT across all trials!!
    cb_eval_pos = []
    cb_top1_nbr = []
    for i in range(M):
        if labels[i] == "?":
            continue
        bi = blocks[i]
        other_pool = [j for j in range(M) if labels[j] != "?" and blocks[j] != bi]
        if not other_pool:
            continue
        # Only positions whose label appears in another block are evaluated; under within-block perm,
        # each block's letter multiset is invariant, so the set of letters in other blocks is INVARIANT!
        cb_eval_pos.append(i)
        best_j = other_pool[int(np.argmax(S[i, other_pool]))]
        cb_top1_nbr.append(best_j)

    other_block_letters: dict[int, set[str]] = {}
    for b in bmap:
        s_other: set[str] = set()
        for b2, idxs2 in bmap.items():
            if b2 != b:
                s_other.update(labels[k] for k in idxs2)
        other_block_letters[b] = s_other

    # Exact fast permutation loop (100x faster, identical mathematics!)
    null_cb = np.zeros(trials, dtype=np.float64)
    perm = list(labels)
    for t in range(trials):
        for b, idxs in bmap.items():
            vs = [labels[k] for k in idxs]
            rng.shuffle(vs)
            for k, v in zip(idxs, vs):
                perm[k] = v
        hits = 0
        for i, bj in zip(cb_eval_pos, cb_top1_nbr):
            ci = perm[i]
            if ci in other_block_letters[blocks[i]] and perm[bj] == ci:
                hits += 1
        null_cb[t] = hits

    null_mean = float(np.mean(null_cb))
    null_std = float(np.std(null_cb))
    z_cb = (cb1 - null_mean) / (null_std + 1e-9)

    if z_cb >= 10.0 and (cb1 / max(1, cbtot)) >= 0.75:
        verdict = "PASS_HIGH_CONFIDENCE"
    elif z_cb >= 5.0:
        verdict = "CAUTION_PARTIAL_CONFIDENCE"
    else:
        verdict = "FAIL_INSUFFICIENT_ACOUSTIC_PROOF"

    # Optional competing trap hypothesis comparison
    trap_report = None
    if args.alt_labels:
        alt_recs = load_labels(Path(args.alt_labels), body_presses)
        alt_labels = [r["char"] for r in alt_recs]
        acb1, acb3, acbtot = evaluate_consistency(S, blocks, alt_labels, cross_block=True)
        diffs = []
        for i in range(min(M, len(alt_labels))):
            if labels[i] != alt_labels[i]:
                bi = blocks[i]
                o_pri = [float(S[i, j]) for j in range(M) if blocks[j] != bi and labels[j] == labels[i]]
                o_alt = [float(S[i, j]) for j in range(M) if blocks[j] != bi and alt_labels[j] == alt_labels[i]]
                diffs.append({
                    "pos": i,
                    "block": bi,
                    "t_pk": records[i]["t_pk"],
                    "primary_char": labels[i],
                    "primary_other_block_max_r": round(max(o_pri), 3) if o_pri else None,
                    "alt_char": alt_labels[i],
                    "alt_other_block_max_r": round(max(o_alt), 3) if o_alt else None,
                })
        trap_report = {
            "alt_labels_file": str(args.alt_labels),
            "alt_cross_block_top1": f"{acb1}/{acbtot} ({100.0 * acb1 / max(1, acbtot):.1f}%)",
            "alt_cross_block_top3": f"{acb3}/{acbtot} ({100.0 * acb3 / max(1, acbtot):.1f}%)",
            "delta_top1_hits": acb1 - cb1,
            "divergent_keys": diffs,
        }

    # Optional annotated verification plot
    if args.plot_out:
        plot_path = Path(args.plot_out)
        ensure_parent(plot_path)
        unique_blocks = sorted(set(blocks))
        w_img = 1800
        row_h = 225
        h_img = 30 + len(unique_blocks) * row_h
        img = Image.new("RGB", (w_img, h_img), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        pw = w_img - 60
        for pi, b_num in enumerate(unique_blocks):
            b_recs = [r for r in records if r["block"] == b_num]
            t0 = max(0.0, b_recs[0]["t_pk"] - 0.15)
            t1 = min(sig["duration_s"], b_recs[-1]["t_pk"] + 0.25)
            txt = "".join(r["char"] for r in b_recs)
            y0 = 15 + pi * row_h
            ym = y0 + 125
            dr.rectangle([40, y0 + 22, w_img - 20, y0 + row_h - 10], outline=(210, 210, 210))
            dr.text((48, y0 + 4), f"Block {b_num} ({t0:.2f}-{t1:.2f}s, n={len(b_recs)}): {txt}", fill=(20, 20, 20))
            s0, s1 = int(t0 * sr), int(t1 * sr)
            seg = x[s0:s1]
            step = max(1, len(seg) // pw)
            for px in range(pw):
                a = px * step
                b = min(len(seg), a + step)
                if a >= len(seg):
                    break
                mn, mx = float(np.min(seg[a:b])), float(np.max(seg[a:b]))
                dr.line([(40 + px, int(ym - mx * 80)), (40 + px, int(ym - mn * 80))], fill=(140, 175, 210))
            for idx_r, r in enumerate(b_recs):
                px = 40 + int((r["t_pk"] - t0) / max(1e-6, t1 - t0) * pw)
                col = (220, 120, 0) if r["char"] == "?" else (210, 30, 30)
                dr.line([(px, y0 + 24), (px, y0 + row_h - 12)], fill=col)
                dr.text((px + 2, y0 + 26 + (idx_r % 2) * 14), r["char"], fill=col)
        img.save(str(plot_path))

    out = {
        "wav_file": str(args.wav),
        "labels_file": str(args.labels),
        "total_keys": M,
        "labeled_keys": sum(1 for ch in labels if ch != "?"),
        "strict_cross_block": {
            "top1_hits": cb1,
            "top3_hits": cb3,
            "evaluated": cbtot,
            "top1_pct": round(100.0 * cb1 / max(1, cbtot), 2),
            "top3_pct": round(100.0 * cb3 / max(1, cbtot), 2),
        },
        "leave_one_out": {
            "top1_hits": loo1,
            "top3_hits": loo3,
            "evaluated": lootot,
            "top1_pct": round(100.0 * loo1 / max(1, lootot), 2),
            "top3_pct": round(100.0 * loo3 / max(1, lootot), 2),
        },
        "permutation_test": {
            "trials": trials,
            "seed": int(args.seed),
            "null_mean": round(null_mean, 3),
            "null_std": round(null_std, 3),
            "z_score_sigma": round(z_cb, 2),
            "verdict": verdict,
        },
        "loo_misses_count": len(loo_misses),
        "loo_misses": loo_misses,
        "trap_comparison": trap_report,
        "plot_file": str(args.plot_out) if args.plot_out else None,
    }
    write_json(out, Path(args.output))


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Forensic acoustic blind keystroke decoder CLI (RAW 20-20k Hz NO-WIN)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # forensics
    p_for = sub.add_parser("forensics", help="Decode audio, audit specs/clipping/bandwidth, extract raw transients.")
    p_for.add_argument("--input", required=True, help="Input audio path (.mp3, .wav, .m4a, .ogg, .flac)")
    p_for.add_argument("--wav-out", required=True, help="Output 44.1 kHz 16-bit PCM WAV path")
    p_for.add_argument("--min-pk", type=float, required=True, help="Minimum HP peak amplitude (recommended: 0.04)")
    p_for.add_argument("--start", type=float, default=None, help="Optional analysis start time (seconds)")
    p_for.add_argument("--end", type=float, default=None, help="Optional analysis end time (seconds)")
    p_for.add_argument("--output", required=True, help="Output forensics JSON path")

    # deconvolve
    p_dec = sub.add_parser("deconvolve", help="Deconvolve releases/bounces, detect Spacebars/puncts, render plot.")
    p_dec.add_argument("--wav", required=True, help="44.1 kHz PCM WAV path")
    p_dec.add_argument("--events", required=True, help="Forensics JSON path from 'forensics'")
    p_dec.add_argument("--plot-out", required=True, help="Output zoomed multi-panel waveform PNG path")
    p_dec.add_argument("--start", type=float, default=None, help="Optional active region start (seconds)")
    p_dec.add_argument("--end", type=float, default=None, help="Optional active region end (seconds)")
    p_dec.add_argument("--output", required=True, help="Output clean keystrokes JSON path")

    # cluster
    p_clu = sub.add_parser("cluster", help="Pure-blind RAW 20-20k NO-WIN clustering & internal top-K neighbors.")
    p_clu.add_argument("--wav", required=True, help="44.1 kHz PCM WAV path")
    p_clu.add_argument("--clean", required=True, help="Clean keystrokes JSON path from 'deconvolve'")
    p_clu.add_argument("--top-k", type=int, required=True, help="Number of nearest neighbors per key (e.g. 5)")
    p_clu.add_argument("--threshold", type=float, required=True, help="Agglomerative threshold (recommended: 0.72)")
    p_clu.add_argument("--lag-ms", type=float, default=2.5, help="Max xcorr lag in ms (default: 2.5)")
    p_clu.add_argument("--output", required=True, help="Output clusters JSON path")

    # triangulate
    p_tri = sub.add_parser("triangulate", help="QWERTY spatial heatmaps, release checks & optional Stage-2 calibration.")
    p_tri.add_argument("--wav", required=True, help="Target 44.1 kHz PCM WAV path")
    p_tri.add_argument("--clean", default=None, help="Clean keystrokes JSON (required if labels is flat char list)")
    p_tri.add_argument("--labels", required=True, help="Provisional labels JSON ('?' marks unknown slots)")
    p_tri.add_argument("--positions", required=True, help="Comma-separated 0-based indices or 'unknown'")
    p_tri.add_argument("--cal-wav", default=None, help="Optional Stage-2 same-keyboard reference WAV")
    p_tri.add_argument("--cal-labels", default=None, help="Optional Stage-2 reference labels JSON")
    p_tri.add_argument("--output", required=True, help="Output triangulation JSON path")

    # verify
    p_ver = sub.add_parser("verify", help="Cross-block/LOO Top-1/Top-3 & within-block permutation Z-score test.")
    p_ver.add_argument("--wav", required=True, help="Target 44.1 kHz PCM WAV path")
    p_ver.add_argument("--clean", default=None, help="Clean keystrokes JSON (required if labels is flat char list)")
    p_ver.add_argument("--labels", required=True, help="Candidate labels JSON")
    p_ver.add_argument("--trials", type=int, required=True, help="Number of within-block permutations (recommended: 5000)")
    p_ver.add_argument("--alt-labels", default=None, help="Optional competing trap-hypothesis labels JSON")
    p_ver.add_argument("--plot-out", default=None, help="Optional annotated verification waveform PNG path")
    p_ver.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p_ver.add_argument("--output", required=True, help="Output verification JSON path")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "forensics": cmd_forensics,
        "deconvolve": cmd_deconvolve,
        "cluster": cmd_cluster,
        "triangulate": cmd_triangulate,
        "verify": cmd_verify,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
