---
name: acoustic-keystroke-decoder
description: >-
  Forensic acoustic blind decoding of keyboard typing audio recordings for
  Chinese IME (Full Pinyin, Shuangpin, Jianpin) and English text. Runs a strict
  two-stage protocol: Stage 1 pure zero-shot audio forensics, release-waveform
  deconvolution, unwindowed full-band RAW 20-20k Hz keystroke clustering, and
  IME constraint decoding; optional Stage 2 transparent cross-recording
  calibration and QWERTY spatial triangulation; gated by a >=3,000-trial
  within-block permutation Z-test and strict anti-hallucination rules. Use
  whenever the user asks to analyze, blind-test, or decode typing audio
  recordings into keystrokes or text.
---

# Acoustic Keystroke Blind Decoder

## Overview

Decodes keyboard typing audio recordings into keystroke sequences and candidate text using phase-preserving raw-waveform matching (`RAW 20–20k Hz [-2, +16ms] NO-WIN`), joint press/release deconvolution, IME timing/phonotactic constraints, QWERTY spatial triangulation, and within-block permutation significance testing.

**Non-Negotiable Scientific Discipline:**
1. **Strict Two-Stage Separation**: Always complete **Stage 1 (100% zero-shot blind analysis on the target audio alone)** before ever consulting any external clues or prior recordings of the same keyboard (**Stage 2**). Never disguise Stage 2 calibration as Stage 1 blind decoding.
2. **Acoustic Evidence Overrides Semantic Priors**: Famous poems, idioms, or nursery rhymes are common anti-hallucination traps. If raw-waveform correlation contradicts a memorized phrase, trust the acoustics and explicitly flag the divergence.
3. **Mandatory Permutation Gate**: Never declare a verbatim decoding high-confidence without running `verify` (`--trials >= 3000`) on the target recording's own internal similarity matrix. Require strong statistical separation (`Z >= 5σ`, ideally `Z >= 10σ`), clear margin over competing hypotheses, and explicit disclosure of every uncertain keystroke or homophone.
4. **Zero Fabrication**: If audio SNR, clipping, shortness, or permutation Z-score cannot support verbatim recovery, present only the verified macro-structure, key counts, and acoustically locked skeleton—never invent words to fill gaps.

## Dependencies

- **`uv`** skill: Verify `uv` is installed and on `PATH` before running scripts. `scripts/keystroke_cli.py` uses PEP 723 inline metadata (`numpy`, `pillow`) so `uv run` auto-provisions dependencies cleanly on any machine.
- **`ffmpeg`** (system CLI): Required only when converting non-WAV inputs (`.mp3`, `.m4a`, `.ogg`, `.flac`, `.webm`) to 44.1 kHz PCM WAV. Pure `.wav` inputs run without `ffmpeg`.

## Quick Start

All commands write structured JSON/PNG to disk and print only a short status line to stdout:

```bash
# 1. Decode audio, run acoustic forensics, extract raw transients
uv run scripts/keystroke_cli.py forensics \
  --input recording.mp3 \
  --wav-out work/audio.wav \
  --min-pk 0.04 \
  --output work/forensics.json

# 2. Deconvolve releases/bounces, detect Spacebars/punctuations, render zoomed waveform PNG
uv run scripts/keystroke_cli.py deconvolve \
  --wav work/audio.wav \
  --events work/forensics.json \
  --plot-out work/waveforms.png \
  --output work/clean.json

# 3. Pure-blind RAW 20-20k NO-WIN clustering & internal top-K neighbors
uv run scripts/keystroke_cli.py cluster \
  --wav work/audio.wav \
  --clean work/clean.json \
  --top-k 5 \
  --threshold 0.72 \
  --output work/clusters.json

# 4. QWERTY spatial triangulation (+ optional Stage-2 same-keyboard calibration)
uv run scripts/keystroke_cli.py triangulate \
  --wav work/audio.wav \
  --clean work/clean.json \
  --labels work/provisional_labels.json \
  --positions 20,22,26 \
  --output work/triangulate.json

# 5. Mandatory within-block permutation Z-score verification (+ optional trap comparison)
uv run scripts/keystroke_cli.py verify \
  --wav work/audio.wav \
  --clean work/clean.json \
  --labels work/final_labels.json \
  --trials 5000 \
  --output work/verify.json
```

## 6-Stage Workflow

Read the focused technical guides on demand as you progress:
- DSP physics, release deconvolution, and Spacebar/punctuation detection → [dsp-and-deconvolution.md](./references/dsp-and-deconvolution.md)
- Chinese IME diagnostics, QWERTY triangulation, permutation Z-test, and reporting template → [ime-and-verification.md](./references/ime-and-verification.md)

### Stage 0 — Audio Forensics (`forensics`)
Run `forensics` first. Inspect channel symmetry (dual-mono vs stereo TDOA), high-frequency brickwall cutoff (e.g., 8 kHz phone/voice-note cutoff), clipped sample count, and noise floor. Stop and report quality limits if audio is severely clipped or noise-buried.

### Stage 1 — Macro Structure, IME Mode & Release Deconvolution (`deconvolve`)
Run `deconvolve` and **visually inspect** the generated `--plot-out` waveform PNG:
- Identify clause boundaries via long confirmation pauses (`600–1200 ms`) + Spacebar releases (`300–450 Hz` low-frequency resonance).
- Check repeated post-Spacebar punctuations (comma vs pause-mark vs silent ending).
- Determine IME mode from block-length parity, even-vs-odd IKI medians, and max single-syllable burst length (Full Pinyin vs Shuangpin vs Jianpin vs English).
- Audit every flagged `suspects` event in `clean.json`: confirm mid-burst rollover releases (`rR` against burst-ending release templates + `parent_rP`) are removed while genuine soft presses (`pk ≈ 0.12–0.25`) are preserved. Edit `clean.json`'s `body_presses` if visual/release inspection warrants overriding a borderline event.

### Stage 2 — Pure-Blind Acoustic Clustering (`cluster`)
Run `cluster` on the verified clean presses (zero external recordings). Extract high-cohesion equivalence classes (`r >= 0.72–0.88`) and syllable rhythm groups (`>= 150 ms` inter-syllable gaps). Lock high-frequency vowels and structural anchors first (e.g., for Mandarin Full Pinyin: `a/u/i/n/o/h/s/g`, where `g` uniquely appears both syllable-initially and as `-ng` coda, and `z/c/s` precedes `h`).

### Stage 3 — IME Constraint Solving & Release Cross-Checking
Solve each block's Pinyin/English syllable lattice strictly obeying the verified keystroke count and internal acoustic clusters. Whenever a fast rollover (`< 55 ms` IKI) distorts a key's press waveform, verify its identity via its **release waveform** `60–130 ms` later against known releases of candidate letters.

### Stage 4 — QWERTY Spatial Triangulation & Optional Stage-2 Calibration (`triangulate`)
For single-occurrence or low-frequency initials:
- Run `triangulate` to map each uncertain key's similarity across all locked keys on the physical QWERTY layout (acoustic similarity decays smoothly with physical plate distance, isolating left vs right half and local key neighborhoods).
- If the user has provided a labeled reference recording from the **same physical keyboard**, pass `--cal-wav` and `--cal-labels` to add cross-recording `RAW + CMVN` ranking. Always inspect `absent_from_calibration` so keys missing from the calibration library are never falsely ruled out.

### Stage 5 — Statistical Permutation Gate & Trap Audit (`verify`)
Run `verify` with `--trials 5000` (minimum `3000`) on the target recording's own internal `RAW 20–20k NO-WIN` matrix:
- Check strict **cross-block Top-1 / Top-3** and **within-block permutation Z-score**.
- Inspect every leave-one-out miss (`loo_misses`)—verify each miss has a physical explanation (rollover overlap, soft strike, neighbor proximity) rather than a wrong word guess.
- If a famous phrase/idiom differs from your acoustically decoded text by 1–4 letters, pass it via `--alt-labels` to quantify the exact Top-1/Z-score collapse of the trap hypothesis.

### Stage 6 — Honest Two-Stage Report
Present the final report strictly following the four-part structure in [ime-and-verification.md](./references/ime-and-verification.md): (1) Stage 1 Pure Blind Evidence, (2) Stage 2 Calibration/Triangulation & Permutation Z-Test, (3) Explicit Acoustic-vs-Semantic Boundary & Homophone/Low-Confidence Disclosure, and (4) Clickable links to the verification waveform PNG.

## Utility Scripts

All functionality lives in [scripts/keystroke_cli.py](./scripts/keystroke_cli.py). Run with `uv run scripts/keystroke_cli.py <subcommand> --help` for full flags.

| Subcommand | Required Arguments | Optional Arguments | Output |
| :--- | :--- | :--- | :--- |
| `forensics` | `--input`, `--wav-out`, `--min-pk`, `--output` | `--start`, `--end` | Audio metadata + raw transients JSON |
| `deconvolve` | `--wav`, `--events`, `--plot-out`, `--output` | `--start`, `--end` | Clean presses, releases, Spacebars, punctuations, IME diagnostics JSON + zoomed waveform PNG |
| `cluster` | `--wav`, `--clean`, `--top-k`, `--threshold`, `--output` | `--lag-ms` | Internal `RAW NO-WIN` clusters & top-K clean neighbors JSON |
| `triangulate` | `--wav`, `--clean`, `--labels`, `--positions`, `--output` | `--cal-wav`, `--cal-labels` | QWERTY heatmaps, release checks, optional Stage-2 Rec-1 `RAW+CMVN` scores JSON |
| `verify` | `--wav`, `--clean`, `--labels`, `--trials`, `--output` | `--alt-labels`, `--plot-out`, `--seed` | Cross-block & LOO Top-1/Top-3, permutation Z-score, LOO misses, optional trap delta JSON + annotated PNG |

## Common Mistakes

1. **Using Log-Mel / MFCC as the primary matcher**: Phase-blind spectral features destroy switch-impact phase cues (~41% Top-1 vs ~85–90% for unwindowed `RAW 20–20k [-2,+16ms]`). Use `RAW NO-WIN` for all same-recording matching; add `CMVN` only as a secondary weight during cross-recording calibration.
2. **Naive amplitude/dwell release filtering**: Fixed `pk` thresholds miss loud mid-burst key releases (especially `u/i/o/n` releases at `pk = 0.30–0.48`, `65–125 ms` after press) and pollute the similarity graph with fake "presses". Always run joint release-template verification (`rR` + `parent_rP`).
3. **Letting memorized idioms override acoustic mismatches**: Never silently "correct" an unexpected syllable (e.g., `qing shan` → `qing zhou`, or `shang shan qu duan lian` → `shang shan da lao hu`) to match a famous quote when internal waveforms hit `r > 0.80` on the actual letters.
4. **Ignoring keys absent from a calibration recording**: A low cross-recording max score (`~0.35–0.42`) can mean the true key simply never appeared in the calibration audio. Always inspect `absent_from_calibration` and triangulate on the QWERTY plate.
5. **Claiming homophone certainty from acoustics**: Keystroke acoustics recover Pinyin keystrokes, not Chinese character selection (`青山` vs `轻山/轻衫`, `锻炼` vs `断联`). Always state the locked Pinyin and mark homophone ambiguity explicitly.
