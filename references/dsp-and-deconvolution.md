# DSP Features, Release Deconvolution & Macro Structure Reference

## 1. Why `RAW 20–20k Hz [-2, +16ms] NO-WIN` Dominates

A mechanical or laptop keystroke impact excites a sharp, reproducible phase-locked transient across the keyboard switch, keycap, and chassis plate. Empirical benchmarking across 15 DSP pipelines on a 106-keystroke ground-truth typing recording (`44.1 kHz`, dual-mono, 8 kHz cutoff) demonstrated:

| Feature Representation | Strict Leave-One-Out Top-1 | Top-3 | Notes |
| :--- | :--- | :--- | :--- |
| `Log-Mel (48-band) + CMVN` | `40.8%` | `~62%` | Phase-blind; destroys exact chassis impulse signature |
| `Bandpass 250–7800 Hz + Hanning window` | `74.5%` | `~85%` | Window taper attenuates early impact attack & tail |
| **`RAW 20–20k Hz [-2, +16ms] NO-WIN`** | **`84.7%–90.0%`** | **`91.8%–100%`** | **Preserves full attack transient, low-end plate thump, and exact phase** |

### Exact Extraction Recipe (Implemented in `scripts/keystroke_cli.py`)
1. High-pass raw audio at `20 Hz` (`x_raw`, DC removal only) and bandpass at `250–8500 Hz` (`x_hp`, onset anchor only).
2. Refine each candidate onset `t` to the local `argmax(|x_hp|)` within `±3 ms` (`sp`).
3. Slice `x_raw[sp - 2ms : sp + 16ms]` (`794` samples at 44.1 kHz) with **no taper window**, subtract mean, and L2-normalize.
4. Compute **signed** FFT cross-correlation (`n_fft = 2048`) and take `max` over lag `±2.5 ms` (`±110` samples at 44.1 kHz). Do **not** take `abs()`—polarity flips indicate mismatched phase/different keys.

### When to Add Phase-Invariant `CMVN`
- **Within the same recording**: Use `RAW NO-WIN` alone. Adding Mel/CMVN dilutes precision.
- **Across two recordings of the same keyboard** (Stage 2 calibration): Small microphone shifts alter propagation phase, lowering cross-recording `RAW` from `~0.85` to `~0.55–0.75`. Combining `0.65 * RAW + 0.35 * CMVN` (48-band log-Mel `150–7600 Hz`, per-recording Z-scored & L2-normalized over `[-2.5ms, +15ms]` to avoid contaminating with `+22ms` bounces) improves cross-session stability.

---

## 2. Joint Press/Release Deconvolution

Naive amplitude thresholds (`pk < 0.35`) fail badly on fast typing because:
- Loud keys (e.g., `u`, `i`, `n`) can produce **release transients up to `pk = 0.48`** that land `65–125 ms` after the press—often right between the next two keys during rollover.
- Soft-struck keys (e.g., `w`, `s`, `r`, `h`) can have genuine **press amplitudes as low as `pk = 0.15–0.25`**.

### Reliable 4-Pass Deconvolution Protocol
1. **Noise & Mechanical Bounce Rejection**:
   - Discard micro-noise below noise gate (`pk < 0.04` and `hp_db < 18 dB`).
   - Flag secondary peaks within `<= 35 ms` of a stronger peak with `pk_child < 0.38 * pk_parent` as switch rattle/bounce (e.g., `+22–25 ms` post-impact resonance).
2. **Build Burst-Ending Release Library**:
   - Collect all unambiguous releases: followed by `>= 145 ms` silence and preceded `55–120 ms` earlier by a stronger press (`pk_parent > 1.25 * pk_rel`). Every burst-ending press gives a clean `(press, release)` pair for that physical key.
3. **Joint Mid-Burst Release Test (`rR` + `parent_rP`)**:
   - For every mid-burst candidate `e` occurring `48–135 ms` after an active press `p`:
     - Compute `rR = xcorr(e, rel_k)` against every unambiguous release `rel_k` (whose parent press is `par_k`).
     - Compute `parent_rP = xcorr(p, par_k)`.
   - When `rR >= 0.60` AND `parent_rP >= 0.50` (and `e` does not strongly match an unambiguous press cluster better than its release match), `e` is **physically proven** to be the release of `p`—even if `pk(e) = 0.45`!
   - **Bonus side-effect**: A strong `(rR, parent_rP)` match also proves that `p` and `par_k` are the **same physical key**, which can rescue distorted rollover presses (e.g., a fast `+45 ms` rollover `i` whose press is smeared by the preceding key's tail, yet whose release `122 ms` later correlates at `0.75` with other `i` releases).
4. **Mandatory Visual Waveform Audit**:
   - Inspect `deconvolve --plot-out` PNG before clustering. Any event in the `suspects` list (mid-burst `pk = 0.14–0.38` with ambiguous `rR` vs `rP`) should be checked visually for its own downstream release `60–115 ms` later.

---

## 3. Spacebar & Punctuation Identification

- **Spacebar Signatures**:
  - Preceded by a distinct IME candidate-confirmation pause (`500–1500 ms` in Chinese Pinyin; shorter `150–300 ms` in English).
  - Stabilizer wire & large keycap produce a distinctive **low-frequency release resonance** (`300–450 Hz`, elevated low-band energy ratio `r_lo = E(150–550 Hz) / E(total) >= 0.25–0.47` on the release `65–115 ms` after the Spacebar press, vs `r_lo ≈ 0.01–0.07` on normal letter keys).
- **Punctuation Keys**:
  - Typically occur `60–400 ms` (or after a thinking pause) immediately following a Spacebar confirmation, followed by a clause pause (`300–1800 ms`) before the next letter burst.
  - Cluster all post-Spacebar isolated keys with `RAW NO-WIN` to determine whether clauses share the same punctuation (`，`, `r = 0.65–0.85`) or alternate (`，` vs `、` vs `。`).
  - Always check trailing audio after the final Spacebar: absence of transients above noise floor proves **no trailing punctuation**.
