# IME Diagnostics, QWERTY Triangulation & Verification Protocol

## 1. Input Method Mode Diagnostics (Stage 1 Pure Blind)

Determine the typing language / IME mode from objective timing and block-length statistics before hypothesizing text:

| Signal | Chinese Full Pinyin (全拼) | Chinese Shuangpin (双拼) | Chinese Jianpin (简拼) | English Prose |
| :--- | :--- | :--- | :--- | :--- |
| **Clause block lengths** | Arbitrary odd & even (`11, 19, 25, 21`) | Strictly **even** (`2N` keys per `N`-char clause) | Short (`N` keys = `N` chars) | High frequency of Spacebars every `3–8` keys |
| **Even vs Odd IKI median** | Nearly equal (`~100–130 ms` vs `~100–130 ms`) | Strong bimodal alternation (fast intra-char `odd` IKI vs slower inter-char `even` IKI) | Uniform inter-char IKI (`120–250 ms`) | Fast digrams (`60–110 ms`) + regular word spaces |
| **Pre-Spacebar pause** | Long candidate-confirmation pause (`550–1500 ms`) | Long confirmation pause (`500–1200 ms`) | Long confirmation pause (`600–1500 ms`) | Minimal (`80–200 ms`) |
| **Syllable burst sizes** | `2–5` keys (`yi`, `san`, `shan`, `shang`, `chong`) | Strictly `2`-key pairs | `1`-key initials | Variable word lengths |

---

## 2. Pure-Blind Structural Anchors (Mandarin Full Pinyin)

When solving a pure-blind acoustic cluster graph (`clusters.json`), anchor high-frequency keys using exact Pinyin phonotactics before guessing words:
- **Vowels (`a, i, u, e, o`)**: Highest internal cluster sizes (`n >= 4–12`) and strongest waveform cohesion (`r = 0.78–0.90`). Always occur at medial/nucleus positions (2nd/3rd key of a burst).
- **`n`**: Often the single most frequent consonant (`-an, -en, -in, -un, -ang, -eng, -ing, -ong` + initial `n-`). Watch for force-dependent sub-clusters (initial vs coda `n`)—confirm unification via their **release waveforms**.
- **`g`**: Unique dual-role fingerprint—the **only** letter in Mandarin Pinyin that both ends `-ng` codas (`_a-n-g`, `_i-n-g`, `_o-n-g`, `_e-n-g`) AND starts `g-u-o / g-e-n-g / g-a-n` syllables.
- **`h` + `{z, c, s}`**: Any cluster `X` repeatedly preceding `h + vowel` (`X-h-a`, `X-h-u`, `X-h-o`, `X-h-i`, `X-h-e`) is mathematically restricted to `{z, c, s}`.
- **Two-letter syllables (`[C][V]`)**:
  - After `y`: only `{a, e, i, u, o}` (`ya, ye, yi, yu, yo`).
  - Before `u-a`: only `{g, k, h}` for 3-letter `_ua` (`gua, kua, hua`).
  - Before `i-a-n` or `i-n-g`: strictly 10 legal initials `{b, d, j, l, m, n, p, q, t, x}`.

---

## 3. QWERTY Spatial Heatmaps & Stage-2 Calibration (`triangulate`)

Keyboard acoustic impulse responses vary smoothly across the physical chassis plate (left edge vs center vs right edge; top row vs bottom row). When an initial occurs only once in a recording (so it has no internal same-letter twin):
1. Compute its `RAW NO-WIN` correlation against **every already-locked key** in the target recording and lay out the scores on the 3-row QWERTY grid:
   ```text
   Q  W  E  R  T  Y  U  I  O  P
    A  S  D  F  G  H  J  K  L
     Z  X  C  V  B  N  M
   ```
2. **Spatial Elimination**: A key scoring `0.55–0.66` on right-side keys (`I, O, U, L, M`) and `0.19–0.31` on left-side keys (`Q, A, S, Z, X, C`) physically eliminates every left-hand initial (`q, x, d, t, b, f`).
3. **Missing Calibration Keys**: If Stage-2 calibration uses a prior recording of the same keyboard, **always list keys absent from that reference recording** (e.g., `{f, k, p, v}`). Never misinterpret a low cross-recording max (`~0.38–0.42`) as ruling out an absent key—use the QWERTY spatial plate to determine whether the absent key lies in the hot or cold half of the board!

---

## 4. Mandatory Within-Block Permutation Z-Test (`verify`)

Before presenting any verbatim decoded text as reliable:
1. Run `verify --trials 5000` (minimum `3000`) on the **target recording's own** `RAW 20–20k NO-WIN` matrix.
2. **Why Within-Block Permutation?** Shuffling labels *inside each clause block* preserves every block's exact letter counts and frequency distribution while breaking acoustic-to-position alignment, producing a rigorous empirical null distribution for strict cross-block Top-1 accuracy.
3. **Decision Gate**:
   - **`Z >= 10σ` & Cross-Block Top-1 `>= 75%`**: High-confidence acoustic lock (for the evaluated repeating letters). Inspect every single LOO miss to confirm no localized 1–2 word error hides inside a high global Z-score!
   - **`5σ <= Z < 10σ`**: Partial / medium confidence—lock only the high-scoring clusters and mark weaker clauses as tentative.
   - **`Z < 5σ`**: **STOP.** Insufficient acoustic proof for verbatim decoding. Report only verified keystroke counts, macro-blocks, punctuation structure, and strong internal clusters; refuse to fabricate text.
4. **Trap Hypothesis Differential Test (`--alt-labels`)**:
   - Whenever decoded acoustics diverge from a famous poem/idiom/proverb, explicitly run `verify --alt-labels <trap.json>` to quantify the exact Top-1 / Z-score drop and per-key correlation collapse (e.g., `#36: a=0.816 vs o=0.160`).

---

## 5. Required Final Report Structure

Every decoding report delivered to the user MUST contain these four clearly separated sections:
1. **Final Candidate Output (Confidence-Tagged)**: Exact text + locked Pinyin/keystroke sequence + punctuation structure.
2. **Stage 1 — Pure Independent Blind Findings**: Audio specs, block counts, Spacebar/punctuation acoustics, IME mode proof, pure-blind clusters & skeleton (zero external clues).
3. **Stage 2 — Triangulation, Optional Calibration & Statistical Verification**: Cross-block & LOO Top-1/Top-3, permutation null (`mean ± std`) and `Z-score`, trap comparison (if any), and explicit disclosure if a prior recording was referenced.
4. **Explicit Uncertainty & Acoustic-vs-Semantic Boundary**: Every single-occurrence key, borderline release/rollover, low-margin consonant, LOO miss, and Chinese homophone ambiguity explicitly marked. Attach clickable `file:///` link to the verification waveform PNG.
