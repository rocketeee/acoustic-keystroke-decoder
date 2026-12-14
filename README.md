# Acoustic Keystroke Decoder (`acoustic-keystroke-decoder`)

> **Portable AI Agent Skill & Zero-Setup CLI for Forensic Acoustic Blind Decoding of Keyboard Typing Recordings (Chinese IME & English)**
>
> **蒸馏自 GPT 6.3 Astra“听声辨键”思维链的可移植 AI Agent 技能包与声学盲测 CLI（支持中文全拼 / 双拼 / 简拼及英文）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](./scripts/keystroke_cli.py)
[![uv PEP 723](https://img.shields.io/badge/Runtime-uv%20run%20(PEP%20723)-6E56CF.svg)](https://docs.astral.sh/uv/)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Antigravity%20%7C%20Claude%20Code%20%7C%20Codex%20%7C%20Gemini%20CLI-00A86B.svg)](./SKILL.md)

![Verified 76-Keystroke Blind Decoding Waveform](assets/demo-verification-waveform.png)

---

## What Is This? / 项目简介

Inspired by and distilled from **GPT 6.3 Astra**'s acoustic keystroke inference workflow, this repository packages a battle-tested, **zero-hallucination acoustic side-channel decoding skill** that any coding/AI agent (Antigravity, Claude Code, Codex, Gemini CLI, OpenCode) can load and execute directly on real keyboard typing recordings.

We benchmarked 15 DSP feature pipelines on real typing audio, upgraded the acoustic matcher beyond classical Mel/bandpass features, added **joint press/release waveform deconvolution**, **QWERTY physical-plate spatial triangulation**, and a mandatory **`>=3,000`-trial within-block permutation Z-test** that catches memorized-poem "anti-hallucination traps" purely from physical waveforms.

本项目将 **GPT 6.3 Astra**“听键盘声音推断输入内容”的核心思维链进一步提炼、工程化并突破升级，封装为跨平台通用的 **Agent Skill 技能包**与 **PEP 723 免配置 Python CLI**。内置严格两阶段盲测协议、释放声纹联合去卷积、QWERTY 键盘物理空间三角定位以及 **≥3,000 次块内置换显著性门控**，专门防止大模型用“背诵名句”掩盖真实声学证据。

---

## Key Benchmarks / 核心实测表现

### 1. DSP Feature Ablation (106-Key Ground-Truth Chinese Pinyin Recording)

| Feature Representation | Strict Cross-Block Top-1 | Top-3 | Notes |
| :--- | :---: | :---: | :--- |
| `Log-Mel (48-band) + CMVN` | `40.8%` | `~62%` | Phase-blind; destroys switch-impact impulse phase |
| `Bandpass 250–7800 Hz + Hanning` | `74.5%` | `~85%` | Window taper attenuates early impact attack & tail |
| **`RAW 20–20k Hz [-2, +16ms] NO-WIN`** | **`84.7%` (`Z = 23.3σ`)** | **`93.9%`** | **Preserves full attack transient, plate thump & phase** |

### 2. Live Blind Exam Verification (76-Key Anti-Hallucination Trap Recording)

Tested on an unseen 25.89 s typing recording containing **two deliberate anti-memorization traps**:
- **Ground Truth**: `一二三四五，上山去锻炼，青山已过万重山，化作春泥更护花` *(100% character & punctuation exact recovery)*
- **Core 73 Locked Keys (Zero-Shot Internal Consistency)**: Strict Cross-Block Top-1 = **`90.0%` (`63/70`)**, LOO Top-3 = **`100.0%`**, 5,000-trial Permutation **`Z = 18.51σ`**.
- **Full 76 Keys**: Strict Cross-Block Top-1 = **`86.1%` (`62/72`)**, Top-3 = **`97.2%`**, **`Z = 18.29σ`**.
- **Anti-Hallucination Trap Rejection**:
  - **Trap 1 (`上山去锻炼` vs `上山打老虎`)**: Exact 19-key rhythm (`5-4-2-4-4`) + locked finals `u / uan / ian` physically falsified `da lao hu` (16 keys).
  - **Trap 2 (`青山已过万重山` vs `轻舟已过万重山`)**: Replacing `s-h-a-n` with `z-h-o-u` collapsed Cross-Block Top-1 by **`-8` hits (`86.1% → 74.0%`)**, with key `#36` matching other-block `a` at **`0.816`** vs `o` at **`0.160`**.

---

## 6-Stage Decoding Pipeline / 六阶段解码协议

1. **Stage 0 — Audio Forensics (`forensics`)**: Decode to 44.1 kHz PCM WAV, audit dual-mono vs stereo TDOA, brickwall frequency cutoffs (e.g. 8 kHz voice-note codecs), clipping, and noise floor.
2. **Stage 1 — Joint Press/Release Deconvolution (`deconvolve`)**: Build a burst-ending release template library, strip mid-burst rollover releases (`rR` + `parent_rP` dual proof) and `<36 ms` switch bounces, isolate Spacebars (`300–450 Hz` stabilizer resonance) & punctuations, diagnose IME mode (Full Pinyin / Shuangpin / Jianpin / English), and render zoomed waveform PNGs.
3. **Stage 2 — Pure-Blind Raw Clustering (`cluster`)**: Compute unwindowed `RAW 20–20k Hz [-2, +16ms]` signed cross-correlation (`±2.5 ms` lag), extract high-cohesion clusters (`r ≈ 0.76–0.90`) and syllable bursts without touching any external recording.
4. **Stage 3 — IME Constraint Solving**: Anchor structural phonotactics (e.g. Mandarin `g` initial/coda duality, `z/c/s + h`, vowel hubs) and rescue distorted fast-rollover presses using their downstream release waveforms.
5. **Stage 4 — QWERTY Spatial Triangulation & Optional Calibration (`triangulate`)**: Map low-frequency / single-occurrence initials across the 3-row QWERTY chassis plate; optionally cross-check against a labeled recording of the same keyboard (`RAW + CMVN`) while explicitly flagging absent keys.
6. **Stage 5 — Permutation Z-Test & Trap Audit (`verify`)**: Run `>=3,000–5,000` within-block label permutations on the target recording's own similarity matrix (`Z >= 10σ` high lock, `Z < 5σ` hard stop), and quantify competing trap hypotheses via `--alt-labels`.

---

## Portable Installation / 一键安装到任意 Agent CLI

Clone directly into your agent's skills directory—no build step or virtualenv required:

| Agent / CLI | One-Line Global Install |
| :--- | :--- |
| **Antigravity 2.0** | `git clone https://github.com/rocketeee/acoustic-keystroke-decoder.git ~/.gemini/config/skills/acoustic-keystroke-decoder` |
| **Claude Code** | `git clone https://github.com/rocketeee/acoustic-keystroke-decoder.git ~/.claude/skills/acoustic-keystroke-decoder` |
| **Codex** | `git clone https://github.com/rocketeee/acoustic-keystroke-decoder.git ~/.agents/skills/acoustic-keystroke-decoder` |
| **Gemini CLI** | `git clone https://github.com/rocketeee/acoustic-keystroke-decoder.git ~/.gemini/skills/acoustic-keystroke-decoder` |
| **OpenCode** | `git clone https://github.com/rocketeee/acoustic-keystroke-decoder.git ~/.config/opencode/skills/acoustic-keystroke-decoder` |

### Prerequisites
- **[`uv`](https://docs.astral.sh/uv/)** on `PATH` (`scripts/keystroke_cli.py` declares `numpy` & `pillow` via PEP 723 inline metadata).
- **`ffmpeg`** on `PATH` (only needed for `.mp3/.m4a/.ogg/.flac`; `.wav` works natively).

---

## CLI Quick Start

```bash
# 1. Audio forensics & raw transient extraction
uv run scripts/keystroke_cli.py forensics \
  --input typing.mp3 --wav-out work/audio.wav --min-pk 0.04 --output work/forensics.json

# 2. Release deconvolution, Spacebar/punctuation detection & waveform PNG
uv run scripts/keystroke_cli.py deconvolve \
  --wav work/audio.wav --events work/forensics.json \
  --plot-out work/deconv.png --output work/clean.json

# 3. Pure-blind RAW 20-20k NO-WIN clustering
uv run scripts/keystroke_cli.py cluster \
  --wav work/audio.wav --clean work/clean.json \
  --top-k 5 --threshold 0.72 --output work/clusters.json

# 4. QWERTY spatial triangulation (+ optional Stage-2 same-keyboard calibration)
uv run scripts/keystroke_cli.py triangulate \
  --wav work/audio.wav --labels work/provisional.json \
  --positions unknown --output work/triangulate.json

# 5. Mandatory 5,000-trial within-block permutation verification (+ optional trap diff)
uv run scripts/keystroke_cli.py verify \
  --wav work/audio.wav --labels work/final.json \
  --alt-labels work/trap.json --trials 5000 \
  --plot-out work/verified.png --output work/verify.json
```

---

## Repository Structure

```text
acoustic-keystroke-decoder/
├── SKILL.md                           # Main Agent Skill instructions & anti-hallucination gate
├── README.md                          # Bilingual overview, benchmarks & installation guide
├── LICENSE                            # MIT License
├── assets/
│   └── demo-verification-waveform.png # 76-keystroke blind-exam waveform alignment
├── scripts/
│   └── keystroke_cli.py               # Portable PEP 723 CLI (`forensics`, `deconvolve`, `cluster`, `triangulate`, `verify`)
└── references/
    ├── dsp-and-deconvolution.md       # RAW 20-20k vs Mel benchmarks & joint release deconvolution
    └── ime-and-verification.md        # IME timing diagnostics, QWERTY triangulation & Z-test guide
```

---

## Ethics & Responsible Use / 安全与合规声明

This skill is published strictly for **acoustic side-channel security research, defensive awareness, and self-testing on your own keyboard recordings**. Do not use it to record or infer keystrokes from others without explicit consent.

## License

[MIT License](./LICENSE) © 2026 [rocketeee](https://github.com/rocketeee)
