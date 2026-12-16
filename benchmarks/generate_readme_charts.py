#!/usr/bin/env python3
"""Generate clean GitHub-native dark-theme benchmark charts for README.md from verified JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "benchmarks" / "artifacts"
OUT = ROOT / "docs" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
ORANGE = "#f0883e"
RED = "#f85149"
PURPLE = "#bc8cff"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_axisbelow(True)


def make_qwen4_hero_chart() -> None:
    b1 = json.loads((ART / "qwen4_b1_showdown.json").read_text())["modes"]
    ar = b1["vanilla_ar"]
    mtp = b1["native_mtp"]
    us = b1["unispec_gear2_k5"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: B=1 Throughput (Wall & Decode tok/s)
    _style_ax(ax1)
    labels = ["ALL Wall", "ALL Decode", "JSON Decode", "Chat Decode"]
    ar_vals = [ar["all"]["wall_tok_s"], ar["all"]["decode_tok_s"], ar["json"]["decode_tok_s"], ar["chat"]["decode_tok_s"]]
    mtp_vals = [mtp["all"]["wall_tok_s"], mtp["all"]["decode_tok_s"], mtp["json"]["decode_tok_s"], mtp["chat"]["decode_tok_s"]]
    us_vals = [us["all"]["wall_tok_s"], us["all"]["decode_tok_s"], us["json"]["decode_tok_s"], us["chat"]["decode_tok_s"]]

    x = np.arange(len(labels))
    w = 0.25
    b_ar = ax1.bar(x - w, ar_vals, w, label="Vanilla AR", color="#484f58", edgecolor="none")
    b_mtp = ax1.bar(x, mtp_vals, w, label="Native MTP (2.2 GB)", color=ORANGE, edgecolor="none")
    b_us = ax1.bar(x + w, us_vals, w, label="UniSpec (48 MB)", color=GREEN, edgecolor="none")

    for bars, col in ((b_ar, MUTED), (b_mtp, ORANGE), (b_us, GREEN)):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 7,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold" if col == GREEN else "normal",
                color=TEXT if col == GREEN else col,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=TEXT, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Throughput (tok/s)", color=MUTED, fontsize=9.5)
    ax1.set_ylim(0, 465)
    ax1.set_title("Qwen4-35B-A3B-NVFP4 · B=1 Showdown (RTX 5090)", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=TEXT, fontsize=8.8, loc="upper left")

    # Right: Extra VRAM & Acceptance (tau)
    _style_ax(ax2)
    vram_labels = ["Native MTP\n(Qwen4-only)", "UniSpec\n(Universal)"]
    vram_vals = [mtp["alloc_mb"] - ar["alloc_mb"], us["alloc_mb"] - ar["alloc_mb"]]
    bars2 = ax2.bar(vram_labels, vram_vals, width=0.48, color=[ORANGE, GREEN])
    for bar, val, extra in zip(bars2, vram_vals, ["2.74 τ", "3.24 τ (+18.7%)\n4.1× less VRAM"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 70,
            f"+{val:.0f} MB\n{extra}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=TEXT,
        )
    ax2.set_ylabel("Extra VRAM over Vanilla AR (MB)", color=MUTED, fontsize=9.5)
    ax2.set_ylim(0, 2900)
    ax2.set_title("Extra VRAM Footprint vs. Acceptance (τ)", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax2.tick_params(axis="x", colors=TEXT)

    plt.tight_layout(pad=1.6)
    fig.savefig(OUT / "qwen4_b1_showdown.png", facecolor=BG, dpi=200)
    plt.close(fig)


def make_maturity_and_multimodel_chart() -> None:
    mat = json.loads((ART / "qwen4_maturity_and_stepdown.json").read_text())
    mm = json.loads((ART / "multimodel_online_gear2_sweep.json").read_text())["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200, gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.patch.set_facecolor(BG)

    # Left: Qwen4-35B Live Online Maturity Curve (0 -> 1,000 prompts in 88.5s)
    _style_ax(ax1)
    ar_b1 = mat["vanilla_ar"]["batches"]["1"]["tok_s"]
    ar_b8 = mat["vanilla_ar"]["batches"]["8"]["tok_s"]
    ar_b32 = mat["vanilla_ar"]["batches"]["32"]["tok_s"]
    ms = mat["unispec_maturity"]["milestones"]

    xs = [0, 60, 300, 1000]
    b1_sp = [ms[str(m)]["batches"]["1"]["tok_s"] / ar_b1 for m in xs]
    b8_xs = [60, 300, 1000]
    b8_sp = [ms[str(m)]["batches"]["8"]["tok_s"] / ar_b8 for m in b8_xs]
    b32_sp = [ms[str(m)]["batches"]["32"]["tok_s"] / ar_b32 for m in b8_xs]

    ax1.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0, label="Vanilla AR (1.00×)")
    ax1.plot(xs, b1_sp, marker="o", linewidth=2.4, color=GREEN, label="B=1 (1.13× → 1.71×)")
    ax1.plot(b8_xs, b8_sp, marker="s", linewidth=2.2, color=BLUE, label="B=8 (1.18× → 1.27×)")
    ax1.plot(b8_xs, b32_sp, marker="^", linewidth=2.2, color=PURPLE, label="B=32 (0.90× → 1.10×)")

    ax1.annotate("1.71× (250 tok/s)", (1000, b1_sp[-1]), textcoords="offset points", xytext=(-92, 9), color=GREEN, fontsize=8.5, fontweight="bold")
    ax1.annotate("1.10×", (1000, b32_sp[-1]), textcoords="offset points", xytext=(-28, 9), color=PURPLE, fontsize=8.5, fontweight="bold")

    ax1.set_xlabel("Live Prompts Streamed (0 → 88.5 s, 100% Cold Start)", color=MUTED, fontsize=9.2)
    ax1.set_ylabel("Speedup vs. Vanilla AR (×)", color=MUTED, fontsize=9.5)
    ax1.set_ylim(0.78, 1.92)
    ax1.set_title("Live Online Self-Learning (Qwen4-35B, K=3)", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=TEXT, fontsize=8.4, loc="lower right")

    # Right: Multi-Model Pure Online Self-Learning Speedup across B=1, 8, 16, 32
    _style_ax(ax2)
    batches = ["1", "8", "16", "32"]
    x = np.arange(len(batches))
    w = 0.19

    m4 = json.loads((ART / "universal_4family_gear2_matrix.json").read_text())["results"]

    series: list[tuple[str, list[float], str]] = []
    q3 = mm["Qwen/Qwen3-8B"]
    series.append((
        "Qwen3-8B (8.9 s)",
        [q3["unispec_online_gear2"]["batches"][b]["tok_s"] / q3["vanilla_ar"]["batches"][b]["tok_s"] for b in batches],
        GREEN,
    ))
    mn = mm["mistralai/Mistral-Nemo-Instruct-2407"]
    series.append((
        "Mistral-Nemo-12B (10.4 s)",
        [mn["unispec_online_gear2"]["batches"][b]["tok_s"] / mn["vanilla_ar"]["batches"][b]["tok_s"] for b in batches],
        BLUE,
    ))
    g4 = m4["google/gemma-4-26B-A4B-it"]
    series.append((
        "Gemma-4-26B-A4B (10.0 s)",
        [g4["unispec_online_gear2"]["batches"][b]["tok_s"] / g4["vanilla_ar"]["batches"][b]["tok_s"] for b in batches],
        ORANGE,
    ))
    series.append((
        "Qwen4-35B-A3B (88.5 s)",
        [ms["1000"]["batches"][b]["tok_s"] / mat["vanilla_ar"]["batches"][b]["tok_s"] for b in batches],
        PURPLE,
    ))

    ax2.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0)
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for idx, (lbl, vals, col) in enumerate(series):
        bars = ax2.bar(x + offsets[idx], vals, w, label=lbl, color=col)
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.04,
                f"{h:.2f}×",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=TEXT,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"B = {b}" for b in batches], color=TEXT, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Speedup vs. Vanilla AR (×)", color=MUTED, fontsize=9.5)
    ax2.set_ylim(0, 2.75)
    ax2.set_title("Live Online Self-Learning Across Models & Batches", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=TEXT, fontsize=8.4, loc="upper right")

    plt.tight_layout(pad=1.6)
    fig.savefig(OUT / "online_maturity_and_multimodel.png", facecolor=BG, dpi=200)
    plt.close(fig)


def make_vs_mtp_dflash2_chart() -> None:
    df = json.loads((ART / "qwen4_35b_sglang_dflash2.json").read_text())["modes"]
    qb = json.loads((ART / "qwen4_batch_gear2_sweep.json").read_text())["results"]["RadixArk/Qwen4-35B-A3B-NVFP4"]
    mat = json.loads((ART / "qwen4_maturity_and_stepdown.json").read_text())
    c3k = json.loads((ART / "qwen4_online_3000p_climb.json").read_text())["milestones"]["2000"]["batches"]
    q2 = json.loads((ART / "qwen4_mtp_sweep_v2_624c680.json").read_text())["results"]["RadixArk/Qwen4-35B-A3B-NVFP4"]["vanilla_ar"]["batches"]
    b1_s = json.loads((ART / "qwen4_b1_showdown.json").read_text())["modes"]

    batches = ["1", "8", "16", "32", "64"]
    x = np.arange(len(batches))

    # Speedup vs each engine's own Vanilla AR baseline (K=3 on RTX PRO 6000)
    df_sp = [df["sglang_dflash2"]["batches"][b]["tok_s"] / df["sglang_ar"]["batches"][b]["tok_s"] for b in batches]
    mtp_sp = [qb["native_mtp"]["batches"][b]["tok_s"] / qb["vanilla_ar"]["batches"][b]["tok_s"] for b in batches]
    us_sp = [
        mat["unispec_maturity"]["milestones"]["1000"]["batches"]["1"]["tok_s"] / mat["vanilla_ar"]["batches"]["1"]["tok_s"],
        mat["unispec_maturity"]["milestones"]["1000"]["batches"]["8"]["tok_s"] / mat["vanilla_ar"]["batches"]["8"]["tok_s"],
        c3k["16"]["tok_s"] / q2["16"]["tok_s"],
        mat["unispec_maturity"]["milestones"]["1000"]["batches"]["32"]["tok_s"] / mat["vanilla_ar"]["batches"]["32"]["tok_s"],
        c3k["64"]["tok_s"] / q2["64"]["tok_s"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: Speedup vs Vanilla AR across B = 1..64
    _style_ax(ax1)
    ax1.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.1, label="Vanilla AR (1.00×)")
    ax1.plot(x, df_sp, marker="D", linewidth=2.1, linestyle="--", color=RED, label="DFlash2 (395M, SGLang fork)")
    ax1.plot(x, mtp_sp, marker="s", linewidth=2.1, linestyle="-.", color=ORANGE, label="Native MTP (2.6 GB, vLLM K=3)")
    ax1.plot(x, us_sp, marker="o", linewidth=2.6, color=GREEN, label="UniSpec (48 MB, vLLM K=3)")

    for i, v in enumerate(us_sp):
        ax1.annotate(f"{v:.2f}×", (x[i], v), textcoords="offset points", xytext=(0, 8), ha="center", color=GREEN, fontsize=8.3, fontweight="bold")
    ax1.annotate("0.71×", (x[-1], df_sp[-1]), textcoords="offset points", xytext=(-4, -14), ha="center", color=RED, fontsize=8.2, fontweight="bold")
    ax1.annotate("0.73×", (x[1], mtp_sp[1]), textcoords="offset points", xytext=(0, -14), ha="center", color=ORANGE, fontsize=8.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"B = {b}" for b in batches], color=TEXT, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Speedup vs. Each Engine's Vanilla AR (×)", color=MUTED, fontsize=9.2)
    ax1.set_ylim(0.55, 2.05)
    ax1.set_title("Qwen4-35B-A3B · High-Batch Scaling (RTX PRO 6000)", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=TEXT, fontsize=8.0, loc="upper right")

    # Right: Tail Latency (p99 TPOT ms) at B = 8, 16, 32, 64
    _style_ax(ax2)
    hi_b = ["8", "16", "32", "64"]
    xh = np.arange(len(hi_b))
    w = 0.25
    df_p99 = [df["sglang_dflash2"]["batches"][b]["p99_tpot_ms"] for b in hi_b]
    mtp_p99 = [qb["native_mtp"]["batches"][b]["p99_tpot_ms"] for b in hi_b]
    us_p99 = [qb["unispec_warm_gear2"]["batches"][b]["p99_tpot_ms"] for b in hi_b]

    b_df = ax2.bar(xh - w, df_p99, w, label="DFlash2 (395M)", color=RED)
    b_mtp = ax2.bar(xh, mtp_p99, w, label="Native MTP (2.6 GB)", color=ORANGE)
    b_us = ax2.bar(xh + w, us_p99, w, label="UniSpec (48 MB)", color=GREEN)

    for bars, col in ((b_df, RED), (b_mtp, ORANGE), (b_us, GREEN)):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.9,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if col == GREEN else "normal",
                color=TEXT if col == GREEN else col,
            )

    ax2.set_xticks(xh)
    ax2.set_xticklabels([f"B = {b}" for b in hi_b], color=TEXT, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("p99 TPOT (ms, lower is better)", color=MUTED, fontsize=9.5)
    ax2.set_ylim(0, 54)
    ax2.set_title("High-Batch Tail Latency (p99 TPOT, B = 8..64)", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=TEXT, fontsize=8.4, loc="upper left")

    plt.tight_layout(pad=1.6)
    fig.savefig(OUT / "vs_mtp_dflash2_scaling.png", facecolor=BG, dpi=200)
    plt.close(fig)


def make_pi_live_usage_chart() -> None:
    ar = json.loads((ART / "pi_rtx3060_lfm3_ar_12unique.json").read_text())
    us = json.loads((ART / "pi_rtx3060_lfm3_unispec_12unique.json").read_text())

    ar_tasks = ar["tasks"]
    us_tasks = us["tasks"]
    xs = np.arange(1, len(us_tasks) + 1)
    ar_tps = [t["decode_tps"] for t in ar_tasks]
    us_tps = [t["decode_tps"] for t in us_tasks]
    us_tau = [t["mean_tau"] for t in us_tasks]
    # 3-task rolling mean for UniSpec to show clean trend alongside per-task points
    us_roll = [float(np.mean(us_tps[max(0, i - 2) : i + 1])) for i in range(len(us_tps))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=200, gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(BG)

    # Left: Per-task decode tok/s across 12 unique Pi coding-agent tasks
    _style_ax(ax1)
    ax1.plot(xs, ar_tps, marker="s", linewidth=1.8, linestyle="--", color="#8b949e", label=f"Vanilla AR (avg {ar['summary']['agg_decode_tps']:.0f} tok/s)")
    ax1.plot(xs, us_tps, marker="o", linewidth=1.6, alpha=0.55, color=GREEN, label="UniSpec per-task (100% cold start)")
    ax1.plot(xs, us_roll, linewidth=2.6, color=GREEN, label="UniSpec 3-task rolling avg")

    ax1.annotate("Cold #1\n67 tok/s", (1, us_tps[0]), textcoords="offset points", xytext=(8, -18), color=MUTED, fontsize=8.0)
    ax1.annotate("Peak 176 tok/s\n(1.72× AR)", (8, us_tps[7]), textcoords="offset points", xytext=(-30, 8), ha="center", color=GREEN, fontsize=8.3, fontweight="bold")

    ax1.set_xticks(xs)
    ax1.set_xlabel("Unique Pi Coding-Agent Task # (Zero Repeated Prompts)", color=MUTED, fontsize=9.2)
    ax1.set_ylabel("Decode Throughput (tok/s)", color=MUTED, fontsize=9.5)
    ax1.set_ylim(45, 202)
    ax1.set_title("Live Usage Self-Learning · LFM3-1.7B on RTX 3060", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax1.legend(frameon=False, labelcolor=TEXT, fontsize=8.1, loc="upper left")

    # Right: Per-task Acceptance (tau) climbing live from Task #1 -> #12
    _style_ax(ax2)
    bars = ax2.bar(xs, us_tau, width=0.62, color=[MUTED if i == 0 else BLUE if v < 2.3 else GREEN for i, v in enumerate(us_tau)])
    ax2.axhline(1.0, color=MUTED, linestyle=":", linewidth=1.0, label="Vanilla AR (1.00 τ)")
    for i, (bar, v) in enumerate(zip(bars, us_tau)):
        if i in (0, 2, 7, 9, 11):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.06,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold" if v >= 2.3 else "normal",
                color=TEXT,
            )

    ax2.set_xticks(xs)
    ax2.set_xlabel("Unique Pi Coding-Agent Task # (22 s Total Session)", color=MUTED, fontsize=9.2)
    ax2.set_ylabel("Accepted Tokens / Step (τ)", color=MUTED, fontsize=9.5)
    ax2.set_ylim(0, 3.15)
    ax2.set_title("Live Acceptance Climb (1.14 τ → 2.68 τ, 0 Offline Prep)", color=TEXT, fontsize=11, fontweight="bold", pad=12)
    ax2.legend(frameon=False, labelcolor=TEXT, fontsize=8.2, loc="upper left")

    plt.tight_layout(pad=1.6)
    fig.savefig(OUT / "pi_live_learning_rtx3060.png", facecolor=BG, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    make_qwen4_hero_chart()
    make_maturity_and_multimodel_chart()
    make_vs_mtp_dflash2_chart()
    make_pi_live_usage_chart()
    print("Generated charts in", OUT)
