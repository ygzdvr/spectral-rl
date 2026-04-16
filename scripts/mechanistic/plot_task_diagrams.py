#!/usr/bin/env python3
"""Generate task-description diagrams for every mechanistic evaluation.

Each task gets a single PNG showing the token layout, color-coded by role,
with annotations explaining what the model must predict.

Visual style matches sequence-modeling-sweep/plot_task.py:
  - Rounded token boxes (FancyBboxPatch)
  - Computer Modern / serif fonts
  - Semantic colour palette
  - GridSpec-based layout
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
import os

# ── Output ────────────────────────────────────────────────────────────────
PLOT_DIR = "/scratch/gpfs/EHAZAN/tharuntk/mechanistic-runs-h100/results/task_diagrams"
os.makedirs(PLOT_DIR, exist_ok=True)

# ── Global style (matches sequence-modeling-sweep) ────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "legend.fontsize": 10,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# ── Semantic colours ──────────────────────────────────────────────────────
COL_BOS    = "#aed6f1"   # light blue
COL_SEP    = "#d2b4de"   # light purple
COL_QUERY  = "#f1948a"   # salmon
COL_MARKER = "#82e0aa"   # bright green
COL_CONTENT = "#eaf2f8"  # very light blue-gray (vocab tokens)
COL_TARGET = "#d5f5e3"   # light mint green (correct output)
COL_FILLER = "#d5d8dc"   # light gray (noise / don't-care)
COL_GAP    = "#f5f5f5"   # near-white (ellipsis gap)
COL_PAD    = "#f0f0f0"   # very light gray

EC_DEFAULT = "#bdc3c7"
EC_GREEN   = "#27ae60"
EC_RED     = "#c0392b"
EC_BLUE    = "#2471a3"
EC_PURPLE  = "#8e44ad"
EC_QUERY   = "#c0392b"

# Mixer-model colours (for future quantitative overlays)
C_ATTN  = "#2471a3"
C_STU   = "#27ae60"
C_MAMBA = "#c0392b"

# ── Drawing helpers ───────────────────────────────────────────────────────

def draw_token(ax, x, y, label, facecolor, edgecolor=EC_DEFAULT,
               fontsize=9, fontcolor="black", lw=0.6, bold=False,
               w=0.88, h=0.72):
    """Draw a single rounded token box."""
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, color=fontcolor,
            fontweight="bold" if bold else "normal")


def draw_legend(ax, items, y=0.15, start_x=0.03, token_w=1.3, token_h=0.6,
                spacing=1.55):
    """Draw a row of legend tokens.  items: list of (label, fc, ec)."""
    ax.axis("off")
    lx = start_x
    for label, fc, ec in items:
        draw_token(ax, lx, y, label, fc, edgecolor=ec, fontsize=8,
                   w=token_w, h=token_h, lw=1.0)
        lx += spacing
    ax.set_xlim(-0.1, lx + 0.5)
    ax.set_ylim(-0.1, 1.0)


def arrow_between(ax, x_from, x_to, y=0.91, color="#7f8c8d", lw=1.3):
    """Horizontal arrow."""
    ax.annotate("", xy=(x_to, y), xytext=(x_from, y),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw))


def curved_arrow(ax, x_from, y_from, x_to, y_to, color="#1a7a42", lw=1.2,
                 rad=0.25):
    """Curved arrow from one token to another."""
    ax.annotate("", xy=(x_to, y_to), xytext=(x_from, y_from),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                connectionstyle=f"arc3,rad={rad}", alpha=0.9))


def _save(fig, name):
    path = os.path.join(PLOT_DIR, f"{name}.png")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {path}")


# ── Per-row sequence renderer ────────────────────────────────────────────

def draw_sequence(ax, tokens, colors, edges=None, lws=None, bolds=None,
                  y=0.55, annotations=None, title=None, title_rest=None):
    """Draw a sequence of tokens on an axes.

    Parameters
    ----------
    tokens : list[str]          Token labels.
    colors : list[str]          Face colours.
    edges  : list[str]|None     Edge colours (default EC_DEFAULT).
    lws    : list[float]|None   Line widths.
    bolds  : list[bool]|None    Bold flags.
    annotations : list[dict]|None
        Each dict: {pos: int, text: str, color: str, ...}
    title, title_rest : optional header text.
    """
    n = len(tokens)
    if edges is None:
        edges = [EC_DEFAULT] * n
    if lws is None:
        lws = [0.6] * n
    if bolds is None:
        bolds = [False] * n

    if title:
        rest = title_rest or ""
        ax.text(-0.2, 1.65, title, fontsize=10, fontweight="bold",
                transform=ax.transData)
        if rest:
            ax.text(-0.2 + len(title) * 0.14, 1.65, rest, fontsize=10,
                    transform=ax.transData)

    for i in range(n):
        draw_token(ax, i, y, tokens[i], colors[i], edgecolor=edges[i],
                   lw=lws[i], bold=bolds[i])

    if annotations:
        for ann in annotations:
            ax.text(ann["x"], ann.get("y", 1.45), ann["text"],
                    ha="center", fontsize=ann.get("fs", 7.5),
                    color=ann.get("color", "#1a7a42"),
                    fontstyle=ann.get("style", "italic"),
                    fontweight=ann.get("weight", "normal"))

    ax.set_xlim(-0.3, n + 0.5)
    ax.set_ylim(-0.15, 2.0)
    ax.axis("off")


# =====================================================================
#  Task diagram generators — one function per task
# =====================================================================

def diagram_copy():
    """Copy: [BOS] a1 a2 ... ak [SEP] a1 a2 ... ak [PAD]"""
    fig = plt.figure(figsize=(12, 5.0))
    fig.suptitle("Copy Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.2, 1.2],
                  hspace=0.15, top=0.88)

    # Legend
    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Content", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Target", COL_TARGET, EC_GREEN),
        ("PAD", COL_PAD, EC_DEFAULT),
    ])

    # Example 1
    ax1 = fig.add_subplot(gs[1])
    toks =   ["BOS", "7", "3", "9", "5", "SEP", "7", "3", "9", "5", "PAD"]
    cols =   [COL_BOS] + [COL_CONTENT]*4 + [COL_SEP] + [COL_TARGET]*4 + [COL_PAD]
    edges =  [EC_BLUE] + [EC_DEFAULT]*4 + [EC_PURPLE] + [EC_GREEN]*4 + [EC_DEFAULT]
    lws =    [1.0] + [0.6]*4 + [1.0] + [1.2]*4 + [0.5]
    bolds =  [True] + [False]*4 + [True] + [True]*4 + [False]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="copy prefix after separator")

    # Curved arrows: source → target
    for offset in range(4):
        curved_arrow(ax1, 1 + offset + 0.44, 0.55, 6 + offset + 0.44, 0.55,
                     rad=0.3)

    # Example 2
    ax2 = fig.add_subplot(gs[2])
    toks2 =  ["BOS", "2", "8", "1", "SEP", "2", "8", "1", "PAD", "PAD"]
    cols2 =  [COL_BOS] + [COL_CONTENT]*3 + [COL_SEP] + [COL_TARGET]*3 + [COL_PAD]*2
    edges2 = [EC_BLUE] + [EC_DEFAULT]*3 + [EC_PURPLE] + [EC_GREEN]*3 + [EC_DEFAULT]*2
    lws2 =   [1.0] + [0.6]*3 + [1.0] + [1.2]*3 + [0.5]*2
    bolds2 = [True] + [False]*3 + [True] + [True]*3 + [False]*2
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="[BOS] a\u2081 a\u2082 \u2026 a\u2096 [SEP] a\u2081 a\u2082 \u2026 a\u2096 [PAD]")

    ax1.text(3.5, 1.45, "loss on copy region", ha="center", fontsize=8,
             color=EC_GREEN, fontstyle="italic")
    _save(fig, "copy")


def diagram_induction():
    """Induction: [BOS] ... A B ... A → B"""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Induction Head Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 1.3],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Random", COL_FILLER, EC_DEFAULT),
        ("Trigger A", "#f9e79f", "#d4ac0d"), ("Trigger B", "#abebc6", EC_GREEN),
        ("Target", COL_TARGET, EC_GREEN),
    ])

    # Example
    ax1 = fig.add_subplot(gs[1])
    #          0      1    2    3    4    5    6    7    8    9   10   11   12   13   14
    toks =  ["BOS", "x", "x", "A", "B", "x", "x", "x", "x", "x", "A", "B", "PAD", "PAD"]
    cols =  [COL_BOS, COL_FILLER, COL_FILLER, "#f9e79f", "#abebc6",
             COL_FILLER, COL_FILLER, COL_FILLER, COL_FILLER, COL_FILLER,
             "#f9e79f", COL_TARGET, COL_PAD, COL_PAD]
    edges = [EC_BLUE] + [EC_DEFAULT]*2 + ["#d4ac0d", EC_GREEN] + [EC_DEFAULT]*5 + \
            ["#d4ac0d", EC_GREEN] + [EC_DEFAULT]*2
    lws =   [1.0] + [0.5]*2 + [1.4, 1.4] + [0.5]*5 + [1.4, 1.4] + [0.5]*2
    bolds = [True] + [False]*2 + [True, True] + [False]*5 + [True, True] + [False]*2
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="\"A B \u2026 A \u2192 B\" pattern")

    curved_arrow(ax1, 3.44, 0.55, 10.44, 0.55, color="#d4ac0d", rad=0.35)
    curved_arrow(ax1, 4.44, 0.55, 11.44, 0.55, color=EC_GREEN, rad=0.35)
    ax1.text(7.0, 1.45, "second A triggers recall of B",
             ha="center", fontsize=8, color="#1a7a42", fontstyle="italic")

    # Layout row
    ax2 = fig.add_subplot(gs[2])
    toks2 = ["BOS", "\u2026", "A", "B", "\u2026", "A", "B", "\u2026"]
    cols2 = [COL_BOS, COL_FILLER, "#f9e79f", "#abebc6", COL_FILLER,
             "#f9e79f", COL_TARGET, COL_FILLER]
    edges2 = [EC_BLUE, EC_DEFAULT, "#d4ac0d", EC_GREEN, EC_DEFAULT,
              "#d4ac0d", EC_GREEN, EC_DEFAULT]
    lws2 = [1.0, 0.5, 1.4, 1.4, 0.5, 1.4, 1.4, 0.5]
    bolds2 = [True, False, True, True, False, True, True, False]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="loss only at second A position (predict B)")

    _save(fig, "induction")


def diagram_associative():
    """Associative recall: key-value pairs then query."""
    fig = plt.figure(figsize=(14, 5.5))
    fig.suptitle("Associative Recall Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 1.3],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Key", "#fadbd8", EC_RED),
        ("Value", "#d5f5e3", EC_GREEN), ("SEP", COL_SEP, EC_PURPLE),
        ("Query key", COL_QUERY, EC_RED), ("Target val", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "k\u2081", "v\u2081", "k\u2082", "v\u2082", "k\u2083", "v\u2083",
             "SEP", "k\u2082", "v\u2082"]
    cols =  [COL_BOS, "#fadbd8", "#d5f5e3", "#fadbd8", "#d5f5e3", "#fadbd8", "#d5f5e3",
             COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, EC_RED, EC_GREEN, EC_RED, EC_GREEN, EC_RED, EC_GREEN,
             EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.4]
    bolds = [True, True, False, True, False, True, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="query k\u2082 \u2192 predict v\u2082")

    curved_arrow(ax1, 3.44, 0.55, 8.44, 0.55, color=EC_RED, rad=0.3)
    curved_arrow(ax1, 4.44, 0.55, 9.44, 0.55, color=EC_GREEN, rad=0.3)
    ax1.text(6.5, 1.45, "match query key to stored pair",
             ha="center", fontsize=8, color="#1a7a42", fontstyle="italic")

    ax2 = fig.add_subplot(gs[2])
    toks2 = ["BOS", "k\u2081", "v\u2081", "\u2026", "k\u2099", "v\u2099", "SEP", "k\u1d62", "v\u1d62"]
    cols2 = [COL_BOS, "#fadbd8", "#d5f5e3", COL_FILLER, "#fadbd8", "#d5f5e3",
             COL_SEP, COL_QUERY, COL_TARGET]
    edges2 = [EC_BLUE, EC_RED, EC_GREEN, EC_DEFAULT, EC_RED, EC_GREEN,
              EC_PURPLE, EC_RED, EC_GREEN]
    lws2 = [1.0]*7 + [1.2, 1.4]
    bolds2 = [True, True, False, False, True, False, True, True, True]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="loss on value after query key")
    _save(fig, "associative")


def diagram_selective_copy():
    """Selective copy: copy only MARKER-preceded tokens."""
    fig = plt.figure(figsize=(14, 5.5))
    fig.suptitle("Selective Copy Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 1.3],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Content", COL_CONTENT, EC_DEFAULT),
        ("MARK", COL_MARKER, EC_GREEN), ("Marked val", "#d5f5e3", EC_GREEN),
        ("SEP", COL_SEP, EC_PURPLE), ("Target", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "3", "M", "9", "7", "2", "M", "5", "1", "SEP", "9", "5"]
    cols =  [COL_BOS, COL_CONTENT, COL_MARKER, "#d5f5e3", COL_CONTENT, COL_CONTENT,
             COL_MARKER, "#d5f5e3", COL_CONTENT, COL_SEP, COL_TARGET, COL_TARGET]
    edges = [EC_BLUE, EC_DEFAULT, EC_GREEN, EC_GREEN, EC_DEFAULT, EC_DEFAULT,
             EC_GREEN, EC_GREEN, EC_DEFAULT, EC_PURPLE, EC_GREEN, EC_GREEN]
    lws =   [1.0, 0.6, 1.2, 1.2, 0.6, 0.6, 1.2, 1.2, 0.6, 1.0, 1.4, 1.4]
    bolds = [True, False, True, False, False, False, True, False, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="copy tokens after MARK in order")

    curved_arrow(ax1, 3.44, 0.55, 10.44, 0.55, color="#1a7a42", rad=0.35)
    curved_arrow(ax1, 7.44, 0.55, 11.44, 0.55, color="#1a7a42", rad=0.35)
    ax1.text(3.44, 1.45, "1st marked", ha="center", fontsize=7.5,
             color="#1a7a42", fontstyle="italic")
    ax1.text(7.44, 1.45, "2nd marked", ha="center", fontsize=7.5,
             color="#1a7a42", fontstyle="italic")

    ax2 = fig.add_subplot(gs[2])
    toks2 = ["BOS", "x", "M", "a", "x", "M", "b", "\u2026", "SEP", "a", "b", "\u2026"]
    cols2 = [COL_BOS, COL_CONTENT, COL_MARKER, "#d5f5e3", COL_CONTENT,
             COL_MARKER, "#d5f5e3", COL_FILLER, COL_SEP, COL_TARGET, COL_TARGET, COL_FILLER]
    edges2 = [EC_BLUE, EC_DEFAULT, EC_GREEN, EC_GREEN, EC_DEFAULT,
              EC_GREEN, EC_GREEN, EC_DEFAULT, EC_PURPLE, EC_GREEN, EC_GREEN, EC_DEFAULT]
    lws2 = [1.0, 0.6, 1.2, 1.2, 0.6, 1.2, 1.2, 0.5, 1.0, 1.4, 1.4, 0.5]
    bolds2 = [True, False, True, False, False, True, False, False, True, True, True, False]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="~1/3 of tokens are marked; loss on copy region")
    _save(fig, "selective_copy")


def diagram_needle():
    """Needle in a haystack: retrieve a single needle token."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Needle-in-a-Haystack Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 1.3],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Random", COL_FILLER, EC_DEFAULT),
        ("Needle", "#f9e79f", "#d4ac0d"), ("QUERY", COL_QUERY, EC_RED),
        ("Target", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "x", "x", "N", "x", "x", "x", "\u2026", "x", "Q", "N", "PAD"]
    cols =  [COL_BOS, COL_FILLER, COL_FILLER, "#f9e79f", COL_FILLER, COL_FILLER,
             COL_FILLER, COL_FILLER, COL_FILLER, COL_QUERY, COL_TARGET, COL_PAD]
    edges = [EC_BLUE] + [EC_DEFAULT]*2 + ["#d4ac0d"] + [EC_DEFAULT]*5 + \
            [EC_RED, EC_GREEN, EC_DEFAULT]
    lws =   [1.0, 0.5, 0.5, 1.4, 0.5, 0.5, 0.5, 0.5, 0.5, 1.2, 1.4, 0.5]
    bolds = [True, False, False, True, False, False, False, False, False, True, True, False]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="find the needle placed at a random position")

    curved_arrow(ax1, 3.44, 0.55, 10.44, 0.55, color="#d4ac0d", rad=0.35)
    ax1.text(6.5, 1.45, "retrieve needle after QUERY",
             ha="center", fontsize=8, color="#1a7a42", fontstyle="italic")

    ax2 = fig.add_subplot(gs[2])
    toks2 = ["BOS", "\u2026", "needle", "\u2026", "Q", "needle"]
    cols2 = [COL_BOS, COL_FILLER, "#f9e79f", COL_FILLER, COL_QUERY, COL_TARGET]
    edges2 = [EC_BLUE, EC_DEFAULT, "#d4ac0d", EC_DEFAULT, EC_RED, EC_GREEN]
    lws2 = [1.0, 0.5, 1.4, 0.5, 1.2, 1.4]
    bolds2 = [True, False, True, False, True, True]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="needle at pos [5, seq/2]; QUERY near end; loss at QUERY pos")
    _save(fig, "needle")


def diagram_counting():
    """Counting: count occurrences of a query token."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Counting Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 1.3],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Content", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Query", COL_QUERY, EC_RED),
        ("Count", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "7", "3", "7", "5", "7", "9", "SEP", "7", "3"]
    cols =  [COL_BOS, "#fadbd8", COL_CONTENT, "#fadbd8", COL_CONTENT,
             "#fadbd8", COL_CONTENT, COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, EC_RED, EC_DEFAULT, EC_RED, EC_DEFAULT,
             EC_RED, EC_DEFAULT, EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 1.0, 0.6, 1.0, 0.6, 1.0, 0.6, 1.0, 1.2, 1.4]
    bolds = [True, True, False, True, False, True, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="token 7 appears 3 times \u2192 count = 3")

    ax1.text(3.0, 1.45, "7 appears 3\u00d7", ha="center", fontsize=8,
             color=EC_RED, fontstyle="italic")
    ax1.text(9.44, 1.45, "count=3", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    ax2 = fig.add_subplot(gs[2])
    toks2 = ["BOS", "x\u2081", "x\u2082", "\u2026", "x\u2099", "SEP", "q", "count"]
    cols2 = [COL_BOS, COL_CONTENT, COL_CONTENT, COL_FILLER, COL_CONTENT,
             COL_SEP, COL_QUERY, COL_TARGET]
    edges2 = [EC_BLUE] + [EC_DEFAULT]*3 + [EC_DEFAULT, EC_PURPLE, EC_RED, EC_GREEN]
    lws2 = [1.0, 0.6, 0.6, 0.5, 0.6, 1.0, 1.2, 1.4]
    bolds2 = [True, False, False, False, False, True, True, True]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="count = CONTENT_LO + occurrences; loss on count position")
    _save(fig, "counting")


def diagram_parity():
    """Parity: even/odd count of a query token."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Parity Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 1.3],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Content", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Query", COL_QUERY, EC_RED),
        ("Even/Odd", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "7", "3", "7", "5", "9", "SEP", "7", "E"]
    cols =  [COL_BOS, "#fadbd8", COL_CONTENT, "#fadbd8", COL_CONTENT,
             COL_CONTENT, COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, EC_RED, EC_DEFAULT, EC_RED, EC_DEFAULT,
             EC_DEFAULT, EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 1.0, 0.6, 1.0, 0.6, 0.6, 1.0, 1.2, 1.4]
    bolds = [True, True, False, True, False, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="7 appears 2\u00d7 (even) \u2192 E")

    ax1.text(2.5, 1.45, "7 \u00d7 2 = even", ha="center", fontsize=8,
             color=EC_RED, fontstyle="italic")

    ax2 = fig.add_subplot(gs[2])
    toks2 = ["BOS", "x\u2081", "\u2026", "x\u2099", "SEP", "q", "parity"]
    cols2 = [COL_BOS, COL_CONTENT, COL_FILLER, COL_CONTENT,
             COL_SEP, COL_QUERY, COL_TARGET]
    edges2 = [EC_BLUE, EC_DEFAULT, EC_DEFAULT, EC_DEFAULT, EC_PURPLE, EC_RED, EC_GREEN]
    lws2 = [1.0, 0.6, 0.5, 0.6, 1.0, 1.2, 1.4]
    bolds2 = [True, False, False, False, True, True, True]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="parity = CONTENT_LO (even) or CONTENT_LO+1 (odd)")
    _save(fig, "parity")


def diagram_state_tracking():
    """State tracking: simulate a finite automaton."""
    fig = plt.figure(figsize=(14, 6.5))
    fig.suptitle("State Tracking Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(4, 1, figure=fig, height_ratios=[0.35, 1.2, 0.8, 1.2],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input sym", "#fdebd0", "#e67e22"),
        ("QUERY", COL_QUERY, EC_RED), ("Final state", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "i\u2081", "i\u2082", "i\u2083", "i\u2084", "i\u2085", "\u2026", "Q", "S\u2082"]
    cols =  [COL_BOS] + ["#fdebd0"]*5 + [COL_FILLER, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE] + ["#e67e22"]*5 + [EC_DEFAULT, EC_RED, EC_GREEN]
    lws =   [1.0] + [0.8]*5 + [0.5, 1.2, 1.4]
    bolds = [True] + [False]*5 + [False, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="4-state, 4-input automaton; predict final state")

    # State transition annotation
    ax_mid = fig.add_subplot(gs[2])
    ax_mid.axis("off")
    ax_mid.text(0.05, 0.6, "Transitions:  S\u2080", fontsize=10, fontweight="bold",
                transform=ax_mid.transAxes, va="center")
    ax_mid.text(0.22, 0.6, "\u2192 i\u2081 \u2192 S\u2081 \u2192 i\u2082 \u2192 S\u2083 \u2192 i\u2083 \u2192 S\u2082 \u2192 \u2026 \u2192 S\u2082  (final)",
                fontsize=10, transform=ax_mid.transAxes, va="center",
                color="#555555")

    ax2 = fig.add_subplot(gs[3])
    toks2 = ["BOS", "inp\u2081", "inp\u2082", "\u2026", "inp\u2099", "Q", "state"]
    cols2 = [COL_BOS, "#fdebd0", "#fdebd0", COL_FILLER, "#fdebd0", COL_QUERY, COL_TARGET]
    edges2 = [EC_BLUE, "#e67e22", "#e67e22", EC_DEFAULT, "#e67e22", EC_RED, EC_GREEN]
    lws2 = [1.0, 0.8, 0.8, 0.5, 0.8, 1.2, 1.4]
    bolds2 = [True, False, False, False, False, True, True]
    draw_sequence(ax2, toks2, cols2, edges2, lws2, bolds2,
                  title="Layout: ", title_rest="fixed transition table (seed 12345); loss at QUERY pos")
    _save(fig, "state_tracking")


def diagram_copy_count():
    """Copy + Count compound task."""
    fig = plt.figure(figsize=(16, 5.0))
    fig.suptitle("Copy + Count (Compound Task)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Prefix", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Copy target", COL_TARGET, EC_GREEN),
        ("Query", COL_QUERY, EC_RED), ("Count", "#abebc6", EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "7", "3", "9", "SEP", "7", "3", "9", "SEP", "7", "2"]
    cols =  [COL_BOS, COL_CONTENT, COL_CONTENT, COL_CONTENT, COL_SEP,
             COL_TARGET, COL_TARGET, COL_TARGET, COL_SEP, COL_QUERY, "#abebc6"]
    edges = [EC_BLUE, EC_DEFAULT, EC_DEFAULT, EC_DEFAULT, EC_PURPLE,
             EC_GREEN, EC_GREEN, EC_GREEN, EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 0.6, 0.6, 0.6, 1.0, 1.2, 1.2, 1.2, 1.0, 1.2, 1.4]
    bolds = [True, False, False, False, True, True, True, True, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="copy prefix, then count query=7 \u2192 count=2 (appears twice in [7,3,9]... wait, once)")

    ax1.text(6.0, 1.45, "copy region (attention)", ha="center", fontsize=8,
             color=EC_GREEN, fontstyle="italic")
    ax1.text(10.0, 1.45, "count (SSM)", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    for i in range(3):
        curved_arrow(ax1, 1 + i + 0.44, 0.55, 5 + i + 0.44, 0.55, rad=0.3)

    _save(fig, "copy_count")


def diagram_state_retrieve():
    """State tracking + retrieval compound task."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("State + Retrieve (Compound Task)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input", "#fdebd0", "#e67e22"),
        ("SEP", COL_SEP, EC_PURPLE), ("Target state", COL_QUERY, EC_RED),
        ("First input", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "i\u2081", "i\u2082", "i\u2083", "i\u2084", "\u2026", "SEP", "S\u2082", "i\u2083"]
    cols =  [COL_BOS, "#fdebd0", "#fdebd0", "#fdebd0", "#fdebd0", COL_FILLER,
             COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, "#e67e22", "#e67e22", "#e67e22", "#e67e22", EC_DEFAULT,
             EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 0.8, 0.8, 0.8, 0.8, 0.5, 1.0, 1.2, 1.4]
    bolds = [True, False, False, False, False, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="which input first caused state S\u2082?")

    ax1.text(4.0, 1.45, "state tracking (SSM)", ha="center", fontsize=8,
             color="#e67e22", fontstyle="italic")
    ax1.text(8.44, 1.45, "retrieval (attn)", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")
    curved_arrow(ax1, 3.44, 0.55, 8.44, 0.55, color="#1a7a42", rad=0.35)

    _save(fig, "state_retrieve")


def diagram_selective_parity():
    """Selective copy + parity compound task."""
    fig = plt.figure(figsize=(16, 5.0))
    fig.suptitle("Selective Copy + Parity (Compound Task)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("M", COL_MARKER, EC_GREEN),
        ("Marked", "#d5f5e3", EC_GREEN), ("SEP", COL_SEP, EC_PURPLE),
        ("Copy target", COL_TARGET, EC_GREEN), ("Parity", "#abebc6", EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "x", "M", "9", "x", "M", "5", "SEP", "9", "5", "SEP", "E"]
    cols =  [COL_BOS, COL_CONTENT, COL_MARKER, "#d5f5e3", COL_CONTENT,
             COL_MARKER, "#d5f5e3", COL_SEP, COL_TARGET, COL_TARGET,
             COL_SEP, "#abebc6"]
    edges = [EC_BLUE, EC_DEFAULT, EC_GREEN, EC_GREEN, EC_DEFAULT,
             EC_GREEN, EC_GREEN, EC_PURPLE, EC_GREEN, EC_GREEN,
             EC_PURPLE, EC_GREEN]
    lws =   [1.0, 0.6, 1.2, 1.2, 0.6, 1.2, 1.2, 1.0, 1.4, 1.4, 1.0, 1.4]
    bolds = [True, False, True, False, False, True, False, True, True, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="2 marked items (even) \u2192 copy [9,5] then parity E")

    ax1.text(8.5, 1.45, "selective copy (attn)", ha="center", fontsize=8,
             color=EC_GREEN, fontstyle="italic")
    ax1.text(11.44, 1.45, "parity (SSM)", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    curved_arrow(ax1, 3.44, 0.55, 8.44, 0.55, color="#1a7a42", rad=0.35)
    curved_arrow(ax1, 6.44, 0.55, 9.44, 0.55, color="#1a7a42", rad=0.35)

    _save(fig, "selective_parity")


def diagram_pattern_completion():
    """Pattern completion: continue a repeating pattern."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Pattern Completion Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Pattern", "#fdebd0", "#e67e22"),
        ("SEP", COL_SEP, EC_PURPLE), ("Target", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "A", "B", "C", "A", "B", "C", "A", "B", "C", "SEP", "A", "B", "C"]
    cols =  [COL_BOS] + ["#fdebd0"]*9 + [COL_SEP] + [COL_TARGET]*3
    edges = [EC_BLUE] + ["#e67e22"]*9 + [EC_PURPLE] + [EC_GREEN]*3
    lws =   [1.0] + [0.8]*9 + [1.0] + [1.4]*3
    bolds = [True] + [True]*9 + [True] + [True]*3
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="period=3 pattern (ABC) repeated, then continue after SEP")

    # Bracket annotations for repetitions
    ax1.text(2.44, 1.45, "period k=3", ha="center", fontsize=8,
             color="#e67e22", fontstyle="italic")
    ax1.text(12.0, 1.45, "predict next period", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    _save(fig, "pattern_completion")


def diagram_mode():
    """Mode: find the most frequent token."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Mode (Majority Element) Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Tokens", COL_CONTENT, EC_DEFAULT),
        ("Most freq", "#fadbd8", EC_RED), ("SEP", COL_SEP, EC_PURPLE),
        ("Mode", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "3", "7", "3", "5", "3", "9", "7", "3", "SEP", "3"]
    cols =  [COL_BOS, "#fadbd8", COL_CONTENT, "#fadbd8", COL_CONTENT,
             "#fadbd8", COL_CONTENT, COL_CONTENT, "#fadbd8", COL_SEP, COL_TARGET]
    edges = [EC_BLUE, EC_RED, EC_DEFAULT, EC_RED, EC_DEFAULT,
             EC_RED, EC_DEFAULT, EC_DEFAULT, EC_RED, EC_PURPLE, EC_GREEN]
    lws =   [1.0, 1.0, 0.6, 1.0, 0.6, 1.0, 0.6, 0.6, 1.0, 1.0, 1.4]
    bolds = [True, True, False, True, False, True, False, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="3 appears 4\u00d7 (most frequent) \u2192 mode = 3")

    ax1.text(4.5, 1.45, "3 appears 4\u00d7 (unique winner)", ha="center",
             fontsize=8, color=EC_RED, fontstyle="italic")
    ax1.text(10.44, 1.45, "mode", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    _save(fig, "mode")


def diagram_sort():
    """Sort: sort a short sequence ascending."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Sort Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Sorted", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "9", "3", "7", "1", "SEP", "1", "3", "7", "9", "PAD"]
    cols =  [COL_BOS] + [COL_CONTENT]*4 + [COL_SEP] + [COL_TARGET]*4 + [COL_PAD]
    edges = [EC_BLUE] + [EC_DEFAULT]*4 + [EC_PURPLE] + [EC_GREEN]*4 + [EC_DEFAULT]
    lws =   [1.0] + [0.6]*4 + [1.0] + [1.4]*4 + [0.5]
    bolds = [True] + [False]*4 + [True] + [True]*4 + [False]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="[9,3,7,1] \u2192 sorted [1,3,7,9]")

    ax1.text(7.5, 1.45, "ascending order", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    _save(fig, "sort")


def diagram_reverse_copy():
    """Reverse copy: copy prefix in reverse."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Reverse Copy Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Reversed", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "7", "3", "9", "5", "SEP", "5", "9", "3", "7", "PAD"]
    cols =  [COL_BOS] + [COL_CONTENT]*4 + [COL_SEP] + [COL_TARGET]*4 + [COL_PAD]
    edges = [EC_BLUE] + [EC_DEFAULT]*4 + [EC_PURPLE] + [EC_GREEN]*4 + [EC_DEFAULT]
    lws =   [1.0] + [0.6]*4 + [1.0] + [1.4]*4 + [0.5]
    bolds = [True] + [False]*4 + [True] + [True]*4 + [False]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="[7,3,9,5] \u2192 reversed [5,9,3,7]")

    # Cross arrows showing reversal
    curved_arrow(ax1, 1.44, 0.55, 9.44, 0.55, color="#1a7a42", rad=0.4)
    curved_arrow(ax1, 2.44, 0.55, 8.44, 0.55, color="#1a7a42", rad=0.3)
    curved_arrow(ax1, 3.44, 0.55, 7.44, 0.55, color="#1a7a42", rad=0.2)
    curved_arrow(ax1, 4.44, 0.55, 6.44, 0.55, color="#1a7a42", rad=0.15)

    _save(fig, "reverse_copy")


def diagram_short_associative():
    """Short associative: 6-pair key-value lookup."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Short Associative Recall Task (6 pairs)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Key", "#fadbd8", EC_RED),
        ("Value", "#d5f5e3", EC_GREEN), ("SEP", COL_SEP, EC_PURPLE),
        ("Query", COL_QUERY, EC_RED), ("Answer", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "k\u2081", "v\u2081", "k\u2082", "v\u2082", "k\u2083", "v\u2083",
             "k\u2084", "v\u2084", "k\u2085", "v\u2085", "k\u2086", "v\u2086",
             "SEP", "k\u2084", "v\u2084"]
    cols =  [COL_BOS] + ["#fadbd8", "#d5f5e3"]*6 + [COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE] + [EC_RED, EC_GREEN]*6 + [EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0] + [0.8, 0.8]*6 + [1.0, 1.2, 1.4]
    bolds = [True] + [True, False]*6 + [True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="6 unique-key pairs; query k\u2084 \u2192 v\u2084")

    curved_arrow(ax1, 7.44, 0.55, 14.44, 0.55, color=EC_RED, rad=0.35)
    curved_arrow(ax1, 8.44, 0.55, 15.44, 0.55, color=EC_GREEN, rad=0.35)

    _save(fig, "short_associative")


def diagram_compress():
    """Compress: deduplicate preserving first-appearance order."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Compress (Deduplicate) Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input", COL_CONTENT, EC_DEFAULT),
        ("Repeated", COL_FILLER, "#95a5a6"), ("SEP", COL_SEP, EC_PURPLE),
        ("Deduped", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "A", "B", "A", "C", "B", "D", "A", "SEP", "A", "B", "C", "D"]
    cols =  [COL_BOS, COL_CONTENT, COL_CONTENT, COL_FILLER, COL_CONTENT,
             COL_FILLER, COL_CONTENT, COL_FILLER, COL_SEP,
             COL_TARGET, COL_TARGET, COL_TARGET, COL_TARGET]
    edges = [EC_BLUE, EC_DEFAULT, EC_DEFAULT, "#95a5a6", EC_DEFAULT,
             "#95a5a6", EC_DEFAULT, "#95a5a6", EC_PURPLE,
             EC_GREEN, EC_GREEN, EC_GREEN, EC_GREEN]
    lws =   [1.0, 0.8, 0.8, 0.5, 0.8, 0.5, 0.8, 0.5, 1.0, 1.4, 1.4, 1.4, 1.4]
    bolds = [True, True, True, False, True, False, True, False, True, True, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="[A,B,A,C,B,D,A] \u2192 [A,B,C,D] (first-appearance order)")

    ax1.text(3.0, 1.45, "duplicates grayed", ha="center", fontsize=8,
             color="#95a5a6", fontstyle="italic")
    ax1.text(10.5, 1.45, "unique, in order", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    _save(fig, "compress")


def diagram_interleave():
    """Interleave: de-interleave two sequences."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("De-interleave Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Seq A", "#aed6f1", EC_BLUE),
        ("Seq B", "#fadbd8", EC_RED), ("SEP", COL_SEP, EC_PURPLE),
        ("Output A", "#85c1e9", EC_BLUE), ("Output B", "#f1948a", EC_RED),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "a\u2081", "b\u2081", "a\u2082", "b\u2082", "a\u2083", "b\u2083",
             "SEP", "a\u2081", "a\u2082", "a\u2083", "b\u2081", "b\u2082", "b\u2083"]
    cols =  [COL_BOS, "#aed6f1", "#fadbd8", "#aed6f1", "#fadbd8", "#aed6f1", "#fadbd8",
             COL_SEP, "#85c1e9", "#85c1e9", "#85c1e9", "#f1948a", "#f1948a", "#f1948a"]
    edges = [EC_BLUE, EC_BLUE, EC_RED, EC_BLUE, EC_RED, EC_BLUE, EC_RED,
             EC_PURPLE, EC_BLUE, EC_BLUE, EC_BLUE, EC_RED, EC_RED, EC_RED]
    lws =   [1.0] + [0.8]*6 + [1.0] + [1.4]*6
    bolds = [True] + [False]*6 + [True] + [True]*6
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="interleaved a\u2081b\u2081a\u2082b\u2082\u2026 \u2192 a\u2081a\u2082a\u2083 then b\u2081b\u2082b\u2083")

    ax1.text(9.5, 1.45, "all A's first", ha="center", fontsize=8,
             color=EC_BLUE, fontweight="bold")
    ax1.text(12.5, 1.45, "then all B's", ha="center", fontsize=8,
             color=EC_RED, fontweight="bold")

    _save(fig, "interleave")


def diagram_multi_induction():
    """Multi-induction: 2-token trigger."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Multi-Induction Task (2-token trigger)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Random", COL_FILLER, EC_DEFAULT),
        ("Trigger A", "#f9e79f", "#d4ac0d"), ("Trigger B", "#aed6f1", EC_BLUE),
        ("Target C", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "x", "A", "B", "C", "x", "x", "\u2026", "A", "B", "C", "PAD"]
    cols =  [COL_BOS, COL_FILLER, "#f9e79f", "#aed6f1", "#abebc6",
             COL_FILLER, COL_FILLER, COL_FILLER,
             "#f9e79f", "#aed6f1", COL_TARGET, COL_PAD]
    edges = [EC_BLUE, EC_DEFAULT, "#d4ac0d", EC_BLUE, EC_GREEN,
             EC_DEFAULT, EC_DEFAULT, EC_DEFAULT,
             "#d4ac0d", EC_BLUE, EC_GREEN, EC_DEFAULT]
    lws =   [1.0, 0.5, 1.4, 1.4, 1.2, 0.5, 0.5, 0.5, 1.4, 1.4, 1.4, 0.5]
    bolds = [True, False, True, True, True, False, False, False, True, True, True, False]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="A B C \u2026 A B \u2192 predict C")

    curved_arrow(ax1, 2.44, 0.55, 8.44, 0.55, color="#d4ac0d", rad=0.35)
    curved_arrow(ax1, 3.44, 0.55, 9.44, 0.55, color=EC_BLUE, rad=0.35)
    ax1.text(5.5, 1.45, "2-token trigger (harder than single)", ha="center",
             fontsize=8, color="#1a7a42", fontstyle="italic")

    _save(fig, "multi_induction")


def diagram_longest_run():
    """Longest run: find the token with the longest consecutive run."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Longest Run Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Content", COL_CONTENT, EC_DEFAULT),
        ("Run winner", "#fadbd8", EC_RED), ("SEP", COL_SEP, EC_PURPLE),
        ("Answer", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "3", "7", "7", "7", "7", "7", "3", "5", "SEP", "7"]
    cols =  [COL_BOS, COL_CONTENT, "#fadbd8", "#fadbd8", "#fadbd8", "#fadbd8",
             "#fadbd8", COL_CONTENT, COL_CONTENT, COL_SEP, COL_TARGET]
    edges = [EC_BLUE, EC_DEFAULT, EC_RED, EC_RED, EC_RED, EC_RED,
             EC_RED, EC_DEFAULT, EC_DEFAULT, EC_PURPLE, EC_GREEN]
    lws =   [1.0, 0.6, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.6, 1.0, 1.4]
    bolds = [True, False, True, True, True, True, True, False, False, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="7 has longest run (5 consecutive) \u2192 answer = 7")

    ax1.text(4.0, 1.45, "longest run = 5", ha="center", fontsize=8,
             color=EC_RED, fontstyle="italic")

    _save(fig, "longest_run")


def diagram_noisy_copy():
    """Noisy copy: find the corrupted token."""
    fig = plt.figure(figsize=(16, 5.0))
    fig.suptitle("Noisy Copy Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Original", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Corrupted", "#fadbd8", EC_RED),
        ("QUERY", COL_QUERY, EC_RED), ("Answer", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "7", "3", "9", "5", "SEP", "7", "3", "X", "5", "Q", "9"]
    cols =  [COL_BOS, COL_CONTENT, COL_CONTENT, COL_CONTENT, COL_CONTENT,
             COL_SEP, COL_CONTENT, COL_CONTENT, "#fadbd8", COL_CONTENT,
             COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, EC_DEFAULT, EC_DEFAULT, EC_DEFAULT, EC_DEFAULT,
             EC_PURPLE, EC_DEFAULT, EC_DEFAULT, EC_RED, EC_DEFAULT,
             EC_RED, EC_GREEN]
    lws =   [1.0, 0.6, 0.6, 0.6, 0.6, 1.0, 0.6, 0.6, 1.4, 0.6, 1.2, 1.4]
    bolds = [True, False, False, False, False, True, False, False, True, False, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="position 3 corrupted (9\u2192X); predict original value 9")

    curved_arrow(ax1, 3.44, 0.55, 11.44, 0.55, color="#1a7a42", rad=0.4)
    ax1.text(8.44, 1.45, "corrupted!", ha="center", fontsize=8,
             color=EC_RED, fontweight="bold")
    ax1.text(11.44, 1.45, "original", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    _save(fig, "noisy_copy")


def diagram_threshold():
    """Threshold: does a token appear more than N times?"""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Threshold Task (count > N?)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Content", COL_CONTENT, EC_DEFAULT),
        ("SEP", COL_SEP, EC_PURPLE), ("Query", COL_QUERY, EC_RED),
        ("Yes/No", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "7", "3", "7", "7", "5", "7", "9", "SEP", "7", "Y"]
    cols =  [COL_BOS, "#fadbd8", COL_CONTENT, "#fadbd8", "#fadbd8", COL_CONTENT,
             "#fadbd8", COL_CONTENT, COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, EC_RED, EC_DEFAULT, EC_RED, EC_RED, EC_DEFAULT,
             EC_RED, EC_DEFAULT, EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 1.0, 0.6, 1.0, 1.0, 0.6, 1.0, 0.6, 1.0, 1.2, 1.4]
    bolds = [True, True, False, True, True, False, True, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="7 appears 4\u00d7 > threshold 3 \u2192 Yes")

    ax1.text(4.0, 1.45, "count(7) = 4 > 3", ha="center", fontsize=8,
             color=EC_RED, fontstyle="italic")

    _save(fig, "threshold")


def diagram_skip_induction():
    """Skip induction: A X B ... A Y → B (skip-gram)."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Skip-Induction Task (1-token gap)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Random", COL_FILLER, EC_DEFAULT),
        ("Trigger A", "#f9e79f", "#d4ac0d"), ("Filler X/Y", "#e8daef", EC_PURPLE),
        ("Target B", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "x", "A", "X", "B", "x", "\u2026", "A", "Y", "B", "PAD"]
    cols =  [COL_BOS, COL_FILLER, "#f9e79f", "#e8daef", "#abebc6",
             COL_FILLER, COL_FILLER,
             "#f9e79f", "#e8daef", COL_TARGET, COL_PAD]
    edges = [EC_BLUE, EC_DEFAULT, "#d4ac0d", EC_PURPLE, EC_GREEN,
             EC_DEFAULT, EC_DEFAULT,
             "#d4ac0d", EC_PURPLE, EC_GREEN, EC_DEFAULT]
    lws =   [1.0, 0.5, 1.4, 0.8, 1.2, 0.5, 0.5, 1.4, 0.8, 1.4, 0.5]
    bolds = [True, False, True, False, True, False, False, True, False, True, False]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="A _ B \u2026 A _ \u2192 predict B (skip one)")

    curved_arrow(ax1, 2.44, 0.55, 7.44, 0.55, color="#d4ac0d", rad=0.35)
    curved_arrow(ax1, 4.44, 0.55, 9.44, 0.55, color=EC_GREEN, rad=0.35)
    ax1.text(5.0, 1.45, "skip-gram pattern", ha="center",
             fontsize=8, color="#1a7a42", fontstyle="italic")

    _save(fig, "skip_induction")


def diagram_running_max():
    """Running max: report the maximum token in the sequence."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Running Maximum Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Values", COL_CONTENT, EC_DEFAULT),
        ("Maximum", "#fadbd8", EC_RED), ("SEP", COL_SEP, EC_PURPLE),
        ("Answer", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "3", "7", "2", "12", "5", "9", "1", "SEP", "12"]
    cols =  [COL_BOS, COL_CONTENT, COL_CONTENT, COL_CONTENT, "#fadbd8",
             COL_CONTENT, COL_CONTENT, COL_CONTENT, COL_SEP, COL_TARGET]
    edges = [EC_BLUE, EC_DEFAULT, EC_DEFAULT, EC_DEFAULT, EC_RED,
             EC_DEFAULT, EC_DEFAULT, EC_DEFAULT, EC_PURPLE, EC_GREEN]
    lws =   [1.0, 0.6, 0.6, 0.6, 1.2, 0.6, 0.6, 0.6, 1.0, 1.4]
    bolds = [True, False, False, False, True, False, False, False, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="max of sequence = 12")

    curved_arrow(ax1, 4.44, 0.55, 9.44, 0.55, color="#1a7a42", rad=0.35)
    ax1.text(4.44, 1.45, "global max", ha="center", fontsize=8,
             color=EC_RED, fontstyle="italic")

    _save(fig, "running_max")


def diagram_token_transition():
    """Token transition: state after first occurrence of a query input."""
    fig = plt.figure(figsize=(14, 5.5))
    fig.suptitle("Token Transition Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 0.7],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input", "#fdebd0", "#e67e22"),
        ("SEP", COL_SEP, EC_PURPLE), ("Query inp", COL_QUERY, EC_RED),
        ("State after", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "i\u2081", "i\u2082", "i\u2083", "i\u2082", "i\u2081", "\u2026", "SEP", "i\u2083", "S\u2082"]
    cols =  [COL_BOS, "#fdebd0", "#fdebd0", "#fdebd0", "#fdebd0", "#fdebd0",
             COL_FILLER, COL_SEP, COL_QUERY, COL_TARGET]
    edges = [EC_BLUE, "#e67e22", "#e67e22", "#e67e22", "#e67e22", "#e67e22",
             EC_DEFAULT, EC_PURPLE, EC_RED, EC_GREEN]
    lws =   [1.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.5, 1.0, 1.2, 1.4]
    bolds = [True, False, False, False, False, False, False, True, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="what state after first i\u2083? \u2192 S\u2082")

    curved_arrow(ax1, 3.44, 0.55, 9.44, 0.55, color="#1a7a42", rad=0.35)
    ax1.text(3.44, 1.45, "first i\u2083", ha="center", fontsize=8,
             color="#e67e22", fontweight="bold")
    ax1.text(9.44, 1.45, "state", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    ax2 = fig.add_subplot(gs[2])
    ax2.axis("off")
    ax2.text(0.05, 0.5, "Requires both sequential state tracking AND retrieval of a specific moment.",
             fontsize=10, transform=ax2.transAxes, va="center", color="#555555",
             fontstyle="italic")

    _save(fig, "token_transition")


def diagram_cumulative_sum():
    """Cumulative sum mod 8."""
    fig = plt.figure(figsize=(14, 5.0))
    fig.suptitle("Cumulative Sum (mod 8) Task", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.35, 1.5],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Values 0\u20133", "#fdebd0", "#e67e22"),
        ("SEP", COL_SEP, EC_PURPLE), ("Sum mod 8", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "2", "1", "3", "0", "2", "3", "1", "SEP", "4"]
    cols =  [COL_BOS] + ["#fdebd0"]*7 + [COL_SEP, COL_TARGET]
    edges = [EC_BLUE] + ["#e67e22"]*7 + [EC_PURPLE, EC_GREEN]
    lws =   [1.0] + [0.8]*7 + [1.0, 1.4]
    bolds = [True] + [False]*7 + [True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="(2+1+3+0+2+3+1) mod 8 = 12 mod 8 = 4")

    ax1.text(4.0, 1.45, "accumulate running sum", ha="center", fontsize=8,
             color="#e67e22", fontstyle="italic")
    ax1.text(9.44, 1.45, "result", ha="center", fontsize=8,
             color=EC_GREEN, fontweight="bold")

    _save(fig, "cumulative_sum")


def diagram_multi_state_tracking():
    """Multi-state tracking: 8-state automaton (harder)."""
    fig = plt.figure(figsize=(14, 5.5))
    fig.suptitle("Multi-State Tracking Task (8 states)", fontsize=14, fontweight="bold", y=0.97)
    gs = GridSpec(3, 1, figure=fig, height_ratios=[0.35, 1.3, 0.7],
                  hspace=0.15, top=0.88)

    ax_leg = fig.add_subplot(gs[0])
    draw_legend(ax_leg, [
        ("BOS", COL_BOS, EC_BLUE), ("Input (4 sym)", "#fdebd0", "#e67e22"),
        ("QUERY", COL_QUERY, EC_RED), ("Final state", COL_TARGET, EC_GREEN),
    ])

    ax1 = fig.add_subplot(gs[1])
    toks =  ["BOS", "i\u2081", "i\u2082", "i\u2083", "\u2026", "i\u2099", "Q", "S\u2085"]
    cols =  [COL_BOS] + ["#fdebd0"]*3 + [COL_FILLER, "#fdebd0", COL_QUERY, COL_TARGET]
    edges = [EC_BLUE] + ["#e67e22"]*3 + [EC_DEFAULT, "#e67e22", EC_RED, EC_GREEN]
    lws =   [1.0] + [0.8]*3 + [0.5, 0.8, 1.2, 1.4]
    bolds = [True] + [False]*3 + [False, False, True, True]
    draw_sequence(ax1, toks, cols, edges, lws, bolds,
                  title="Example: ", title_rest="8-state, 4-input automaton; predict final state")

    ax2 = fig.add_subplot(gs[2])
    ax2.axis("off")
    ax2.text(0.05, 0.5,
             "Harder than 4-state: more capacity needed. Fixed table (seed 54321).",
             fontsize=10, transform=ax2.transAxes, va="center", color="#555555",
             fontstyle="italic")

    _save(fig, "multi_state_tracking")


# =====================================================================
#  Master runner
# =====================================================================

ALL_TASKS = [
    ("copy",                 diagram_copy),
    ("induction",            diagram_induction),
    ("associative",          diagram_associative),
    ("selective_copy",       diagram_selective_copy),
    ("needle",               diagram_needle),
    ("counting",             diagram_counting),
    ("parity",               diagram_parity),
    ("state_tracking",       diagram_state_tracking),
    ("copy_count",           diagram_copy_count),
    ("state_retrieve",       diagram_state_retrieve),
    ("selective_parity",     diagram_selective_parity),
    ("pattern_completion",   diagram_pattern_completion),
    ("mode",                 diagram_mode),
    ("sort",                 diagram_sort),
    ("reverse_copy",         diagram_reverse_copy),
    ("short_associative",    diagram_short_associative),
    ("compress",             diagram_compress),
    ("interleave",           diagram_interleave),
    ("multi_induction",      diagram_multi_induction),
    ("longest_run",          diagram_longest_run),
    ("noisy_copy",           diagram_noisy_copy),
    ("threshold",            diagram_threshold),
    ("skip_induction",       diagram_skip_induction),
    ("running_max",          diagram_running_max),
    ("token_transition",     diagram_token_transition),
    ("cumulative_sum",       diagram_cumulative_sum),
    ("multi_state_tracking", diagram_multi_state_tracking),
]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate mechanistic task diagrams")
    parser.add_argument("--tasks", nargs="*", default=None,
                        help="Specific tasks to generate (default: all)")
    args = parser.parse_args()

    task_map = dict(ALL_TASKS)
    names = args.tasks if args.tasks else [name for name, _ in ALL_TASKS]

    print(f"Generating {len(names)} task diagrams in {PLOT_DIR}/\n")
    for name in names:
        if name not in task_map:
            print(f"  SKIP unknown task: {name}")
            continue
        print(f"  [{name}]")
        task_map[name]()

    print(f"\nDone! {len(names)} diagrams saved to {PLOT_DIR}/")


if __name__ == "__main__":
    main()
