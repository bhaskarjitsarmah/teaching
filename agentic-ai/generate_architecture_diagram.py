"""
Generates the end-to-end Self-Evolving LLM Agent architecture diagram.
Run with: python generate_architecture_diagram.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe

# ── Colour palette ─────────────────────────────────────────────────────────────
C = {
    "bg":         "#0F1117",
    "phase1":     "#1A3A5C",
    "phase2":     "#1A4A2E",
    "phase3":     "#4A2A1A",
    "phase1_acc": "#2E7BCA",
    "phase2_acc": "#2ECA7B",
    "phase3_acc": "#CA6B2E",
    "box_dark":   "#1E1E2E",
    "box_mid":    "#2A2A3E",
    "symbolic":   "#5C3A1A",
    "symbolic_a": "#D4860A",
    "text_main":  "#EAEAEA",
    "text_sub":   "#AAAAAA",
    "text_sym":   "#F0C060",
    "arrow":      "#888888",
    "divider":    "#333350",
}


def box(ax, x, y, w, h, bg, radius=0.012, alpha=1.0, lw=0, edge="#00000000"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=bg, edgecolor=edge, linewidth=lw, alpha=alpha,
        zorder=3,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, size=9, color=None, weight="normal", ha="center", va="center", zorder=5):
    color = color or C["text_main"]
    ax.text(x, y, text, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, zorder=zorder, linespacing=1.4)


def arrow(ax, x1, y1, x2, y2, color=None, lw=1.5, style="->", zorder=4):
    color = color or C["arrow"]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                connectionstyle="arc3,rad=0.0"),
                zorder=zorder)


def curved_arrow(ax, x1, y1, x2, y2, rad=0.25, color=None, lw=1.8, zorder=4):
    color = color or C["arrow"]
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw,
                                connectionstyle=f"arc3,rad={rad}"),
                zorder=zorder)


def phase_header(ax, x, y, w, h, bg_col, acc_col, num, title, subtitle):
    box(ax, x, y, w, h, bg_col, radius=0.018, lw=1.5, edge=acc_col)
    # Pill badge
    badge_w, badge_h = 0.09, 0.028
    box(ax, x + 0.012, y + h - badge_h - 0.012, badge_w, badge_h, acc_col, radius=0.008)
    label(ax, x + 0.012 + badge_w / 2, y + h - badge_h / 2 - 0.012,
          num, size=7.5, color="white", weight="bold")
    label(ax, x + w / 2, y + h - 0.038, title, size=11.5,
          color=acc_col, weight="bold")
    label(ax, x + w / 2, y + h - 0.068, subtitle, size=7.5,
          color=C["text_sub"])


def component_box(ax, x, y, w, h, title, lines=None,
                  bg=None, title_color=None, sym=False):
    bg = bg or C["box_mid"]
    title_color = title_color or C["text_main"]
    ec = C["symbolic_a"] if sym else "#3A3A5A"
    box(ax, x, y, w, h, bg, radius=0.010, lw=1.2 if sym else 0.6, edge=ec)
    ty = y + h - 0.022
    label(ax, x + w / 2, ty, title, size=8.5,
          color=C["text_sym"] if sym else title_color, weight="bold")
    if lines:
        step = (h - 0.038) / (len(lines) + 0.5)
        for i, line in enumerate(lines):
            label(ax, x + w / 2, ty - 0.028 - i * step,
                  line, size=7.2, color=C["text_sub"])


# ── Canvas ─────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(20, 13))
fig.patch.set_facecolor(C["bg"])
ax.set_facecolor(C["bg"])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# ── Master title ───────────────────────────────────────────────────────────────
label(ax, 0.5, 0.965, "End-to-End Self-Evolving LLM Agent",
      size=17, color=C["text_main"], weight="bold")
label(ax, 0.5, 0.938, "Phase 1: Build  →  Phase 2: Evaluate  →  Phase 3: Evolve",
      size=9.5, color=C["text_sub"])

# thin divider line
ax.plot([0.04, 0.96], [0.926, 0.926], color=C["divider"], lw=0.8)

# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — BUILD  (left column)
# ═══════════════════════════════════════════════════════════════════════════════
P1_X, P1_Y, P1_W = 0.03, 0.04, 0.29
phase_header(ax, P1_X, P1_Y, P1_W, 0.875,
             C["phase1"], C["phase1_acc"],
             "PHASE 1", "BUILD", "Design & implement the ReAct agent")

cx = P1_X + 0.012
cw = P1_W - 0.024

# User Input
component_box(ax, cx, 0.795, cw, 0.055,
              "User Input",
              ["Natural language query from user"],
              bg=C["box_dark"])

arrow(ax, cx + cw / 2, 0.795, cx + cw / 2, 0.755, color=C["phase1_acc"])

# Stage 1 guardrail
component_box(ax, cx, 0.695, cw, 0.055,
              "Stage 1 — Input Guardrail  [Symbolic]",
              ["Regex / keyword rules — zero LLM cost",
               "Blocks jailbreaks, injections, off-topic"],
              bg=C["symbolic"], sym=True)

arrow(ax, cx + cw / 2, 0.695, cx + cw / 2, 0.655, color=C["phase1_acc"])

# Intent classifier
component_box(ax, cx, 0.600, cw, 0.050,
              "Intent Classifier  [Symbolic]",
              ["Pattern matching → MATH / WEATHER / BOTH / OFF_TOPIC"],
              bg=C["symbolic"], sym=True)

arrow(ax, cx + cw / 2, 0.600, cx + cw / 2, 0.558, color=C["phase1_acc"])

# ReAct loop
box(ax, cx, 0.430, cw, 0.165, "#162640", radius=0.012, lw=1.0, edge=C["phase1_acc"])
label(ax, cx + cw / 2, 0.582, "LangGraph  ReAct Loop",
      size=8.5, color=C["phase1_acc"], weight="bold")

# LLM node
lw2 = cw * 0.45
component_box(ax, cx + 0.008, 0.495, lw2, 0.055,
              "LLM Node",
              ["GPT-4o / Qwen / Llama", "Neural reasoning"],
              bg=C["box_dark"])

# Tool node
component_box(ax, cx + cw - lw2 - 0.008, 0.495, lw2, 0.055,
              "Tool Node  ⚙️  [Symbolic]",
              ["Arg validator (symbolic)", "calculator / get_weather"],
              bg=C["symbolic"], sym=True)

# bidirectional arrow between LLM ↔ Tool
mid_y = 0.522
arrow(ax, cx + 0.008 + lw2, mid_y + 0.008,
      cx + cw - lw2 - 0.008, mid_y + 0.008,
      color=C["phase1_acc"], style="-|>")
arrow(ax, cx + cw - lw2 - 0.008, mid_y - 0.008,
      cx + 0.008 + lw2, mid_y - 0.008,
      color=C["phase1_acc"], style="-|>")

label(ax, cx + cw / 2, 0.457, "Repeat until no tool calls",
      size=6.8, color=C["text_sub"])

arrow(ax, cx + cw / 2, 0.430, cx + cw / 2, 0.390, color=C["phase1_acc"])

# Stage 3 output guardrail
component_box(ax, cx, 0.330, cw, 0.055,
              "Stage 3 — Output Guardrail  [Symbolic]",
              ["Cross-verify LLM answer vs tool results",
               "Flags hallucinations without LLM"],
              bg=C["symbolic"], sym=True)

arrow(ax, cx + cw / 2, 0.330, cx + cw / 2, 0.288, color=C["phase1_acc"])

# Response
component_box(ax, cx, 0.228, cw, 0.055,
              "Response to User",
              ["Final answer + trustworthiness badge",
               "Tool trace + score breakdown expander"],
              bg=C["box_dark"])

# Langfuse push arrow (right side of phase 1)
arrow(ax, cx + cw, 0.515, 0.365, 0.515, color="#888888", lw=1.2)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — EVALUATE  (middle column)
# ═══════════════════════════════════════════════════════════════════════════════
P2_X, P2_Y, P2_W = 0.365, 0.04, 0.27
phase_header(ax, P2_X, P2_Y, P2_W, 0.875,
             C["phase2"], C["phase2_acc"],
             "PHASE 2", "EVALUATE", "Score & observe every turn")

cx2 = P2_X + 0.012
cw2 = P2_W - 0.024

# Production traffic
component_box(ax, cx2, 0.795, cw2, 0.055,
              "Production Traffic",
              ["Live user queries + agent responses",
               "Every turn is a data point"],
              bg=C["box_dark"])

arrow(ax, cx2 + cw2 / 2, 0.795, cx2 + cw2 / 2, 0.752, color=C["phase2_acc"])

# Scoring engine
component_box(ax, cx2, 0.655, cw2, 0.092,
              "Scoring Engine  [Code-Based]",
              ["compute_scores(current_turn_msgs)",
               "Per-tool: calculator_accuracy",
               "Per-tool: get_weather_accuracy",
               "Composite trustworthiness (0–1)",
               "3× guardrail pass/fail scores"],
              bg="#162E20")

arrow(ax, cx2 + cw2 / 2, 0.655, cx2 + cw2 / 2, 0.610, color=C["phase2_acc"])

# Langfuse
component_box(ax, cx2, 0.510, cw2, 0.095,
              "Langfuse  (Observability)",
              ["Trace per turn with unique trace_id",
               "LLM call spans + tool call spans",
               "All scores attached to trace",
               "Dashboard: latency, cost, quality"],
              bg="#162E20")

arrow(ax, cx2 + cw2 / 2, 0.510, cx2 + cw2 / 2, 0.468, color=C["phase2_acc"])

# Experience buffer
component_box(ax, cx2, 0.390, cw2, 0.073,
              "Experience Buffer",
              ["All (query, trace, reward) triplets",
               "Filter: low-score turns for training",
               "Filter: high-score turns for few-shot"],
              bg=C["box_dark"])

arrow(ax, cx2 + cw2 / 2, 0.390, cx2 + cw2 / 2, 0.348, color=C["phase2_acc"])

# Eval set
component_box(ax, cx2, 0.270, cw2, 0.073,
              "Eval Set (Held-Out)",
              ["20–30 test queries with expected",
               "tool calls & correct answers",
               "Used to gate prompt / model updates"],
              bg=C["box_dark"])

arrow(ax, cx2 + cw2 / 2, 0.270, cx2 + cw2 / 2, 0.228, color=C["phase2_acc"])

# Prompt optimizer (Phase 2 "RL today")
component_box(ax, cx2, 0.148, cw2, 0.075,
              "Prompt Optimizer  ✦ Viable Today",
              ["Pull low-score turns from Langfuse",
               "Meta-LLM rewrites system prompt",
               "A/B test → keep if score improves",
               "Repeat every K production turns"],
              bg="#1A2E18", title_color=C["phase2_acc"])

# right arrow to phase 3
arrow(ax, cx2 + cw2, 0.515, 0.685, 0.515, color="#888888", lw=1.2)
# down arrow to RL
arrow(ax, cx2 + cw2, 0.185, 0.685, 0.185, color="#888888", lw=1.2)


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — EVOLVE  (right column)
# ═══════════════════════════════════════════════════════════════════════════════
P3_X, P3_Y, P3_W = 0.685, 0.04, 0.28
phase_header(ax, P3_X, P3_Y, P3_W, 0.875,
             C["phase3"], C["phase3_acc"],
             "PHASE 3", "EVOLVE", "RL-based self-improvement loop")

cx3 = P3_X + 0.012
cw3 = P3_W - 0.024

# Reward function
component_box(ax, cx3, 0.780, cw3, 0.075,
              "Reward Function",
              ["compute_rl_reward() — single scalar",
               "0.50 × tool accuracy",
               "0.20 × tool arg guardrail",
               "0.20 × output guardrail",
               "0.10 × input guardrail"],
              bg="#2E1A0A")

arrow(ax, cx3 + cw3 / 2, 0.780, cx3 + cw3 / 2, 0.738, color=C["phase3_acc"])

# GRPO rollouts
component_box(ax, cx3, 0.638, cw3, 0.095,
              "GRPO Rollout Generation",
              ["Run 16–32 parallel agent rollouts",
               "Same query, different stochastic paths",
               "Reward difference = training signal",
               "OpenPipe ART / TRL backend"],
              bg="#2E1A0A")

arrow(ax, cx3 + cw3 / 2, 0.638, cx3 + cw3 / 2, 0.596, color=C["phase3_acc"])

# Open-source model + LoRA
component_box(ax, cx3, 0.490, cw3, 0.100,
              "Open-Source Model + LoRA",
              ["Qwen2.5-7B / Llama-3-8B",
               "(GPT-4o cannot be fine-tuned via API)",
               "LoRA: efficient weight updates",
               "vLLM inference server (ART backend)",
               "Checkpoint saved after each iteration"],
              bg="#2E1A0A")

arrow(ax, cx3 + cw3 / 2, 0.490, cx3 + cw3 / 2, 0.448, color=C["phase3_acc"])

# Updated agent
component_box(ax, cx3, 0.348, cw3, 0.095,
              "Updated Agent  (Self-Evolved)",
              ["Weights updated via GRPO",
               "Higher composite score over time",
               "Better tool selection & arg quality",
               "Fewer guardrail blocks"],
              bg="#2E1A0A")

# Feedback loop arrow (curved, back to Phase 1)
curved_arrow(ax, cx3 + cw3 / 2, 0.348,
             P1_X + P1_W / 2, 0.228,
             rad=-0.25, color=C["phase3_acc"], lw=1.8)
label(ax, 0.5, 0.09, "↺  retrained model replaces LLM node",
      size=7.5, color=C["phase3_acc"])

# Data flywheel arrow (curved, back to Phase 2 buffer)
curved_arrow(ax, cx3 + cw3 / 2, 0.440,
             P2_X + P2_W / 2, 0.390,
             rad=0.2, color="#888888", lw=1.4)
label(ax, 0.5, 0.036, "data flywheel: production traffic → experience buffer → training",
      size=7.2, color=C["text_sub"])

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_x, legend_y = 0.04, 0.040
items = [
    (C["phase1_acc"],  "Neural component"),
    (C["symbolic_a"],  "Symbolic / rule-based component"),
    (C["phase2_acc"],  "Evaluation & observability"),
    (C["phase3_acc"],  "RL training component"),
]
for i, (col, lbl) in enumerate(items):
    bx = legend_x + i * 0.22
    box(ax, bx, legend_y + 0.004, 0.012, 0.014, col, radius=0.003)
    label(ax, bx + 0.018, legend_y + 0.011, lbl,
          size=7.2, color=C["text_sub"], ha="left")

# ── Save ───────────────────────────────────────────────────────────────────────
out = "/Users/bhaskarjitsarmah/repo/teaching/agentic-ai/architecture_diagram.png"
plt.tight_layout(pad=0)
plt.savefig(out, dpi=180, bbox_inches="tight",
            facecolor=C["bg"], edgecolor="none")
plt.close()
print(f"Saved → {out}")
