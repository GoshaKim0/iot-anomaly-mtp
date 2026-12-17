"""Draws docs/architecture.png (the system design slide).

    python tools/draw_architecture.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1f2933"
MUTED = "#52606d"
ZONES = {"edge": "#e3f2fd", "stream": "#e8f5e9", "model": "#fff3e0", "ops": "#f3e5f5"}
EDGES = {"edge": "#1e6fb8", "stream": "#2e7d32", "model": "#c46a00", "ops": "#7b3fa0"}


def box(ax, x, y, w, h, title, lines, zone):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=ZONES[zone], ec=EDGES[zone], lw=2))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=13,
            fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.72, "\n".join(lines), ha="center", va="top", fontsize=10.5,
            color=MUTED, linespacing=1.35)


def arrow(ax, p, q, label="", rad=0.0, dashed=False, off=(0, 0.14)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18, lw=1.8, color=INK,
                                 connectionstyle=f"arc3,rad={rad}",
                                 linestyle="--" if dashed else "-", shrinkA=4, shrinkB=4))
    if label:
        mx, my = (p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1]
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.1)
    ax.axis("off")

    box(ax, 0.3, 5.3, 2.9, 2.4, "Factory sensors", ["3 machines (simulated)", "temperature, humidity,", "sound per item"], "edge")
    box(ax, 4.0, 5.3, 2.9, 2.4, "MQTT broker", ["Eclipse Mosquitto", "QoS 1, session kept", "factory/line1/sensors"], "edge")
    box(ax, 7.7, 5.0, 3.6, 3.0, "Stream processor", ["schema validation", "stuck-sensor guard", "micro-batch 100 / 0.5 s",
                                                     "retry with backoff", "PSI drift check"], "stream")
    box(ax, 12.2, 5.3, 3.5, 2.4, "Model API (REST)", ["Flask + gunicorn", "POST /v1/predict", "score, flag, main sensor"], "model")

    box(ax, 7.7, 1.2, 3.6, 2.5, "Storage", ["SQLite (WAL)", "readings, alerts,", "quality issues, drift checks"], "stream")
    box(ax, 12.2, 1.2, 3.5, 2.5, "Model registry", ["models/v1, v2, ...", "CURRENT pointer", "hot reload, rollback"], "model")
    box(ax, 4.0, 1.2, 2.9, 2.5, "Dashboard", ["live charts, alert feed,", "drift status, KPIs", "for the line operator"], "ops")
    box(ax, 0.3, 1.2, 2.9, 2.5, "Monitoring", ["Prometheus scrapes", "/metrics of API and", "processor (optional)"], "ops")

    arrow(ax, (3.2, 6.5), (4.0, 6.5), "JSON")
    arrow(ax, (6.9, 6.5), (7.7, 6.5), "subscribe")
    arrow(ax, (11.3, 6.9), (12.2, 6.9), "batch")
    arrow(ax, (12.2, 6.1), (11.3, 6.1), "scores", off=(0, -0.42))
    arrow(ax, (9.5, 5.0), (9.5, 3.7), "write", off=(0.45, -0.1))
    arrow(ax, (13.95, 3.7), (13.95, 5.3), "load", off=(0.4, -0.1))
    arrow(ax, (7.7, 2.45), (6.9, 2.45), "read")
    arrow(ax, (11.3, 1.7), (12.2, 1.7), "retrain\n(human)", dashed=True, off=(0, 0.1))

    for i, (z, name) in enumerate([("edge", "ingestion"), ("stream", "processing"), ("model", "model service"), ("ops", "operations")]):
        x = 0.3 + i * 2.6
        ax.add_patch(FancyBboxPatch((x, 0.35), 0.35, 0.3, boxstyle="round,pad=0.02", fc=ZONES[z], ec=EDGES[z], lw=1.5))
        ax.text(x + 0.5, 0.5, name, va="center", fontsize=11, color=INK)
    ax.text(15.7, 0.5, "one docker compose file; dashed = on demand", ha="right", va="center", fontsize=11, color=MUTED)
    fig.savefig("docs/architecture.png", dpi=150, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
