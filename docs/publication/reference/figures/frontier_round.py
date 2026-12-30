"""Render first-round error counts using the aggregate Frontier ledger only."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
INK = "#18364b"
MUTED = "#49657a"
COLORS = LinearSegmentedColormap.from_list("delta", ["#ffd7bc", "#f5f7fa", "#9cdecf"])
ROWS = [
    ("B2", "B2"),
    ("decoder", "Older decoder"),
    ("history", "Older history"),
    ("combined", "Older decoder + history"),
    ("boosted", "Older boosted"),
    ("entropy", "Scaled entropy"),
    ("legacy_entropy", "Legacy entropy"),
    ("C1a", "C1a    Ordinary, by record"),
    ("C1b", "C1b    Ordinary, by description"),
    ("C1c", "C1c    Hierarchy, by record"),
    ("C1d", "C1d    Hierarchy, by description"),
    ("C4_presence", "C4      Pool coverage only"),
    ("C4", "C4      Two stages"),
    ("pair_control", "Pair ranking control"),
    ("C6", "C6      Budget weighting"),
    *((f"C1{c}+C4+C6", f"C1{c} + C4 + C6") for c in "abcd"),
]


def export_table(data: dict) -> None:
    """Keep record counts and B2 comparisons explicit for each coder, ranking and policy."""
    fields = [
        "tp", "fp", "fn", "tn", "capture", "precision", "accepted_accuracy", "accuracy", "single", "single_once",
        "distinct_errors", "descriptions", "gained", "lost", "random_tie_caught", "additional_precision",
    ]
    sources = {"ordinary": dict(queues=data["ordinary"], errors=data["errors"]), **data["own"]}
    with (HERE.parent / "frontier_round.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        header = ["coder", "ranking", "policy", "review_percent", "reviews", "errors", "delta_vs_B2_row"]
        writer.writerow([*header, *fields])
        for coder, record in sources.items():
            queues = record["queues"]
            for name, policies in queues.items():
                for policy, budgets in policies.items():
                    for pct in data["budgets"]:
                        entry = budgets[str(pct)]
                        k = entry["tp"] + entry["fp"]
                        delta = entry["tp"] - queues["B2"]["row"][str(pct)]["tp"]
                        if k != data["rows"] - (100 - pct) * data["rows"] // 100:
                            raise ValueError("Inconsistent review count.")
                        writer.writerow([coder, name, policy, pct, k, record["errors"], delta, *map(entry.get, fields)])


def main() -> None:
    """Compare three referral policies on the same ordinary errors at each review share."""
    data = json.loads((HERE.parent / "frontier_round.json").read_text())
    export_table(data)
    adaptive = data["sensitivity"]["adaptive_tie_range"]
    scores = data["ordinary"]
    fig = plt.figure(figsize=(13, 10.1), facecolor="white")
    fig.text(0.035, 0.944, "Ordinary Frontier errors sent to review", fontsize=22, weight="bold", color=INK)
    fig.text(0.035, 0.906, f'{data["errors"]:,} coding errors across {data["rows"]:,} test records. '
             "Green cells catch more than the B2 record queue at the same budget. Orange cells catch fewer.",
             color=MUTED, fontsize=11)
    for col, (policy, label) in enumerate((
        ("row", "Record queue"), ("distinct", "C2 · Distinct first"), ("adaptive", "C2 · Adaptive median"),
    )):
        x = 0.28 + 0.238 * col
        fig.text(x + 0.109, 0.85, label, fontsize=13, ha="center", color=INK, weight="bold")
        for j, p in enumerate(("5", "10", "20")):
            left = x + j * 0.073
            fig.text(left + 0.036, 0.816, f"{p}%", color=MUTED, fontsize=11, ha="center")
            ref = scores["B2"]["row"][p]["tp"]
            for i, (name, title) in enumerate(ROWS):
                y = 0.786 - 0.035 * i - sum(0.009 for cut in (1, 7, 11, 13, 15) if i >= cut)
                if col == 0 and j == 0:
                    fig.text(0.035, y, title, fontsize=10.6, va="center", color=INK, weight="bold" if i == 0 else None)
                count = scores[name][policy][p]["tp"]
                if policy == "adaptive":
                    if name not in adaptive:
                        fig.text(left + 0.036, y, "—", fontsize=11, color=MUTED, va="center", ha="center")
                        continue
                    count = adaptive[name][p][1]
                shift = (count - ref) / ref
                color = COLORS(0.5 + max(-0.5, min(0.5, 1.5 * shift)))
                fig.add_artist(plt.Rectangle((left, y - 0.016), 0.0715, 0.032, color=color, lw=0))
                fig.text(left + 0.036, y, f"{count:,.0f}", fontsize=11, color=INK, va="center", ha="center",
                         weight="bold" if i == 0 else None)
    fig.text(0.035, 0.057, "Adaptive review assumes immediate, accurate feedback. Values are rounded medians "
             "over 50 tie shuffles. Dashes indicate no shuffle test.", fontsize=10.5, color=MUTED)
    fig.text(0.035, 0.031, "The first two panels use fixed tie order. B2 uses the current replay. "
             "Every inspection counts. Shading saturates at a one-third difference.", fontsize=10.5, color=MUTED)
    fig.savefig(HERE / "frontier_round.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
