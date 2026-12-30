"""Draw the separate frozen populations and their matched referral budgets from aggregate counts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE = "#176AAB"
TEAL = "#007D70"
SLATE = "#62768B"
INK = "#162C42"
ORANGE = "#B25512"


def ledger(name: str) -> dict:
    """Load aggregate measurements only."""
    return json.loads((HERE.parent / f"frontier_{name}.json").read_text())


def main() -> None:
    """Compare error capture and false positives with and without a shared test population."""
    decoder = ledger("b2_test")
    council = ledger("entropy")
    panels = [
        ("Decoder test", "76,929 records", [
            ("B2", BLUE, decoder["b2"]),
            ("Older detector", SLATE, decoder["ordinary"]),
            ("Older entropy", ORANGE, decoder["ordinary_entropy"]),
        ]),
        ("Council test", "31,031 records", [
            ("Pooled entropy", TEAL, council["test"]["pooled"]),
            ("Mean entropy", SLATE, council["test"]["mean"]),
            ("Primary entropy", ORANGE, council["test"]["primary"]),
        ]),
        ("Shared test subset", "508 records", [
            ("B2", BLUE, council["paired"]["b2"]),
            ("Pooled entropy", TEAL, council["paired"]["pooled"]),
            ("Older detector", SLATE, decoder["paired_ordinary"]),
        ]),
    ]
    fig = plt.figure(figsize=(12, 8.4), facecolor="white")
    fig.text(0.035, 0.946, "How many coding errors reach review?", color=INK, fontsize=22, weight="bold")
    fig.text(0.035, 0.902, "Bars show the share of coding errors flagged. FP counts correct answers sent for review.",
             color=SLATE, fontsize=12)
    for col, budget in enumerate(("10", "20")):
        x = 0.239 + col * 0.388
        fig.text(x, 0.833, f"{budget}% reviewed", color=INK, fontsize=15, weight="bold")
        fig.text(x + 0.335, 0.833, "FP", color=SLATE, fontsize=11, ha="right")
        for i, (name, sample, rows) in enumerate(panels):
            y = 0.77 - i * 0.243
            if col == 0:
                fig.text(0.035, y, name, fontsize=13, color=INK, weight="bold")
                fig.text(0.239, y, sample, fontsize=11, color=SLATE)
                fig.add_artist(plt.Line2D([0.035, 0.963], [y + 0.039] * 2, color="#D6DEE5", lw=1))
            for j, (label, color, item) in enumerate(rows):
                yy = y - 0.039 - 0.055 * j
                if col == 0:
                    fig.text(0.035, yy, label, fontsize=12, color=INK, va="center")
                point = item[budget]
                rate = point["capture"]
                for width, fill in ((1.0, "#EAF0F5"), (rate, color)):
                    fig.add_artist(plt.Rectangle((x, yy - 0.009), 0.116 * width, 0.018, color=fill, lw=0))
                fig.text(x + 0.128, yy, f"{rate:.1%}", va="center", color=color, fontsize=12, weight="bold")
                fig.text(x + 0.197, yy, f'{point["tp"]:,}/{item["errors"]:,}', va="center", color=INK, fontsize=10)
                fig.text(x + 0.335, yy, f'{point["fp"]:,}', va="center", color=INK, fontsize=11, ha="right")
    fig.text(0.035, 0.062, "Only the bottom panel compares B2 and council on identical records. "
             "One description accounts for 216 of the 508.", color=INK, fontsize=10.7)
    fig.text(0.035, 0.029, "Council scores use member 1’s codes. The older detector uses decoder and historical evidence.",
             color=SLATE, fontsize=10.7)
    fig.savefig(HERE / "frontier_referrals.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
