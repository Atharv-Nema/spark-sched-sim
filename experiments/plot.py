"""
Figures from experiment outputs. Run from the repo root, for example:
    python -m experiments.plot cdf results/heuristics_test_50exec_200jobs_6e-5.csv
    python -m experiments.plot bar results/heuristics_test_50exec_200jobs_6e-5.csv
    python -m experiments.plot latency results/latency_test.npz
    python -m experiments.plot learning-curve results/curve_seed1.csv results/curve_seed2.csv
Figures are saved to figures/<input name>_<kind>.pdf unless --out is given.
"""

import csv
import os.path as osp
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro
from matplotlib.axes import Axes
from scipy import stats

from .episode import EpisodeResult, read_results

# Each scheduler keeps the same colour and line style in every figure.
# Colours are the validated categorical palette in fixed order. Line styles
# are a second encoding, so curves stay distinguishable without colour.
LineStyle = str | tuple[int, tuple[int, ...]]
SCHEDULER_STYLE: dict[str, tuple[str, str, LineStyle]] = {
    # name prefix: (label, colour, line style)
    "decima": ("Decima", "#257de0", "-"),
    "fair": ("Fair", "#f47230", "--"),
    "wfair": ("Tuned weighted fair", "#00b894", "-."),
    "naive_wfair": ("Naive weighted fair", "#f2a600", ":"),
    "sjf_cp": ("SJF-CP", "#ee7fac", (0, (5, 1))),
    "fifo": ("FIFO", "#008a17", (0, (3, 1, 1, 1, 1, 1))),
    "random": ("Random", "#6a4ce2", (0, (1, 3))),
}
# schedulers not listed above (e.g. future encoder variants) until given a style
FALLBACK_COLOURS = ["#ec4647"]
# order in legends and bar charts: worst-to-best roughly as in the paper
DISPLAY_ORDER = ["fifo", "sjf_cp", "naive_wfair", "fair", "wfair", "decima", "random"]


def style_key(name: str) -> str:
    """Map a scheduler name such as 'wfair:-0.2' or 'decima:m.pt' to its style key."""
    if name.startswith("wfair:"):
        return "wfair"
    return name.split(":", 1)[0]


def label(name: str) -> str:
    key = style_key(name)
    if key not in SCHEDULER_STYLE:
        return name
    text = SCHEDULER_STYLE[key][0]
    # keep alpha visible for weighted fair, and the checkpoint for Decima
    if key == "wfair":
        text += f" (α = {name.split(':', 1)[1]})"
    elif ":" in name:
        text += f" ({osp.basename(name.split(':', 1)[1])})"
    return text


def style(name: str, i: int) -> tuple[str, LineStyle]:
    key = style_key(name)
    if key in SCHEDULER_STYLE:
        _, colour, ls = SCHEDULER_STYLE[key]
        return colour, ls
    return FALLBACK_COLOURS[i % len(FALLBACK_COLOURS)], "-"


def ordered(names: Sequence[str]) -> list[str]:
    rank = {k: i for i, k in enumerate(DISPLAY_ORDER)}
    return sorted(names, key=lambda n: (rank.get(style_key(n), len(rank)), n))


def setup_axes(ax: Axes) -> None:
    """Recessive axes: no top or right spine, light horizontal grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, out: str) -> None:
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def default_out(inputs: Sequence[str], kind: str) -> str:
    stem = osp.splitext(osp.basename(inputs[0]))[0]
    return osp.join("figures", f"{stem}_{kind}.pdf")


def jct_by_scheduler(results: list[EpisodeResult]) -> dict[str, np.ndarray]:
    names = ordered(sorted({r.scheduler for r in results}))
    return {n: np.array([r.avg_jct_s for r in results if r.scheduler == n]) for n in names}


@dataclass(frozen=True)
class Cdf:
    """CDF over job sequences of average JCT, one curve per scheduler (Figure 9)."""

    csv: tyro.conf.Positional[str]
    """results CSV from experiments.evaluate"""
    out: str | None = None
    log_x: bool = False
    """log-scale x axis (useful when FIFO or SJF-CP build a backlog)"""

    def run(self) -> None:
        jct = jct_by_scheduler(read_results(self.csv))
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for i, (name, values) in enumerate(jct.items()):
            colour, ls = style(name, i)
            x = np.sort(values)
            y = np.arange(1, len(x) + 1) / len(x)
            ax.step(x, y, where="post", color=colour, linestyle=ls, linewidth=2, label=label(name))
        if self.log_x:
            ax.set_xscale("log")
        ax.set_xlabel("Average job completion time (s)")
        ax.set_ylabel("CDF over job sequences")
        ax.set_ylim(0, 1.02)
        setup_axes(ax)
        # outside the plot, so it never covers a curve
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        save(fig, self.out or default_out([self.csv], "cdf"))


@dataclass(frozen=True)
class Bar:
    """Mean average JCT per scheduler with 95% confidence intervals over seeds."""

    csv: tyro.conf.Positional[str]
    """results CSV from experiments.evaluate"""
    out: str | None = None
    normalise_to: str | None = None
    """divide each seed's JCT by this scheduler's on the same seed (e.g. fair)"""

    def run(self) -> None:
        results = read_results(self.csv)
        jct = jct_by_scheduler(results)
        if self.normalise_to:
            # pair seeds so each ratio compares the same job sequence
            seeds = {n: [r.seed for r in results if r.scheduler == n] for n in jct}
            ref = dict(zip(seeds[self.normalise_to], jct[self.normalise_to]))
            jct = {n: v / np.array([ref[s] for s in seeds[n]]) for n, v in jct.items()}

        names = list(jct)
        means = np.array([v.mean() for v in jct.values()])
        halves = np.array(
            [stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) for v in jct.values()]
        )
        fig, ax = plt.subplots(figsize=(5, 3.5))
        colours = [style(n, i)[0] for i, n in enumerate(names)]
        x = np.arange(len(names))
        ax.bar(x, means, width=0.6, color=colours, edgecolor="white", linewidth=2)
        ax.errorbar(x, means, yerr=halves, fmt="none", ecolor="#333333", capsize=3, linewidth=1)
        # value above the error bar, so the two never overlap
        for xi, m, h in zip(x, means, halves):
            ax.annotate(f"{m:.2f}" if self.normalise_to else f"{m:.0f}", (xi, m + h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, [label(n) for n in names], rotation=25, ha="right", fontsize=8)
        if self.normalise_to:
            ax.axhline(1.0, color="#999999", linewidth=0.8, zorder=0)
            ax.set_ylabel(f"Average JCT / {label(self.normalise_to)}")
        else:
            ax.set_ylabel("Average job completion time (s)")
        setup_axes(ax)
        save(fig, self.out or default_out([self.csv], "bar_norm" if self.normalise_to else "bar"))


@dataclass(frozen=True)
class Latency:
    """CDFs of decision latency and of simulated time between scheduling events
    (Figure 15b), from the .npz written by `experiments.evaluate --traces`.
    """

    npz: tyro.conf.Positional[str]
    """traces from experiments.evaluate --traces"""
    out: str | None = None
    scheduler: str = "decima"
    """whose decision latency to compare with the event gaps"""

    def run(self) -> None:
        data = np.load(self.npz)
        decision = data[f"{self.scheduler}/decision_ms"]
        gaps = data[f"{self.scheduler}/event_gap_ms"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for values, text, colour, ls in [
            (decision, f"{label(self.scheduler)} decision latency", "#257de0", "-"),
            (gaps, "Interval between scheduling events", "#f47230", "--"),
        ]:
            x = np.sort(values[values > 0])
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=colour,
                    linestyle=ls, linewidth=2, label=text)
        ax.set_xscale("log")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("CDF")
        ax.set_ylim(0, 1.02)
        setup_axes(ax)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        ratio = np.median(gaps) / np.median(decision)
        ax.set_title(f"Median event interval is {ratio:.0f}x the median decision time", fontsize=9)
        save(fig, self.out or default_out([self.npz], "latency"))


@dataclass(frozen=True)
class LearningCurve:
    """Average JCT against training iteration, mean over training runs with a
    band from the lowest to the highest run (Figure 15a). Each CSV is one
    training run with columns `iteration` and `avg_jct_s` (mean over the
    evaluation seeds at that snapshot).
    """

    csvs: tyro.conf.Positional[list[str]]
    """one CSV per training run"""
    out: str | None = None
    name: str = "Decima"
    """legend label for these runs"""
    baseline: float | None = None
    """draw a horizontal reference line at this JCT (e.g. tuned weighted fair)"""
    baseline_label: str = "Tuned weighted fair"

    def run(self) -> None:
        curves: list[dict[int, float]] = []
        for path in self.csvs:
            with open(path, newline="") as f:
                curves.append({int(r["iteration"]): float(r["avg_jct_s"]) for r in csv.DictReader(f)})
        # only iterations every run has, so the band is over the same runs
        iters = sorted(set.intersection(*(set(c) for c in curves)))
        y = np.array([[c[i] for i in iters] for c in curves])

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(iters, y.mean(axis=0), color="#257de0", linewidth=2,
                label=f"{self.name} (mean of {len(curves)} runs)")
        if len(curves) > 1:
            ax.fill_between(iters, y.min(axis=0), y.max(axis=0), color="#257de0", alpha=0.2,
                            linewidth=0, label="min to max over runs")
        if self.baseline is not None:
            ax.axhline(self.baseline, color="#f47230", linestyle="--", linewidth=2, label=self.baseline_label)
        ax.set_xlabel("Training iteration")
        ax.set_ylabel("Average job completion time (s)")
        setup_axes(ax)
        ax.legend(frameon=False, fontsize=8)
        save(fig, self.out or default_out(self.csvs, "learning_curve"))


Command = (
    Annotated[Cdf, tyro.conf.subcommand("cdf")]
    | Annotated[Bar, tyro.conf.subcommand("bar")]
    | Annotated[Latency, tyro.conf.subcommand("latency")]
    | Annotated[LearningCurve, tyro.conf.subcommand("learning-curve")]
)


def main() -> None:
    tyro.cli(Command).run()


if __name__ == "__main__":
    main()
