"""
Evaluate schedulers on a fixed set of job-arrival sequences.
Every scheduler runs on exactly the same seeds, so each seed is the same
sequence of jobs for every scheduler. Results are written one row per
(scheduler, seed) to a CSV file, and a summary is printed.
Run from the repo root, for example:
    python -m experiments.evaluate --schedulers fifo fair --split val
Use --help to list all options.
Decision latency is wall-clock time spent inside `scheduler.schedule`. Measure
it with --workers 1, since parallel workers compete for the CPU.
"""

import os.path as osp
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Annotated

import numpy as np
import tyro
from scipy import stats

from .episode import (
    EnvArgs,
    EpisodeResult,
    EpisodeTask,
    EpisodeTrace,
    Split,
    run_episode,
    split_seeds,
    write_results,
    write_traces,
)


@dataclass(frozen=True)
class EvalArgs:
    """Evaluate schedulers on a fixed set of job-arrival sequences."""

    schedulers: list[str] = field(default_factory=lambda: ["fifo", "fair"])
    """fifo, fair, random, sjf_cp, naive_wfair, wfair:<alpha>, or decima[:path/to/model.pt]"""
    split: Split = "test"
    """val for choosing checkpoints or parameters, test for reported results"""
    num_seeds: int = 20
    """number of job sequences per scheduler"""
    env: Annotated[EnvArgs, tyro.conf.OmitArgPrefixes] = EnvArgs()
    workers: int = 1
    """parallel episodes (use 1 when measuring decision latency)"""
    out: str | None = None
    """CSV path, None means results/eval_<split>_<time>.csv"""
    traces: bool = False
    """also save per-decision latencies and event gaps to <out>.npz (Figure 15b)"""


def summarise(results: list[EpisodeResult], sched_names: list[str]) -> None:
    print()
    print(f"{'scheduler':<12} {'avg JCT (s)':>22} {'mean decision (ms)':>20} {'mean event gap (ms)':>20}")
    for name in sched_names:
        jct = np.array([r.avg_jct_s for r in results if r.scheduler == name])
        lat = np.array([r.mean_decision_ms for r in results if r.scheduler == name])
        gap = np.array([r.mean_event_gap_ms for r in results if r.scheduler == name])
        # 95% confidence interval of the mean over seeds (t-distribution)
        half = stats.t.ppf(0.975, len(jct) - 1) * jct.std(ddof=1) / np.sqrt(len(jct))
        print(f"{name:<12} {jct.mean():>12.1f} +/- {half:<7.1f} {lat.mean():>20.3f} {gap.mean():>20.0f}")


def main() -> None:
    args = tyro.cli(EvalArgs)

    env_cfg = args.env.to_env_cfg()
    assert args.num_seeds >= 2, "a confidence interval needs at least 2 seeds"
    seeds = split_seeds(args.split, args.num_seeds)
    tasks = [EpisodeTask(s, env_cfg, seed) for s in args.schedulers for seed in seeds]

    print(f"Env: {env_cfg}")
    print(f"Split: {args.split} (seeds {seeds.start} to {seeds.stop - 1})")
    print(f"Running {len(tasks)} episodes ({args.workers} workers)...", flush=True)
    outcomes: list[tuple[EpisodeResult, EpisodeTrace]]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            outcomes = pool.map(run_episode, tasks)
    else:
        outcomes = [run_episode(t) for t in tasks]
    results = [r for r, _ in outcomes]

    out = args.out or osp.join("results", f"eval_{args.split}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    write_results(out, results)
    if args.traces:
        write_traces(osp.splitext(out)[0] + ".npz", results, [t for _, t in outcomes])

    summarise(results, args.schedulers)
    print(f"\nSaved {len(results)} rows to {out}")


if __name__ == "__main__":
    main()
