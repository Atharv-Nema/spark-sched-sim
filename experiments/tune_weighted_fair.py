"""
Tune weighted fair scheduling's alpha, as in the Decima paper (Section 7.1).
Sweeps alpha over a grid on the same seeds and reports:
- the best single alpha (tune on val, then evaluate on test).
- the per-seed oracle (best alpha per seed, as the paper seems to tune).
  This is an optimistic lower bound.
Run from the repo root:
    python -m experiments.tune_weighted_fair --split val --num-seeds 20
"""

import os
import os.path as osp
import time
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Annotated

import numpy as np
import tyro

from .evaluate import (
    MAX_SEEDS_PER_SPLIT,
    SPLIT_SEED_START,
    EpisodeTask,
    Split,
    run_episode,
)
from .schemas import EnvArgs, EpisodeResult, write_results


ALPHA_MIN, ALPHA_MAX, ALPHA_STEP = -2.0, 2.0, 0.1  # the paper's grid


@dataclass(frozen=True)
class TuneArgs:
    """Sweep weighted fair scheduling's alpha."""

    split: Split
    """job sequences to tune on (val for an honest baseline)"""
    num_seeds: int
    env: Annotated[EnvArgs, tyro.conf.OmitArgPrefixes] = EnvArgs()


def alpha_grid(lo: float, hi: float, step: float) -> list[float]:
    num = int(round((hi - lo) / step)) + 1
    return [round(lo + i * step, 6) for i in range(num)]


def alpha_of(result: EpisodeResult) -> float:
    return float(result.scheduler.split(":", 1)[1])


def report(results: list[EpisodeResult], alphas: list[float]) -> None:
    seeds = sorted({r.seed for r in results})
    # jct[a, s]: average JCT of alpha a on seed s
    index = {(alpha_of(r), r.seed): r.avg_jct_s for r in results}
    jct = np.array([[index[(a, s)] for s in seeds] for a in alphas])
    mean_jct = jct.mean(axis=1)

    print(f"\n{'alpha':>6} {'mean avg JCT (s)':>18}")
    for a, m in zip(alphas, mean_jct):
        print(f"{a:>6.1f} {m:>18.1f}")

    best = int(mean_jct.argmin())
    print(f"\nBest single alpha: {alphas[best]:g} (mean avg JCT {mean_jct[best]:.1f} s)")
    for name, a in [("alpha = 0 (equal shares)", 0.0), ("alpha = 1 (naive weighted fair)", 1.0)]:
        if a in alphas:
            print(f"  for comparison, {name}: {mean_jct[alphas.index(a)]:.1f} s")

    oracle = jct.min(axis=0)
    print(f"Per-seed oracle (paper's tuning): mean avg JCT {oracle.mean():.1f} s")


def main() -> None:
    args = tyro.cli(TuneArgs)
    assert 1 <= args.num_seeds <= MAX_SEEDS_PER_SPLIT
    env_cfg = args.env.to_env_cfg()

    seed_start = SPLIT_SEED_START[args.split]
    seeds = range(seed_start, seed_start + args.num_seeds)
    alphas = alpha_grid(ALPHA_MIN, ALPHA_MAX, ALPHA_STEP)
    tasks = [EpisodeTask(f"wfair:{a:g}", env_cfg, s) for a in alphas for s in seeds]

    print(f"Env: {env_cfg}")
    print(f"Split: {args.split} (seeds {seeds.start} to {seeds.stop - 1})")
    print(f"{len(alphas)} alphas x {len(seeds)} seeds = {len(tasks)} episodes...", flush=True)
    with Pool(os.cpu_count()) as pool:
        results: list[EpisodeResult] = [r for r, _ in pool.map(run_episode, tasks)]

    out = osp.join(
        "results", f"tune_wfair_{args.split}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    )
    write_results(out, results)
    report(results, alphas)
    print(f"\nSaved {len(results)} rows to {out}")


if __name__ == "__main__":
    main()
