"""
Evaluate every training snapshot on unseen job sequences. Writes the mean JCT
per iteration to <out> (plot it with `experiments.plot learning-curve`) and the
per-seed results to <out stem>_episodes.csv. For example:
    python -m experiments.learning_curve artifacts/snapshots --out results/curve_run1.csv
"""

import csv
import os
import os.path as osp
import pathlib
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Annotated

import numpy as np
import torch
import tyro

from .episode import EnvArgs, EpisodeResult, EpisodeTask, Split, run_episode, split_seeds, write_results


@dataclass(frozen=True)
class CurveArgs:
    """Evaluate training snapshots on unseen job sequences."""

    snapshots_dir: tyro.conf.Positional[str]
    out: str
    """learning-curve CSV path"""
    split: Split = "val"
    num_seeds: int = 10
    env: Annotated[EnvArgs, tyro.conf.OmitArgPrefixes] = EnvArgs()
    """must match the training environment"""
    workers: int = os.cpu_count() or 1


def single_thread() -> None:
    # many workers each using all cores for torch is much slower than one each
    torch.set_num_threads(1)


def snapshot_iterations(snapshots_dir: str) -> list[int]:
    return sorted(int(d) for d in os.listdir(snapshots_dir) if d.isdigit())


def main() -> None:
    args = tyro.cli(CurveArgs)
    seeds = split_seeds(args.split, args.num_seeds)
    iterations = snapshot_iterations(args.snapshots_dir)
    env_cfg = args.env.to_env_cfg()
    tasks = [
        EpisodeTask(f"decima:{osp.join(args.snapshots_dir, str(it), 'model.pt')}", env_cfg, s)
        for it in iterations
        for s in seeds
    ]
    print(f"{len(iterations)} snapshots x {len(seeds)} {args.split} seeds = {len(tasks)} episodes...",
          flush=True)
    with Pool(args.workers, initializer=single_thread) as pool:
        results: list[EpisodeResult] = [r for r, _ in pool.map(run_episode, tasks)]

    out = pathlib.Path(args.out)
    write_results(out.with_name(f"{out.stem}_episodes.csv"), results)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "avg_jct_s"])
        for i, it in enumerate(iterations):
            # pool.map keeps task order: one block of seeds per snapshot
            block = results[i * len(seeds) : (i + 1) * len(seeds)]
            writer.writerow([it, float(np.mean([r.avg_jct_s for r in block]))])
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
