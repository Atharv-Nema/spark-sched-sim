"""
Measure cluster load (arrival rate x mean work per job / executors) at several
mean interarrival times, to pick the rate giving about 85% load. Work per job
depends on the scheduler (work inflation), so it is measured by running one.
Example, trying mean gaps of 14, 16, 18 and 20 s between job arrivals:
    python -m experiments.measure_load --interarrivals-s 14 16 18 20
"""

import os
from dataclasses import dataclass, field, replace
from multiprocessing import Pool
from typing import Annotated, Any

import numpy as np
import tyro

from spark_sched_sim import SparkSchedSimEnv

from .evaluate import MAX_SEEDS_PER_SPLIT, SPLIT_SEED_START, EpisodeTask, Split, run_episode
from .schemas import EnvArgs


@dataclass(frozen=True)
class LoadArgs:
    """Measure cluster load at several arrival rates."""

    interarrivals_s: list[float] = field(default_factory=lambda: [14.0, 16.0, 18.0, 20.0, 22.0, 25.0])
    """mean interarrival times to try (seconds)"""
    scheduler: str = "fair"
    split: Split = "val"
    num_seeds: int = 10
    env: Annotated[EnvArgs, tyro.conf.OmitArgPrefixes] = EnvArgs()
    """job_arrival_rate is ignored (set from interarrivals_s)"""


def work_per_job_s(task: EpisodeTask) -> float:
    """Mean executor-seconds of task work per job in one episode."""
    # every sampled task duration is executor time spent on a task
    total_work_ms = 0.0

    def count_work(sim: SparkSchedSimEnv) -> None:
        sample = sim.data_sampler.task_duration

        def counting_sample(*args: Any) -> float:
            nonlocal total_work_ms
            duration: float = sample(*args)
            total_work_ms += duration
            return duration

        sim.data_sampler.task_duration = counting_sample  # type: ignore[method-assign]

    result, _ = run_episode(task, on_reset=count_work)
    return total_work_ms * 1e-3 / result.num_jobs


def main() -> None:
    args = tyro.cli(LoadArgs)
    assert 1 <= args.num_seeds <= MAX_SEEDS_PER_SPLIT
    seed_start = SPLIT_SEED_START[args.split]
    seeds = range(seed_start, seed_start + args.num_seeds)
    tasks = [
        EpisodeTask(args.scheduler, replace(args.env, job_arrival_rate=1e-3 / ia).to_env_cfg(), s)
        for ia in args.interarrivals_s
        for s in seeds
    ]
    print(f"{args.scheduler}, {args.env.num_executors} executors, {args.env.job_arrival_cap} jobs, "
          f"{args.split} seeds {seeds.start} to {seeds.stop - 1}", flush=True)
    with Pool(os.cpu_count()) as pool:
        work: list[float] = pool.map(work_per_job_s, tasks)

    print(f"\n{'gap (s)':>8} {'rate (/ms)':>11} {'work/job (s)':>13} {'load':>6}")
    for i, ia in enumerate(args.interarrivals_s):
        # pool.map keeps task order: one block of seeds per interarrival time
        w = float(np.mean(work[i * len(seeds) : (i + 1) * len(seeds)]))
        load = w / (ia * args.env.num_executors)
        print(f"{ia:>8g} {1e-3 / ia:>11.3g} {w:>13.0f} {load:>6.2f}")


if __name__ == "__main__":
    main()
