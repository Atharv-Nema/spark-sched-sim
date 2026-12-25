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
import random
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from typing import Literal, cast

import gymnasium as gym
import numpy as np
import torch
import tyro
from scipy import stats

from cfg_loader import load
from schedulers import RandomScheduler, RoundRobinScheduler, Scheduler, make_scheduler
from spark_sched_sim import SparkSchedSimEnv, metrics

from .schemas import EnvConfig, EpisodeResult, write_results

# Each seed is one job sequence. Training uses seeds 42 to
# 42 + num_sequences * num_iterations - 1, so evaluation seeds are unseen
# while that product stays below 9958. Validation seeds are for choosing
# things (checkpoints, heuristic parameters), test seeds for reported results.
Split = Literal["val", "test"]
SPLIT_SEED_START: dict[Split, int] = {"val": 10_000, "test": 20_000}
MAX_SEEDS_PER_SPLIT = 10_000

# Simulator constants, kept equal to the repo's configs (ms of simulated time).
MOVING_DELAY_MS = 2000.0
WARMUP_DELAY_MS = 1000.0


@dataclass(frozen=True)
class EvalArgs:
    """Evaluate schedulers on a fixed set of job-arrival sequences."""

    schedulers: list[str] = field(default_factory=lambda: ["fifo", "fair"])
    """fifo, fair, random, or decima[:path/to/model.pt]"""
    split: Split = "test"
    """val for choosing checkpoints or parameters, test for reported results"""
    num_seeds: int = 20
    """number of job sequences per scheduler"""
    num_executors: int = 10
    job_arrival_cap: int = 50
    """number of jobs per episode"""
    job_arrival_rate: float = 4.0e-5
    """jobs per ms of simulated time (4e-5 is a 25 s mean interarrival time)"""
    workers: int = 1
    """parallel episodes (use 1 when measuring decision latency)"""
    out: str | None = None
    """CSV path, None means results/eval_<split>_<time>.csv"""


@dataclass(frozen=True)
class EpisodeTask:
    """One unit of work: run `scheduler` on the job sequence given by `seed`."""
    scheduler: str
    env_cfg: EnvConfig
    seed: int


def build_scheduler(name: str, num_executors: int) -> Scheduler:
    """Scheduler names:
    fifo, fair, random, or decima[:path/to/model.pt] (defaults to the
    pretrained model shipped with the repo).
    """
    if name == "fifo":
        return RoundRobinScheduler(num_executors, dynamic_partition=False)
    if name == "fair":
        return RoundRobinScheduler(num_executors, dynamic_partition=True)
    if name == "random":
        return RandomScheduler()
    if name.startswith("decima"):
        _, _, path = name.partition(":")
        cfg = load(filename=osp.join("config", "decima_tpch.yaml"))
        agent_cfg = cfg["agent"] | {
            "num_executors": num_executors,
            "state_dict_path": path or osp.join("models", "decima", "model.pt"),
        }
        return make_scheduler(agent_cfg)
    raise ValueError(f"unknown scheduler '{name}'")


def seed_scheduler_rngs(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_episode(task: EpisodeTask) -> EpisodeResult:
    seed_scheduler_rngs(task.seed)
    scheduler = build_scheduler(task.scheduler, task.env_cfg["num_executors"])

    env: gym.Env = gym.make("spark_sched_sim:SparkSchedSimEnv-v0", env_cfg=task.env_cfg)
    if scheduler.env_wrapper_cls:
        env = scheduler.env_wrapper_cls(env)

    obs, _ = env.reset(seed=task.seed, options=None)
    terminated = truncated = False
    decision_times: list[float] = []

    while not (terminated or truncated):
        t0 = time.perf_counter()
        action, _ = scheduler.schedule(obs)
        decision_times.append(time.perf_counter() - t0)
        obs, _, terminated, truncated, _ = env.step(action)

    # job durations are in ms of simulated time, report seconds
    durations = np.array(metrics.job_durations(env)) * 1e-3
    decision_ms = np.array(decision_times) * 1e3
    sim = cast(SparkSchedSimEnv, env.unwrapped)
    env.close()

    return EpisodeResult(
        scheduler=task.scheduler,
        seed=task.seed,
        avg_jct_s=float(durations.mean()),
        p50_jct_s=float(np.percentile(durations, 50)),
        p90_jct_s=float(np.percentile(durations, 90)),
        max_jct_s=float(durations.max()),
        num_jobs=len(durations),
        makespan_s=sim.wall_time * 1e-3,
        num_decisions=len(decision_ms),
        mean_decision_ms=float(decision_ms.mean()),
        p99_decision_ms=float(np.percentile(decision_ms, 99)),
    )


def summarise(results: list[EpisodeResult], sched_names: list[str]) -> None:
    print()
    print(f"{'scheduler':<12} {'avg JCT (s)':>22} {'mean decision (ms)':>20}")
    for name in sched_names:
        jct = np.array([r.avg_jct_s for r in results if r.scheduler == name])
        lat = np.array([r.mean_decision_ms for r in results if r.scheduler == name])
        # 95% confidence interval of the mean over seeds (t-distribution)
        half = stats.t.ppf(0.975, len(jct) - 1) * jct.std(ddof=1) / np.sqrt(len(jct))
        print(f"{name:<12} {jct.mean():>12.1f} +/- {half:<7.1f} {lat.mean():>20.3f}")


def main() -> None:
    args = tyro.cli(EvalArgs)

    env_cfg: EnvConfig = {
        "num_executors": args.num_executors,
        "job_arrival_cap": args.job_arrival_cap,
        "job_arrival_rate": args.job_arrival_rate,
        "moving_delay": MOVING_DELAY_MS,
        "warmup_delay": WARMUP_DELAY_MS,
        "data_sampler_cls": "TPCHDataSampler",
    }
    assert 2 <= args.num_seeds <= MAX_SEEDS_PER_SPLIT, (
        f"--num-seeds must be in [2, {MAX_SEEDS_PER_SPLIT}] (a confidence interval needs 2, "
        "and more would run into the next split's seeds)"
    )
    seed_start = SPLIT_SEED_START[args.split]
    seeds = range(seed_start, seed_start + args.num_seeds)
    tasks = [EpisodeTask(s, env_cfg, seed) for s in args.schedulers for seed in seeds]

    print(f"Env: {env_cfg}")
    print(f"Split: {args.split} (seeds {seeds.start} to {seeds.stop - 1})")
    print(f"Running {len(tasks)} episodes ({args.workers} workers)...", flush=True)
    results: list[EpisodeResult]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = pool.map(run_episode, tasks)
    else:
        results = [run_episode(t) for t in tasks]

    out = args.out or osp.join("results", f"eval_{args.split}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    write_results(out, results)

    summarise(results, args.schedulers)
    print(f"\nSaved {len(results)} rows to {out}")


if __name__ == "__main__":
    main()
