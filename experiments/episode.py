"""Running one episode, and the records and files the experiment scripts share."""

import csv
import os.path as osp
import pathlib
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from typing import Literal, NotRequired, TypedDict, cast

import gymnasium as gym
import numpy as np
import torch

from cfg_loader import load
from schedulers import (
    RandomScheduler,
    RoundRobinScheduler,
    Scheduler,
    SJFCPScheduler,
    WeightedFairScheduler,
    make_scheduler,
)
from spark_sched_sim import SparkSchedSimEnv, metrics

# Each seed is one job sequence. Training uses seeds 42 to
# 42 + num_sequences * num_iterations - 1, so evaluation seeds are unseen
# while that product stays below 9958. Validation seeds are for choosing
# things (checkpoints, heuristic parameters), test seeds for reported results.
Split = Literal["val", "test"]
SPLIT_SEED_START: dict[Split, int] = {"val": 10_000, "test": 20_000}
MAX_SEEDS_PER_SPLIT = 10_000


def split_seeds(split: Split, num_seeds: int) -> range:
    """The first `num_seeds` seeds of `split`."""
    assert 1 <= num_seeds <= MAX_SEEDS_PER_SPLIT, f"num_seeds must be in [1, {MAX_SEEDS_PER_SPLIT}]"
    start = SPLIT_SEED_START[split]
    return range(start, start + num_seeds)


# Fixed simulator settings, never varied (ms of simulated time).
MOVING_DELAY_MS = 2000.0
WARMUP_DELAY_MS = 1000.0


class EnvConfig(TypedDict):
    """Settings passed to `SparkSchedSimEnv`."""
    num_executors: int
    job_arrival_cap: int
    interarrival_ms: tuple[float, float]
    query_sizes: list[str] | None
    moving_delay: float
    warmup_delay: float
    data_sampler_cls: str
    render_mode: NotRequired[str]


@dataclass(frozen=True)
class EnvArgs:
    """Workload settings that vary between experiments."""
    num_executors: int = 50
    job_arrival_cap: int = 200
    """number of jobs per episode"""
    interarrival_s: tuple[float, float] = (16.7, 16.7)
    """range (min, max) of the mean interarrival time, drawn uniformly per episode. 16.7 s is about
    87% load under fair (see `measure_load.py`). (15.6, 27.8) is the mixed workload, (0, 0) is batched."""
    query_sizes: list[str] | None = None
    """input sizes to sample jobs from (default: all 7). The batched workload uses 2g 5g 10g 20g 50g 100g."""

    def to_env_cfg(self) -> EnvConfig:
        return {
            "num_executors": self.num_executors,
            "job_arrival_cap": self.job_arrival_cap,
            "interarrival_ms": (self.interarrival_s[0] * 1e3, self.interarrival_s[1] * 1e3),
            "query_sizes": self.query_sizes,
            "moving_delay": MOVING_DELAY_MS,
            "warmup_delay": WARMUP_DELAY_MS,
            "data_sampler_cls": "TPCHDataSampler",
        }


@dataclass(frozen=True)
class EpisodeResult:
    """Outcome of running one scheduler on one job sequence (seed).
    Times ending in `_s` are simulated seconds.
    """
    scheduler: str
    seed: int
    avg_jct_s: float
    p50_jct_s: float
    p90_jct_s: float
    max_jct_s: float
    num_jobs: int
    makespan_s: float
    num_decisions: int
    mean_decision_ms: float
    p99_decision_ms: float
    mean_event_gap_ms: float
    p50_event_gap_ms: float


@dataclass(frozen=True)
class EpisodeTrace:
    """Per-decision data of one episode, for distributions (Figure 15b)."""
    decision_ms: np.ndarray
    event_gap_ms: np.ndarray


@dataclass(frozen=True)
class EpisodeTask:
    """One unit of work: run `scheduler` on the job sequence given by `seed`."""
    scheduler: str
    env_cfg: EnvConfig
    seed: int


def write_traces(path: str | pathlib.Path, results: list[EpisodeResult], traces: list[EpisodeTrace]) -> None:
    """Save traces as one .npz, concatenated per scheduler under the keys
    <scheduler>/decision_ms and <scheduler>/event_gap_ms.
    """
    arrays: dict[str, list[np.ndarray]] = {}
    for r, t in zip(results, traces):
        arrays.setdefault(f"{r.scheduler}/decision_ms", []).append(t.decision_ms)
        arrays.setdefault(f"{r.scheduler}/event_gap_ms", []).append(t.event_gap_ms)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in arrays.items()})


def write_results(path: str | pathlib.Path, results: list[EpisodeResult]) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[fld.name for fld in fields(EpisodeResult)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)


def read_results(path: str | pathlib.Path) -> list[EpisodeResult]:
    converters: dict[str, type] = {}
    for fld in fields(EpisodeResult):
        assert isinstance(fld.type, type), f"{fld.name}: annotation is not a class"
        converters[fld.name] = fld.type
    with open(path, newline="") as f:
        return [
            EpisodeResult(**{k: converters[k](v) for k, v in row.items()})
            for row in csv.DictReader(f)
        ]


def build_scheduler(name: str, num_executors: int) -> Scheduler:
    """Scheduler names:
    fifo, fair, random, sjf_cp,
    naive_wfair (weighted fair with alpha = 1),
    wfair:<alpha> (weighted fair, e.g. wfair:-1.0),
    decima[:path/to/model.pt] (defaults to the pretrained model shipped with
    the repo).
    """
    if name == "fifo":
        return RoundRobinScheduler(num_executors, dynamic_partition=False)
    if name == "fair":
        return RoundRobinScheduler(num_executors, dynamic_partition=True)
    if name == "random":
        return RandomScheduler()
    if name == "sjf_cp":
        return SJFCPScheduler(num_executors)
    if name == "naive_wfair":
        return WeightedFairScheduler(num_executors, alpha=1.0)
    if name.startswith("wfair:"):
        return WeightedFairScheduler(num_executors, alpha=float(name.split(":", 1)[1]))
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


def run_episode(
    task: EpisodeTask, on_reset: Callable[[SparkSchedSimEnv], None] | None = None
) -> tuple[EpisodeResult, EpisodeTrace]:
    """Run one episode to the end. `on_reset` is called on the simulator after
    reset, before the first decision (e.g. to instrument it).
    """
    seed_scheduler_rngs(task.seed)
    scheduler = build_scheduler(task.scheduler, task.env_cfg["num_executors"])

    env: gym.Env = gym.make("spark_sched_sim:SparkSchedSimEnv-v0", env_cfg=task.env_cfg)
    if scheduler.env_wrapper_cls:
        env = scheduler.env_wrapper_cls(env)

    obs, _ = env.reset(seed=task.seed, options=None)
    sim = cast(SparkSchedSimEnv, env.unwrapped)
    if on_reset:
        on_reset(sim)
    terminated = truncated = False
    decision_times: list[float] = []
    # simulated time (ms) of each decision. The clock does not move during a
    # scheduling round, so decisions in one round share a time.
    sim_times: list[float] = []

    while not (terminated or truncated):
        sim_times.append(sim.wall_time)
        t0 = time.perf_counter()
        action, _ = scheduler.schedule(obs)
        decision_times.append(time.perf_counter() - t0)
        obs, _, terminated, truncated, _ = env.step(action)
    env.close()

    # job durations are in ms of simulated time, report seconds
    durations = np.array(metrics.job_durations(sim)) * 1e-3
    decision_ms = np.array(decision_times) * 1e3
    event_gap_ms = np.diff(np.unique(sim_times))

    result = EpisodeResult(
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
        mean_event_gap_ms=float(event_gap_ms.mean()),
        p50_event_gap_ms=float(np.median(event_gap_ms)),
    )
    return result, EpisodeTrace(decision_ms=decision_ms, event_gap_ms=event_gap_ms)
