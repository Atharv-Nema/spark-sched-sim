"""Typed records shared by the experiment scripts."""

import csv
import pathlib
from dataclasses import asdict, dataclass, fields
from typing import Literal, NotRequired, TypedDict

import numpy as np

# Fixed simulator settings, never varied (ms of simulated time).
MOVING_DELAY_MS = 2000.0
WARMUP_DELAY_MS = 1000.0

DataSamplerCls = Literal["TPCHDataSampler", "BatchedTPCHDataSampler"]


class EnvConfig(TypedDict):
    """Settings passed to `SparkSchedSimEnv`."""
    num_executors: int
    job_arrival_cap: int
    # jobs per ms of simulated time
    job_arrival_rate: float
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
    job_arrival_rate: float = 6.0e-5
    """jobs per ms of simulated time (6e-5 is a 16.7 s mean interarrival time, about 87% load under fair, see `measure_load.py`)"""
    data_sampler_cls: DataSamplerCls = "TPCHDataSampler"
    """Poisson arrivals (TPCHDataSampler) or all jobs at time 0 (BatchedTPCHDataSampler)"""

    def to_env_cfg(self) -> EnvConfig:
        return {
            "num_executors": self.num_executors,
            "job_arrival_cap": self.job_arrival_cap,
            "job_arrival_rate": self.job_arrival_rate,
            "moving_delay": MOVING_DELAY_MS,
            "warmup_delay": WARMUP_DELAY_MS,
            "data_sampler_cls": self.data_sampler_cls,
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
