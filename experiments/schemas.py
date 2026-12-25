"""Typed records shared by the experiment scripts."""

import csv
import pathlib
from dataclasses import asdict, dataclass, fields
from typing import NotRequired, TypedDict

# Fixed simulator settings, never varied (ms of simulated time).
MOVING_DELAY_MS = 2000.0
WARMUP_DELAY_MS = 1000.0
DATA_SAMPLER_CLS = "TPCHDataSampler"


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
    job_arrival_cap: int = 50
    """number of jobs per episode"""
    job_arrival_rate: float = 4.0e-5
    """jobs per ms of simulated time (4e-5 is a 25 s mean interarrival time)"""

    def to_env_cfg(self) -> EnvConfig:
        return {
            "num_executors": self.num_executors,
            "job_arrival_cap": self.job_arrival_cap,
            "job_arrival_rate": self.job_arrival_rate,
            "moving_delay": MOVING_DELAY_MS,
            "warmup_delay": WARMUP_DELAY_MS,
            "data_sampler_cls": DATA_SAMPLER_CLS,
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
