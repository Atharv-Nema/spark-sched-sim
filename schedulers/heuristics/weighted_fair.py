from typing import Any

import numpy as np

from ..scheduler import Scheduler
from .utils import find_stage, idle_action, job_remaining_work, preprocess_obs


class WeightedFairScheduler(Scheduler):
    """Weighted fair scheduling from the Decima paper (Section 7.1).
    Fair scheduling where job i's cap is ceil(N * T_i^alpha / sum_j T_j^alpha),
    with T_i its estimated remaining work. Otherwise identical to
    `RoundRobinScheduler(dynamic_partition=True)`.
    Differences from the paper: T_i is remaining, not total, work. Jobs with
    no unstarted tasks get no share (so alpha = 0 can differ slightly from fair).
    """

    def __init__(self, num_executors: int, alpha: float) -> None:
        self.name = f"WeightedFair(alpha={alpha:g})"
        self.num_executors = num_executors
        self.alpha = alpha
        self.env_wrapper_cls = None

    def executor_caps(self, job_work: np.ndarray) -> np.ndarray:
        """Maximum number of executors each job may hold."""
        caps = np.zeros(len(job_work), dtype=int)
        has_work = job_work > 0
        if not has_work.any():
            return caps
        weights = job_work[has_work] ** self.alpha
        shares = self.num_executors * weights / weights.sum()
        caps[has_work] = np.ceil(shares).astype(int)
        return caps

    def schedule(self, obs: dict[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
        preprocess_obs(obs)
        num_active_jobs = len(obs["exec_supplies"])
        num_committable: int = obs["num_committable_execs"]
        source_job_idx: int = obs["source_job_idx"]
        caps = self.executor_caps(job_remaining_work(obs))

        # first, try to keep released executors in the job releasing them
        if source_job_idx < num_active_jobs:
            stage_idx = find_stage(obs, source_job_idx)
            if stage_idx != -1:
                return {"stage_idx": stage_idx, "num_exec": num_committable}, {}

        # then visit jobs in arrival order, up to each job's cap
        for j in range(num_active_jobs):
            supply: int = obs["exec_supplies"][j]
            if supply >= caps[j]:
                continue

            stage_idx = find_stage(obs, j)
            if stage_idx == -1:
                continue

            num_exec = min(num_committable, int(caps[j]) - supply)
            return {"stage_idx": stage_idx, "num_exec": num_exec}, {}

        # no job can take more executors
        return idle_action(), {}
