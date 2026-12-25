from typing import Any

import numpy as np

from ..scheduler import Scheduler
from .utils import critical_path_work, idle_action, job_remaining_work, preprocess_obs


class SJFCPScheduler(Scheduler):
    """Shortest-job-first critical-path heuristic from the Decima paper
    (Section 7.1).

    Jobs are ranked by estimated remaining work, smallest first. The smallest
    job that has a schedulable stage gets all available executors, sent to the
    schedulable stage with the longest critical path. Executors that stage cannot 
    use are offered again in the same scheduling round, so they go to the next 
    stage or job.

    Difference from the paper: job size is remaining work estimated from the
    observation, not total work. This is a stronger baseline, and simpler, as
    total work would need extra in-object state.
    """

    def __init__(self, num_executors: int) -> None:
        self.name = "SJF-CP"
        self.num_executors = num_executors
        self.env_wrapper_cls = None

    def schedule(self, obs: dict[str, Any]) -> tuple[dict[str, int], dict[str, Any]]:
        preprocess_obs(obs)
        num_committable: int = obs["num_committable_execs"]
        schedulable: dict[int, int] = obs["schedulable_stages"]
        if not schedulable:
            return idle_action(), {}

        job_work = job_remaining_work(obs)
        cp_work = critical_path_work(obs)
        ptr = obs["dag_ptr"]

        # stable sort keeps arrival order between jobs of equal work
        for j in np.argsort(job_work, kind="stable"):
            candidates = [
                node for node in range(ptr[j], ptr[j + 1]) if node in schedulable
            ]
            if candidates:
                best = max(candidates, key=lambda node: cp_work[node])
                return {"stage_idx": schedulable[best], "num_exec": num_committable}, {}

        return idle_action(), {}
