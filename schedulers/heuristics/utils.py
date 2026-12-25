from typing import Any
import numpy as np


def preprocess_obs(obs: dict[str, Any]) -> None:
    frontier_mask = np.ones(obs["dag_batch"].nodes.shape[0], dtype=bool)
    dst_nodes = obs["dag_batch"].edge_links[:, 1]
    frontier_mask[dst_nodes] = False
    stage_mask = obs["dag_batch"].nodes[:, 2].astype(bool)

    obs["frontier_stages"] = set(frontier_mask.nonzero()[0])
    obs["schedulable_stages"] = dict(
        zip(stage_mask.nonzero()[0], np.arange(stage_mask.sum()))
    )


def idle_action() -> dict[str, int]:
    """Assign no stage. num_exec is ignored but must be in [1, N] to pass the
    action-space check."""
    return {"stage_idx": -1, "num_exec": 1}


def find_stage(obs: dict[str, Any], job_idx: int) -> int:
    """searches for a schedulable stage in a given job, prioritizing
    frontier stages
    """
    stage_idx_start = obs["dag_ptr"][job_idx]
    stage_idx_end = obs["dag_ptr"][job_idx + 1]

    selected_stage_idx = -1
    for node in range(stage_idx_start, stage_idx_end):
        if node in obs["schedulable_stages"]:
            i = obs["schedulable_stages"][node]
        else:
            continue

        if node in obs["frontier_stages"]:
            return i

        if selected_stage_idx == -1:
            selected_stage_idx = i

    return selected_stage_idx


def stage_remaining_work(obs: dict[str, Any]) -> np.ndarray:
    """Estimated remaining work (ms) of every active stage."""
    nodes = obs["dag_batch"].nodes
    return nodes[:, 0] * nodes[:, 1]


def job_remaining_work(obs: dict[str, Any]) -> np.ndarray:
    """Estimated remaining work (ms) of every active job, in arrival order."""
    stage_work = stage_remaining_work(obs)
    ptr = obs["dag_ptr"]
    return np.array(
        [stage_work[ptr[j] : ptr[j + 1]].sum() for j in range(len(ptr) - 1)]
    )


def critical_path_work(obs: dict[str, Any]) -> np.ndarray:
    """For every active stage, the largest total remaining work along any
    path from that stage down to the end of its job (the stage included).
    """
    stage_work = stage_remaining_work(obs)
    num_stages = len(stage_work)
    children: list[list[int]] = [[] for _ in range(num_stages)]
    for parent, child in obs["dag_batch"].edge_links:
        children[parent].append(child)

    cp = np.full(num_stages, -1.0)

    def visit(stage: int) -> float:
        if cp[stage] < 0:
            cp[stage] = stage_work[stage] + max(
                (visit(c) for c in children[stage]), default=0.0
            )
        return float(cp[stage])

    for stage in range(num_stages):
        visit(stage)
    return cp
