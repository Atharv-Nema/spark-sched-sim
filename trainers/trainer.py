from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any
import shutil
import os
import os.path as osp
import sys
from copy import deepcopy
from dataclasses import dataclass
import json
import pathlib

import numpy as np
import torch
from torch import Tensor
import multiprocessing as mp
from torch.utils.tensorboard import SummaryWriter

from schedulers import make_scheduler, TrainableScheduler
from .rollout_worker import RolloutWorkerSync, RolloutWorkerAsync, RolloutBuffer, WorkerState
from .utils import Baseline, ReturnsCalculator


CfgType = dict[str, Any]


@dataclass(frozen=True)
class TrainingState:
    """Everything needed to continue a stopped run"""

    resume_check_cfg: CfgType
    iteration: int
    """number of completed iterations"""
    scheduler: dict[str, Tensor]
    optim: dict[str, Any]
    best_state: dict[str, Any] | None
    return_calc: ReturnsCalculator
    torch_rng: Tensor
    workers: list[WorkerState]


class Trainer(ABC):
    """Base training algorithm class. Each algorithm must implement the
    abstract method `train_on_rollouts`
    """

    def __init__(
        self, agent_cfg: CfgType, env_cfg: CfgType, train_cfg: CfgType
    ) -> None:
        self.seed = train_cfg["seed"]
        torch.manual_seed(self.seed)

        self.scheduler_cls = agent_cfg["agent_cls"]

        self.device = torch.device(
            train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )

        # number of training iterations
        self.num_iterations: int = train_cfg["num_iterations"]

        # number of unique job sequences per iteration
        self.num_sequences: int = train_cfg["num_sequences"]

        # number of rollouts per job sequence
        self.num_rollouts: int = int(train_cfg["num_rollouts"])

        self.artifacts_dir: str = train_cfg["artifacts_dir"]
        pathlib.Path(self.artifacts_dir).mkdir(parents=True, exist_ok=True)

        self.stdout_dir = osp.join(self.artifacts_dir, "stdout")
        self.tb_dir = osp.join(self.artifacts_dir, "tb")
        self.checkpointing_dir = osp.join(self.artifacts_dir, "checkpoints")
        self.use_tensorboard: bool = train_cfg["use_tensorboard"]
        self.checkpointing_freq: int = train_cfg["checkpointing_freq"]
        # if set to n, the current model is also saved every n iterations, for
        # learning curves evaluated on unseen job sequences
        self.snapshot_freq: int | None = train_cfg.get("snapshot_freq")
        self.snapshot_dir = osp.join(self.artifacts_dir, "snapshots")
        self.state_path = osp.join(self.artifacts_dir, "training_state.pt")
        self.env_cfg = env_cfg

        self.baseline = Baseline(self.num_sequences, self.num_rollouts)

        self.rollout_duration: float | None = train_cfg.get("rollout_duration")

        assert ("reward_buff_cap" in train_cfg) ^ (
            "beta_discount" in train_cfg
        ), "must provide exactly one of `reward_buff_cap` and `beta_discount` in config"

        if "reward_buff_cap" in train_cfg:
            self.return_calc = ReturnsCalculator(buff_cap=train_cfg["reward_buff_cap"])
        else:
            beta: float = train_cfg["beta_discount"]
            env_cfg |= {"beta": beta}
            self.return_calc = ReturnsCalculator(beta=beta)

        self.scheduler_cfg = (
            agent_cfg
            | {"num_executors": env_cfg["num_executors"]}
            | {k: train_cfg[k] for k in ["opt_cls", "opt_kwargs", "max_grad_norm"]}
        )
        scheduler = make_scheduler(self.scheduler_cfg)
        assert isinstance(scheduler, TrainableScheduler), "scheduler must be trainable."
        self.scheduler: TrainableScheduler = scheduler

        # must be the same when continuing a stopped run (`num_iterations` can change)
        self.resume_check_cfg: CfgType = {
            "agent": agent_cfg,
            "env": env_cfg,
            "trainer": {k: v for k, v in train_cfg.items() if k != "num_iterations"},
        }

    def train(self) -> None:
        """trains the model on different job arrival sequences.
        For each job sequence:
        - multiple rollouts are collected in parallel, asynchronously
        - the rollouts are gathered at the center, where model parameters are
            updated, and
        - new model parameters are scattered to the rollout workers

        If `artifacts_dir` holds the state of a stopped run, continues that run.
        """
        state = self._load_state()
        self._setup(state)

        # every n'th iteration, save the best model from the past n iterations,
        # where `n = self.model_save_freq`
        best_state = state.best_state if state else None
        start = state.iteration if state else 0

        exception: Exception | None = None

        if self.snapshot_freq and not state:
            self._snapshot(0)

        if state:
            print(f"Continuing after iteration {start}.\n", flush=True)
        else:
            print("Beginning training.\n", flush=True)

        for i in range(start, self.num_iterations):
            state_dict = deepcopy(self.scheduler.state_dict())

            # # move params to GPU for learning
            self.scheduler.to(self.device, non_blocking=True)

            # scatter
            for conn in self.conns:
                conn.send({"state_dict": state_dict})

            # gather
            results = []
            for rank, conn in enumerate(self.conns):
                res = conn.recv()
                if isinstance(res, Exception):
                    print(f"An exception occured in process {rank}", flush=True)
                    exception = res
                    break
                results += [res]

            if exception:
                break

            rollout_buffers, rollout_stats_list = zip(
                *[(res["rollout_buffer"], res["stats"]) for res in results if res]
            )

            # update parameters
            learning_stats = self.train_on_rollouts(rollout_buffers)

            # return params to CPU before scattering updated state dict to the rollout workers
            self.scheduler.to("cpu", non_blocking=True)

            if self.snapshot_freq and (i + 1) % self.snapshot_freq == 0:
                self._snapshot(i + 1)

            avg_num_jobs = self.return_calc.avg_num_jobs or np.mean(
                [stats["avg_num_jobs"] for stats in rollout_stats_list]
            )

            # check if model is the current best
            if not best_state or avg_num_jobs < best_state["avg_num_jobs"]:
                best_state = self._capture_state(
                    i, avg_num_jobs, state_dict, rollout_stats_list
                )

            if (i + 1) % self.checkpointing_freq == 0:
                self._checkpoint(i, best_state)
                best_state = None

            if self.use_tensorboard:
                ep_lens = [len(buff) for buff in rollout_buffers if buff]
                self._write_stats(i, learning_stats, rollout_stats_list, ep_lens)

            self._save_state(i + 1, best_state, [res["worker_state"] for res in results])

            print(
                f"Iteration {i+1} complete. Avg. # jobs: " f"{avg_num_jobs:.3f}",
                flush=True,
            )

        self._cleanup()

        if exception:
            raise exception

    @abstractmethod
    def train_on_rollouts(
        self, rollout_buffers: Iterable[RolloutBuffer]
    ) -> dict[str, Any]:
        pass

    # internal methods

    def _preprocess_rollouts(
        self, rollout_buffers: Iterable[RolloutBuffer]
    ) -> dict[str, tuple]:
        (
            obsns_list,
            actions_list,
            wall_times_list,
            rewards_list,
            lgprobs_list,
            resets_list,
        ) = zip(
            *(
                (
                    buff.obsns,
                    buff.actions,
                    buff.wall_times,
                    buff.rewards,
                    buff.lgprobs,
                    buff.resets,
                )
                for buff in rollout_buffers
                if buff is not None
            )
        )

        returns_list = self.return_calc(
            rewards_list,
            wall_times_list,
            resets_list,
        )

        wall_times_list = tuple([wall_times[:-1] for wall_times in wall_times_list])
        baselines_list = self.baseline(wall_times_list, returns_list)

        return {
            "obsns_list": obsns_list,
            "actions_list": actions_list,
            "returns_list": returns_list,
            "baselines_list": baselines_list,
            "lgprobs_list": lgprobs_list,
        }

    def _load_state(self) -> TrainingState | None:
        if not osp.exists(self.state_path):
            return None

        state: TrainingState = torch.load(self.state_path)
        if state.resume_check_cfg != self.resume_check_cfg:
            raise ValueError(
                f"{self.artifacts_dir} holds a run with a different config. "
                "Use another `artifacts_dir`, or delete the folder to start again."
            )

        self.scheduler.load_state_dict(state.scheduler)
        assert self.scheduler.optim
        self.scheduler.optim.load_state_dict(state.optim)
        self.return_calc = state.return_calc
        torch.set_rng_state(state.torch_rng)
        return state

    def _save_state(
        self, iteration: int, best_state: dict[str, Any] | None, workers: list[WorkerState]
    ) -> None:
        assert self.scheduler.optim
        state = TrainingState(
            resume_check_cfg=self.resume_check_cfg,
            iteration=iteration,
            scheduler=self.scheduler.state_dict(),
            optim=self.scheduler.optim.state_dict(),
            best_state=best_state,
            return_calc=self.return_calc,
            torch_rng=torch.get_rng_state(),
            workers=workers,
        )
        # write to a temporary file first, so that stopping midway keeps the old state
        tmp_path = f"{self.state_path}.tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, self.state_path)

    def _setup(self, state: TrainingState | None) -> None:
        if not state:
            for dir in (self.stdout_dir, self.checkpointing_dir, self.snapshot_dir):
                shutil.rmtree(dir, ignore_errors=True)

        # logging
        os.makedirs(self.stdout_dir, exist_ok=True)
        sys.stdout = open(osp.join(self.stdout_dir, "main.out"), "a")

        if self.use_tensorboard:
            self.summary_writer = SummaryWriter(self.tb_dir)

        # torch
        torch.multiprocessing.set_start_method("spawn")
        # print('cuda available:', torch.cuda.is_available())
        # torch.autograd.set_detect_anomaly(True)

        self.scheduler.train()

        self._start_rollout_workers(state.workers if state else None)

    def _cleanup(self) -> None:
        self._terminate_rollout_workers()

        if self.use_tensorboard:
            self.summary_writer.close()

        print("\nTraining complete.", flush=True)

    def _capture_state(
        self, i: int, avg_num_jobs: float, state_dict: dict, stats_list: Iterable[dict]
    ) -> dict[str, Any]:
        return {
            "iteration": i,
            "avg_num_jobs": np.round(avg_num_jobs, 3),
            "state_dict": state_dict,
            "completed_job_count": int(
                np.mean([stats["num_completed_jobs"] for stats in stats_list])
            ),
        }

    def _checkpoint(self, i: int, best_state: dict) -> None:
        dir = osp.join(self.checkpointing_dir, f"{i+1}")
        os.makedirs(dir, exist_ok=True)
        best_sd = best_state.pop("state_dict")
        torch.save(best_sd, osp.join(dir, "model.pt"))
        with open(osp.join(dir, "state.json"), "w") as fp:
            json.dump(best_state, fp)

    def _snapshot(self, num_updates: int) -> None:
        """Save the current parameters as snapshots/<num_updates>/model.pt."""
        dir = osp.join(self.snapshot_dir, str(num_updates))
        os.makedirs(dir, exist_ok=True)
        torch.save(self.scheduler.state_dict(), osp.join(dir, "model.pt"))

    def _start_rollout_workers(self, states: list[WorkerState] | None) -> None:
        self.procs = []
        self.conns = []

        base_seeds = self.seed + np.arange(self.num_sequences)
        base_seeds = np.repeat(base_seeds, self.num_rollouts)
        seed_step = self.num_sequences
        # kept on self: the lock must outlive this method, as workers open it while starting up
        self.lock = mp.Lock()
        for rank, base_seed in enumerate(base_seeds):
            conn_main, conn_sub = mp.Pipe()
            self.conns += [conn_main]

            proc = mp.Process(
                target=RolloutWorkerAsync(self.rollout_duration)
                if self.rollout_duration
                else RolloutWorkerSync(),
                args=(
                    rank,
                    conn_sub,
                    self.env_cfg,
                    self.scheduler_cfg,
                    self.stdout_dir,
                    int(base_seed),
                    seed_step,
                    self.lock,
                    states[rank] if states else None,
                ),
            )

            self.procs += [proc]
            proc.start()

    def _terminate_rollout_workers(self) -> None:
        for conn in self.conns:
            conn.send(None)

        for proc in self.procs:
            proc.join()

    def _write_stats(
        self,
        epoch: int,
        learning_stats: dict,
        stats_list: Iterable[dict],
        ep_lens: list[int],
    ) -> None:
        episode_stats = learning_stats | {
            "avg num concurrent jobs": np.mean(
                [stats["avg_num_jobs"] for stats in stats_list]
            ),
            "avg job duration": np.mean(
                [stats["avg_job_duration"] for stats in stats_list]
            ),
            "completed jobs count": np.mean(
                [stats["num_completed_jobs"] for stats in stats_list]
            ),
            "job arrival count": np.mean(
                [stats["num_job_arrivals"] for stats in stats_list]
            ),
            "episode length": np.mean(ep_lens),
        }

        for name, stat in episode_stats.items():
            self.summary_writer.add_scalar(name, stat, epoch)
