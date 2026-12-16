# benchmark_airsg_ppo_grpo_gdpo.py
# ==========================================================
# AIRSG-ADK Beam Tilt Optimization Benchmark (12UE / 3Cell)
# Policies: PPO, GRPO, GDPO, GSPO, Fixed, Random
#
# Key upgrades vs your baseline:
#  - Stable env: action sanitization, tilt rate limiter, shaped reward, failure-safe step
#  - GRPO: actor-only + KL-to-reference
#  - GDPO: per-reward group normalization (decoupled) + weighted combine + batch norm
#  - GSPO: sequence-level clipped group policy update for stable actor-only training
#  - Consistent CSV logger + optional plots/GIFs
#
# Based on: GRPO_Vs_PPO_Codes_2UEs.docx (your uploaded code).  :contentReference[oaicite:2]{index=2}
# ==========================================================

import os
import re
import csv
import glob
import shutil
import argparse
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import gymnasium as gym
from gymnasium import spaces

import torch
import torch.nn as nn
import torch.optim as optim

from viavi.rsg import Scenario

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy

try:
    from tensorboard.backend.event_processing import event_accumulator
except Exception:
    event_accumulator = None


# ==========================================================
# 0) Global Config
# ==========================================================
RSG_ADDRESS = "http://166.104.28.68"
# Set this to the exact AIRSG scenario containing 3 BS/cells and 12 UEs.
# You can also override it from the command line using --scenario-name.
SCENARIO_NAME = "Hanyang Demo_3Cell_12UE_500m_1mps"

EXPECTED_CELLS = 3
USERS_PER_BS = 4
EXPECTED_UES = EXPECTED_CELLS * USERS_PER_BS  # 3 cells x 4 UEs/cell = 12 UEs
BEAMS_PER_CELL = 1

ENV_STEP_DURATION = 10.0
ENV_MAX_STEPS = 100
# Faster for offline simulations. Set True from CLI with --adk-pace if your AIRSG backend requires pacing.
ADK_PACE = False

# Tilt bounds and stability (important)
TILT_MIN = -15.0
TILT_MAX = 15.0
MAX_TILT_DELTA_DEG = 1.0  # rate limiter (1~2 deg recommended)

# Reward shaping weights (QoS is [0,100] from AIRSG)
REWARD_ALPHA_MEAN = 0.6        # alpha*meanQoS + (1-alpha)*minQoS
REWARD_LAMBDA_TILT = 0.6       # weight on (-tilt_change_deg)
FAILURE_WEIGHT = 50.0          # weight on failure component (-1 if failure else 0)

# If backend error occurs
FAILURE_SCALAR_REWARD = -50.0  # also used for PPO/GRPO scalar reward when failure occurs
FAILURE_DOES_NOT_TERMINATE = True  # keep episodes consistent (avoid PPO dying early)

# Training budgets (increase for better stability)
TOTAL_STEPS_PPO = 50_000
TOTAL_STEPS_GRPO = 50_000
TOTAL_STEPS_GDPO = 50_000
TOTAL_STEPS_GSPO = 50_000

EVAL_EPISODES = 10
TARGET_RATE_MBPS = 15.0  # for QoS% -> Mbps conversion in logs/plots
TARGET_THROUGHPUT_BPSHZ = TARGET_RATE_MBPS  # backward-compatible variable name used by plotting helpers
THROUGHPUT_UNIT_LABEL = "Mbps"

# Outputs
OUTDIR = "./benchmark_outputs_3cell_12ue"
os.makedirs(OUTDIR, exist_ok=True)

CKPT_DIR_PPO = os.path.join(OUTDIR, "checkpoints_ppo")
CKPT_DIR_GRPO = os.path.join(OUTDIR, "checkpoints_grpo")
CKPT_DIR_GDPO = os.path.join(OUTDIR, "checkpoints_gdpo")
CKPT_DIR_GSPO = os.path.join(OUTDIR, "checkpoints_gspo")
TB_DIR_PPO = os.path.join(OUTDIR, "tb_ppo")

CSV_PPO = os.path.join(OUTDIR, "logs_12ue_3cell_ppo.csv")
CSV_GRPO = os.path.join(OUTDIR, "logs_12ue_3cell_grpo.csv")
CSV_GDPO = os.path.join(OUTDIR, "logs_12ue_3cell_gdpo.csv")
CSV_GSPO = os.path.join(OUTDIR, "logs_12ue_3cell_gspo.csv")
CSV_FIXED = os.path.join(OUTDIR, "logs_12ue_3cell_fixed.csv")
CSV_RANDOM = os.path.join(OUTDIR, "logs_12ue_3cell_random.csv")

ANIM_DIR = os.path.join(OUTDIR, "animations")
os.makedirs(ANIM_DIR, exist_ok=True)
FIG_DIR = os.path.join(OUTDIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
TRAIN_METRICS_DIR = os.path.join(OUTDIR, "training_metrics")
os.makedirs(TRAIN_METRICS_DIR, exist_ok=True)
CSV_TRAIN_PPO = os.path.join(TRAIN_METRICS_DIR, "training_metrics_ppo.csv")
CSV_TRAIN_GRPO = os.path.join(TRAIN_METRICS_DIR, "training_metrics_grpo.csv")
CSV_TRAIN_GDPO = os.path.join(TRAIN_METRICS_DIR, "training_metrics_gdpo.csv")
CSV_TRAIN_GSPO = os.path.join(TRAIN_METRICS_DIR, "training_metrics_gspo.csv")
MAKE_GIFS = False  # GIF creation is slow; enable with CLI --make-gif

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float32)


# ==========================================================
# 0A) Utility helpers for variable-size 3-cell / 12-UE logging
# ==========================================================
def _natural_sort_key(name):
    """Natural sort so UE2 comes before UE10 and Cell2 before Cell10."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(name))]


def _pad_vector(value, length: int, fill=np.nan, dtype=np.float32) -> np.ndarray:
    """Convert value to a fixed-length 1-D vector; pad/truncate as needed."""
    out = np.full(int(length), fill, dtype=dtype)
    if value is None:
        return out
    arr = np.asarray(value, dtype=dtype).flatten()
    n = min(len(arr), int(length))
    if n > 0:
        out[:n] = arr[:n]
    return out


def _extract_indexed_cols(df: pd.DataFrame, pattern: str) -> List[str]:
    """Return columns matching pattern with one integer group, naturally sorted by that group."""
    items = []
    rx = re.compile(pattern)
    for col in df.columns:
        m = rx.fullmatch(col)
        if m:
            items.append((int(m.group(1)), col))
    return [c for _, c in sorted(items)]


def _ue_percent_cols(df: pd.DataFrame) -> List[str]:
    return _extract_indexed_cols(df, r"UE(\d+)_QoS_percent")


def _ue_mbps_cols(df: pd.DataFrame) -> List[str]:
    return _extract_indexed_cols(df, r"UE(\d+)_QoS_Mbps")


def _cell_tilt_cols(df: pd.DataFrame) -> List[str]:
    return _extract_indexed_cols(df, r"cell_(\d+)_tilt")


# ==========================================================
# 1) Stable AIRSG Environment
# ==========================================================
class TiltEnvGym(gym.Env):
    """
    Observation:
        [UE_x (U), UE_y (U), UE_QoSScore% (U), cell_tilt_deg (C)]
    Action:
        desired normalized tilt in [-1,1]^C -> desired degrees -> rate-limited applied degrees.
    Reward:
        scalar shaped reward (used for PPO/GRPO training):
          r = alpha*meanQoS + (1-alpha)*minQoS + lambda*(-tilt_change_deg) + failure_weight*(-failure)
        Additionally, we expose reward components in info for GDPO:
          r_vec = [meanQoS, minQoS, -tilt_change_deg, -failure]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: Scenario,
        step_duration: float = ENV_STEP_DURATION,
        max_steps: int = ENV_MAX_STEPS,
        expected_ues: int = EXPECTED_UES,
        expected_cells: int = EXPECTED_CELLS,
        beams_per_cell: int = BEAMS_PER_CELL,
        verbose: bool = False,
    ):
        super().__init__()
        self.scenario = scenario
        self.step_duration = float(step_duration)
        self.max_steps = int(max_steps)
        self.verbose = bool(verbose)
        self.beams_per_cell = int(beams_per_cell)

        # Stability knobs
        self.tilt_min = float(TILT_MIN)
        self.tilt_max = float(TILT_MAX)
        self.max_tilt_delta = float(MAX_TILT_DELTA_DEG)

        self.alpha_mean = float(REWARD_ALPHA_MEAN)
        self.lambda_tilt = float(REWARD_LAMBDA_TILT)
        self.failure_weight = float(FAILURE_WEIGHT)

        # Discover topology from scenario reports
        self.cell_names, self.cell_num = self._discover_cells()
        self.ue_names, self.max_ue = self._discover_ues()

        # lock expected sizes
        if expected_cells is not None and self.cell_num != expected_cells:
            print(f"[WARN] Scenario cells={self.cell_num}, expected={expected_cells}. Using first {expected_cells}.")
            self.cell_names = self.cell_names[:expected_cells]
            self.cell_num = expected_cells
        if expected_ues is not None and self.max_ue != expected_ues:
            print(f"[WARN] Scenario UEs={self.max_ue}, expected={expected_ues}. Using first {expected_ues}.")
            self.ue_names = self.ue_names[:expected_ues]
            self.max_ue = expected_ues

        self.obs_dim = self.max_ue * 3 + self.cell_num
        self.observation_space = spaces.Box(low=-1e6, high=1e6, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.cell_num,), dtype=np.float32)

        self.step_id = 0
        self.current_time = 0.0
        self.sim = None

        # current / prev tilts
        self.current_tilt = np.zeros(self.cell_num, dtype=np.float32)
        self.prev_tilt = np.zeros(self.cell_num, dtype=np.float32)

        # failure robustness
        self.last_valid_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self.consecutive_failures = 0

        print(f"[INIT] cells={self.cell_names} | ues={self.ue_names} | obs_dim={self.obs_dim}")

    def _discover_cells(self):
        with self.scenario.simulation(force_start=True) as temp_sim:
            cell_reports = temp_sim.query("CellReports", start=0, stop=1)
            names = cell_reports["Viavi.Cell.Name"].unique().tolist()
            names.sort(key=_natural_sort_key)
            return names, len(names)

    def _discover_ues(self):
        with self.scenario.simulation(force_start=True) as temp_sim:
            ue_reports = temp_sim.query("UEReports", start=0, stop=1)
            names = ue_reports["Viavi.UE.Name"].unique().tolist()
            names.sort(key=_natural_sort_key)
            return names, len(names)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_id = 0
        self.current_time = 0.0
        self.consecutive_failures = 0

        self.current_tilt[:] = 0.0
        self.prev_tilt[:] = 0.0

        if self.sim is not None:
            try:
                self.sim.finish(wait=True)
            except Exception:
                pass
            self.sim = None

        self.sim = self.scenario.simulation(adk_pace=ADK_PACE, force_start=True)

        ue_reports = self.sim.query("UEReports", start=0.0, stop=self.step_duration)
        self.current_time += self.step_duration

        obs = self._get_obs(ue_reports)
        self.last_valid_obs = obs.copy()
        return obs, {}

    def close(self):
        if self.sim is not None:
            try:
                self.sim.finish(wait=True)
            except Exception:
                pass
            self.sim = None

    def _sanitize_action(self, action) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).flatten()
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        a = np.clip(a, -1.0, 1.0)
        if a.size == 1 and self.cell_num > 1:
            a = np.full((self.cell_num,), float(a.item()), dtype=np.float32)
        if a.shape[0] != self.cell_num:
            raise ValueError(f"Action dim mismatch: got {a.shape}, expected ({self.cell_num},)")
        return a

    def _action_to_desired_tilt(self, a: np.ndarray) -> np.ndarray:
        return self.tilt_min + (a + 1.0) * 0.5 * (self.tilt_max - self.tilt_min)

    def _apply_tilt_rate_limited(self, action) -> float:
        """
        Apply ALL cells tilt with rate limiting.
        Returns mean absolute tilt change (deg).
        """
        a = self._sanitize_action(action)
        desired = self._action_to_desired_tilt(a).astype(np.float32)

        self.prev_tilt = self.current_tilt.copy()
        delta = desired - self.prev_tilt
        delta = np.clip(delta, -self.max_tilt_delta, self.max_tilt_delta)
        new_tilt = np.clip(self.prev_tilt + delta, self.tilt_min, self.tilt_max).astype(np.float32)
        self.current_tilt = new_tilt

        for i, cell_name in enumerate(self.cell_names):
            tilt_i = float(self.current_tilt[i])
            for beam_id in range(1, self.beams_per_cell + 1):
                self.sim.send_raw_command({
                    "type": "ARF: beamforming-information-update",
                    "data": {
                        "cell-name": cell_name,
                        "beam-id": beam_id,
                        "digitalTilt": tilt_i,
                    },
                })

        tilt_change = float(np.mean(np.abs(self.current_tilt - self.prev_tilt)))
        return tilt_change

    def _get_obs(self, ue_reports):
        xs = np.zeros(self.max_ue, dtype=np.float32)
        ys = np.zeros(self.max_ue, dtype=np.float32)
        qs = np.zeros(self.max_ue, dtype=np.float32)

        if ue_reports is not None and len(ue_reports) > 0:
            tmax = ue_reports["time"].max()
            latest = ue_reports[ue_reports["time"] == tmax]
            for k, ue_name in enumerate(self.ue_names):
                row = latest[latest["Viavi.UE.Name"] == ue_name]
                if len(row) == 0:
                    continue
                r0 = row.iloc[0]
                xs[k] = float(r0["Viavi.Geo.x"])
                ys[k] = float(r0["Viavi.Geo.y"])
                qs[k] = float(r0["Viavi.QoS.Score"])

        obs = np.concatenate([xs, ys, qs, self.current_tilt]).astype(np.float32)
        if obs.shape != (self.obs_dim,):
            raise RuntimeError(f"Obs shape mismatch: {obs.shape} vs {(self.obs_dim,)}")
        return obs

    def _extract_latest_metrics(self, ue_reports):
        xs = np.full(self.max_ue, np.nan, dtype=np.float32)
        ys = np.full(self.max_ue, np.nan, dtype=np.float32)
        qs = np.full(self.max_ue, np.nan, dtype=np.float32)

        if ue_reports is not None and len(ue_reports) > 0:
            tmax = ue_reports["time"].max()
            latest = ue_reports[ue_reports["time"] == tmax]
            for k, ue_name in enumerate(self.ue_names):
                row = latest[latest["Viavi.UE.Name"] == ue_name]
                if len(row) == 0:
                    continue
                r0 = row.iloc[0]
                xs[k] = float(r0["Viavi.Geo.x"])
                ys[k] = float(r0["Viavi.Geo.y"])
                qs[k] = float(r0["Viavi.QoS.Score"])

        mean_q = float(np.nanmean(qs)) if np.any(~np.isnan(qs)) else 0.0
        min_q = float(np.nanmin(qs)) if np.any(~np.isnan(qs)) else 0.0

        return xs, ys, qs, mean_q, min_q

    def _compute_reward(self, mean_q: float, min_q: float, tilt_change_deg: float, failure: int) -> float:
        # Scalar reward used by PPO/GRPO
        r = (
            self.alpha_mean * mean_q
            + (1.0 - self.alpha_mean) * min_q
            + self.lambda_tilt * (-tilt_change_deg)
            + self.failure_weight * (-float(failure))
        )
        return float(r)

    def step(self, action):
        failure = 0
        err_str = ""
        terminated_reason = "running"

        try:
            tilt_change = self._apply_tilt_rate_limited(action)

            start = self.current_time
            end = self.current_time + self.step_duration
            ue_reports = self.sim.query("UEReports", start=start, stop=end)

            obs = self._get_obs(ue_reports)
            xs, ys, qs, mean_q, min_q = self._extract_latest_metrics(ue_reports)

            reward = self._compute_reward(mean_q, min_q, tilt_change, failure)

            info = {
                "time": float(self.current_time),
                "episode_step": int(self.step_id),
                "ue_x": xs,
                "ue_y": ys,
                "ue_qos_percent": qs,
                "avg_qos_percent": float(mean_q),
                "min_qos_percent": float(min_q),
                "cell_tilt_deg": self.current_tilt.copy(),
                "tilt_change_deg": float(tilt_change),
                "failure": 0,
                "error": "",
                "terminated_reason": "running",
                # reward components for GDPO:
                "reward_components": np.array([mean_q, min_q, -tilt_change, -0.0], dtype=np.float32),
                "reward": float(reward),
            }

            self.last_valid_obs = obs.copy()
            self.consecutive_failures = 0

        except Exception as e:
            failure = 1
            err_str = str(e)
            self.consecutive_failures += 1

            obs = self.last_valid_obs.copy()
            # PPO/GRPO scalar reward on failure:
            reward = float(FAILURE_SCALAR_REWARD)

            # approximate tilt change (if any)
            tilt_change = float(np.mean(np.abs(self.current_tilt - self.prev_tilt)))

            info = {
                "time": float(self.current_time),
                "episode_step": int(self.step_id),
                "ue_x": np.full(self.max_ue, np.nan, dtype=np.float32),
                "ue_y": np.full(self.max_ue, np.nan, dtype=np.float32),
                "ue_qos_percent": np.full(self.max_ue, np.nan, dtype=np.float32),
                "avg_qos_percent": 0.0,
                "min_qos_percent": 0.0,
                "cell_tilt_deg": self.current_tilt.copy(),
                "tilt_change_deg": float(tilt_change),
                "failure": 1,
                "error": err_str,
                "terminated_reason": "backend_failure",
                # reward components for GDPO (explicit failure component -1):
                "reward_components": np.array([0.0, 0.0, -tilt_change, -1.0], dtype=np.float32),
                "reward": float(reward),
            }

            if self.verbose:
                print(f"[WARN] backend failure: {err_str}")

        # advance step/time regardless to keep episodes consistent
        self.current_time += self.step_duration
        self.step_id += 1

        terminated = (self.step_id >= self.max_steps)
        truncated = False
        if terminated:
            info["terminated_reason"] = "max_steps"

        # keep alive even with failures (recommended)
        if failure and (not FAILURE_DOES_NOT_TERMINATE):
            terminated = True
            info["terminated_reason"] = "failure_terminated"

        return obs, float(reward), terminated, truncated, info


# ==========================================================
# 2) Scenario + Env factories
# ==========================================================
# These are initialized inside main() after CLI arguments are parsed.
scenario = None
OBS_DIM: Optional[int] = None
ACT_DIM: Optional[int] = None

def make_env_train():
    if scenario is None:
        raise RuntimeError("Scenario is not initialized. Run main() or set global scenario first.")
    env = TiltEnvGym(
        scenario,
        step_duration=ENV_STEP_DURATION,
        max_steps=ENV_MAX_STEPS,
        expected_ues=EXPECTED_UES,
        expected_cells=EXPECTED_CELLS,
        beams_per_cell=BEAMS_PER_CELL,
        verbose=False,
    )
    return Monitor(env)

def make_env_eval():
    if scenario is None:
        raise RuntimeError("Scenario is not initialized. Run main() or set global scenario first.")
    env = TiltEnvGym(
        scenario,
        step_duration=ENV_STEP_DURATION,
        max_steps=ENV_MAX_STEPS,
        expected_ues=EXPECTED_UES,
        expected_cells=EXPECTED_CELLS,
        beams_per_cell=BEAMS_PER_CELL,
        verbose=False,
    )
    return Monitor(env)


# ==========================================================
# 3) PPO (SB3) - conservative config
# ==========================================================
def train_or_load_ppo() -> Tuple[str, str]:
    os.makedirs(CKPT_DIR_PPO, exist_ok=True)
    os.makedirs(TB_DIR_PPO, exist_ok=True)

    final_model = os.path.join(CKPT_DIR_PPO, "ppo_tilt_final.zip")
    final_vec = os.path.join(CKPT_DIR_PPO, "vecnorm_final.pkl")

    if os.path.exists(final_model) and os.path.exists(final_vec):
        print("[PPO] Found existing checkpoints. Skipping training.")
        return final_model, final_vec

    # fresh
    for d in [CKPT_DIR_PPO, TB_DIR_PPO]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    venv = DummyVecEnv([make_env_train])
    # normalize obs only (reward already shaped)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    print("[PPO] Vec env ready (norm_obs=True, norm_reward=False)")

    policy_kwargs = dict(net_arch=[256, 256])

    ppo_model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=1e-4,
        n_steps=256,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.10,
        ent_coef=0.003,
        vf_coef=0.5,
        max_grad_norm=0.5,
        target_kl=0.02,
        policy_kwargs=policy_kwargs,
        use_sde=True,
        sde_sample_freq=4,
        verbose=1,
        tensorboard_log=TB_DIR_PPO,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=2000,
        save_path=CKPT_DIR_PPO,
        name_prefix="ppo_tilt_model",
        save_vecnormalize=True,
    )

    ppo_model.learn(total_timesteps=TOTAL_STEPS_PPO, callback=checkpoint_cb)

    ppo_model.save(os.path.join(CKPT_DIR_PPO, "ppo_tilt_final"))
    venv.save(final_vec)
    try:
        venv.close()
    except Exception:
        pass

    print("[PPO] Training finished + saved.")
    return final_model, final_vec


# ==========================================================
# 4) Shared GRPO/GDPO components
# ==========================================================
class RunningMeanStd:
    def __init__(self, shape, eps=1e-4, device="cpu"):
        self.device = device
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.to(self.device)
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: torch.Tensor):
        return (x.to(self.device) - self.mean) / (torch.sqrt(self.var) + 1e-8)

class SquashedGaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.ones(act_dim) * -0.5)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        mu = self.mu_head(h)
        log_std = self.log_std.expand_as(mu)
        return mu, log_std

    def sample(self, obs: torch.Tensor):
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.tanh(z)
        logp = dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)
        logp = logp.sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return a, logp, ent, mu, log_std

    def log_prob_from_action(self, obs: torch.Tensor, action: torch.Tensor):
        """Return log pi(a|obs) for tanh-squashed Gaussian actions in [-1, 1]."""
        a = torch.clamp(action, -1.0 + 1e-6, 1.0 - 1e-6)
        # atanh(a) = 0.5 * log((1+a)/(1-a)); log1p improves numerical stability.
        z = 0.5 * (torch.log1p(a) - torch.log1p(-a))
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        logp = dist.log_prob(z) - torch.log(1.0 - a.pow(2) + 1e-6)
        logp = logp.sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        return logp, ent, mu, log_std

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor):
        mu, _ = self.forward(obs)
        return torch.tanh(mu)

def kl_normal(mu1, log_std1, mu2, log_std2):
    var1 = torch.exp(2 * log_std1)
    var2 = torch.exp(2 * log_std2)
    return (log_std2 - log_std1) + (var1 + (mu1 - mu2).pow(2)) / (2 * var2) - 0.5


@dataclass
class ActorOnlyConfig:
    total_env_steps: int
    group_size: int = 8
    lr: float = 1e-4
    kl_beta: float = 0.03
    ent_coef: float = 0.001
    grad_clip: float = 1.0
    ref_update_every: int = 2
    max_steps_per_ep: int = ENV_MAX_STEPS
    gamma: float = 0.99
    device: str = DEVICE
    seed: int = 0

    adaptive_kl: bool = True
    target_kl: float = 0.02
    beta_min: float = 0.005
    beta_max: float = 0.2
    beta_mult: float = 1.5

    # GSPO-specific sequence-level PPO-style clipping.
    gspo_clip_range: float = 0.20
    gspo_epochs: int = 4


# ==========================================================
# 5) GRPO Trainer
# ==========================================================
class GRPOTrainer:
    def __init__(self, make_env_fn, obs_dim, act_dim, cfg: ActorOnlyConfig):
        self.make_env_fn = make_env_fn
        self.cfg = cfg
        self.device = cfg.device

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(self.device)
        self.ref_policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(self.device)
        self.ref_policy.load_state_dict(self.policy.state_dict())
        for p in self.ref_policy.parameters():
            p.requires_grad = False

        self.opt = optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.obs_rms = RunningMeanStd(shape=(obs_dim,), device=self.device)

        self.envs = [self.make_env_fn() for _ in range(cfg.group_size)]
        self.total_steps = 0
        self.update_id = 0
        self.kl_beta = float(cfg.kl_beta)

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:
                pass

    def _rollout_one(self, env):
        obs, _ = env.reset()
        done = False

        logps, kls, ents = [], [], []
        rewards = []
        steps = 0

        for t in range(self.cfg.max_steps_per_ep):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            self.obs_rms.update(obs_t)
            obs_n = self.obs_rms.normalize(obs_t)

            a, logp, ent, mu, log_std = self.policy.sample(obs_n)

            with torch.no_grad():
                mu_ref, log_std_ref = self.ref_policy(obs_n)
            kl = kl_normal(mu, log_std, mu_ref, log_std_ref).sum(dim=-1)

            action_np = a.squeeze(0).detach().cpu().numpy().astype(np.float32)
            obs, r, terminated, truncated, info = env.step(action_np)
            done = bool(terminated or truncated)

            logps.append(logp.squeeze(0))
            kls.append(kl.squeeze(0))
            ents.append(ent.squeeze(0))
            rewards.append(float(r))

            steps += 1
            if done:
                break

        # discounted return
        gamma = self.cfg.gamma
        disc = 1.0
        R = 0.0
        for rr in rewards:
            R += disc * rr
            disc *= gamma

        sum_logp = torch.stack(logps).sum()
        sum_kl = torch.stack(kls).sum()
        sum_ent = torch.stack(ents).sum()
        return sum_logp, sum_kl, sum_ent, float(R), int(steps)

    def train(self, log_every=1, metrics_csv_path: Optional[str] = None):
        """Train GRPO and optionally write one CSV row per policy update."""
        metrics_file = None
        writer = None
        start_wall = time.time()
        if metrics_csv_path is not None:
            os.makedirs(os.path.dirname(metrics_csv_path), exist_ok=True)
            metrics_file = open(metrics_csv_path, "w", newline="")
            writer = csv.writer(metrics_file)
            writer.writerow([
                "Policy", "Update", "Steps", "StepsThisUpdate", "WallTime_s",
                "EpisodeRewardMean", "EpisodeRewardStd",
                "PolicyGradientLoss", "ValueLoss", "ExplainedVariance",
                "KL_per_step", "EntropyMean", "TotalLoss", "KLBeta"
            ])
            metrics_file.flush()

        try:
            while self.total_steps < self.cfg.total_env_steps:
                group = [self._rollout_one(env) for env in self.envs]

                sum_logps = torch.stack([g[0] for g in group])  # [G]
                sum_kls   = torch.stack([g[1] for g in group])  # [G]
                sum_ents  = torch.stack([g[2] for g in group])  # [G]
                rets      = torch.tensor([g[3] for g in group], dtype=torch.float32, device=self.device)  # [G]
                steps     = torch.tensor([g[4] for g in group], dtype=torch.float32, device=self.device)

                steps_this_update = int(steps.sum().item())
                self.total_steps += steps_this_update

                adv = (rets - rets.mean()) / (rets.std(unbiased=False) + 1e-8)
                adv = adv.detach()

                loss_pg = -(adv * sum_logps).mean()

                kl_per_step = (sum_kls / torch.clamp(steps, min=1.0)).detach()
                mean_kl = float(kl_per_step.mean().item())

                loss_kl = self.kl_beta * (sum_kls.mean())
                loss_ent = -self.cfg.ent_coef * (sum_ents.mean())
                loss = loss_pg + loss_kl + loss_ent

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
                self.opt.step()

                self.update_id += 1

                if (self.update_id % self.cfg.ref_update_every) == 0:
                    self.ref_policy.load_state_dict(self.policy.state_dict())

                if self.cfg.adaptive_kl:
                    if mean_kl > self.cfg.target_kl * 1.5:
                        self.kl_beta = min(self.kl_beta * self.cfg.beta_mult, self.cfg.beta_max)
                    elif mean_kl < self.cfg.target_kl / 1.5:
                        self.kl_beta = max(self.kl_beta / self.cfg.beta_mult, self.cfg.beta_min)

                entropy_mean = float((sum_ents / torch.clamp(steps, min=1.0)).mean().item())

                if writer is not None:
                    writer.writerow([
                        "GRPO", self.update_id, self.total_steps, steps_this_update, time.time() - start_wall,
                        float(rets.mean().item()), float(rets.std(unbiased=False).item()),
                        float(loss_pg.item()), np.nan, np.nan,
                        mean_kl, entropy_mean, float(loss.item()), float(self.kl_beta)
                    ])
                    metrics_file.flush()

                if (self.update_id % log_every) == 0:
                    print(
                        f"[GRPO] upd={self.update_id:04d} | env_steps={self.total_steps} | "
                        f"R(mean±std)={rets.mean().item():.2f}±{rets.std(unbiased=False).item():.2f} | "
                        f"loss_pg={loss_pg.item():.4f} | KL/step={mean_kl:.4f} | beta={self.kl_beta:.4f}"
                    )

            print("[GRPO] Training done.")
        finally:
            if metrics_file is not None:
                metrics_file.close()

    def save(self, path_prefix: str):
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        torch.save({
            "policy": self.policy.state_dict(),
            "ref_policy": self.ref_policy.state_dict(),
            "obs_mean": self.obs_rms.mean.detach().cpu(),
            "obs_var": self.obs_rms.var.detach().cpu(),
            "obs_count": float(self.obs_rms.count),
            "cfg": self.cfg.__dict__,
            "kl_beta": float(self.kl_beta),
        }, path_prefix + ".pth")
        print("[GRPO] Saved:", path_prefix + ".pth")

    @staticmethod
    def load(path_pth: str, obs_dim: int, act_dim: int, device=DEVICE):
        ckpt = torch.load(path_pth, map_location=device)
        cfg = ActorOnlyConfig(**ckpt.get("cfg", {}))
        cfg.device = device

        policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(device)
        policy.load_state_dict(ckpt["policy"])

        ref = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(device)
        ref.load_state_dict(ckpt["ref_policy"])
        for p in ref.parameters():
            p.requires_grad = False

        rms = RunningMeanStd(shape=(obs_dim,), device=device)
        rms.mean = ckpt["obs_mean"].to(device)
        rms.var  = ckpt["obs_var"].to(device)
        rms.count = ckpt["obs_count"]

        kl_beta = float(ckpt.get("kl_beta", cfg.kl_beta))
        return policy, ref, rms, cfg, kl_beta


# ==========================================================
# 6) GDPO Trainer (decoupled reward normalization)
# ==========================================================
class GDPOTrainer:
    """
    GDPO differences vs GRPO:
      - collect per-trajectory returns for each reward component k (multi-reward)
      - group-normalize each component separately
      - weighted sum of per-component advantages
      - batch-normalize combined advantages
    """
    def __init__(self, make_env_fn, obs_dim, act_dim, cfg: ActorOnlyConfig, reward_weights: torch.Tensor):
        self.make_env_fn = make_env_fn
        self.cfg = cfg
        self.device = cfg.device

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(self.device)
        self.ref_policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(self.device)
        self.ref_policy.load_state_dict(self.policy.state_dict())
        for p in self.ref_policy.parameters():
            p.requires_grad = False

        self.opt = optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.obs_rms = RunningMeanStd(shape=(obs_dim,), device=self.device)

        self.envs = [self.make_env_fn() for _ in range(cfg.group_size)]
        self.total_steps = 0
        self.update_id = 0
        self.kl_beta = float(cfg.kl_beta)

        self.reward_weights = reward_weights.to(self.device)  # [K]
        self.K = int(self.reward_weights.numel())

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:
                pass

    def _rollout_one(self, env):
        obs, _ = env.reset()
        done = False

        logps, kls, ents = [], [], []
        r_components: List[np.ndarray] = []
        steps = 0

        for t in range(self.cfg.max_steps_per_ep):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            self.obs_rms.update(obs_t)
            obs_n = self.obs_rms.normalize(obs_t)

            a, logp, ent, mu, log_std = self.policy.sample(obs_n)

            with torch.no_grad():
                mu_ref, log_std_ref = self.ref_policy(obs_n)
            kl = kl_normal(mu, log_std, mu_ref, log_std_ref).sum(dim=-1)

            action_np = a.squeeze(0).detach().cpu().numpy().astype(np.float32)
            obs, r, terminated, truncated, info = env.step(action_np)
            done = bool(terminated or truncated)

            logps.append(logp.squeeze(0))
            kls.append(kl.squeeze(0))
            ents.append(ent.squeeze(0))

            rc = info.get("reward_components", None)
            if rc is None:
                # fallback: treat scalar reward as only component
                rc = np.array([float(r)], dtype=np.float32)
            r_components.append(np.asarray(rc, dtype=np.float32))

            steps += 1
            if done:
                break

        # discounted return per component
        gamma = self.cfg.gamma
        disc = 1.0
        Rk = np.zeros((r_components[0].shape[0],), dtype=np.float32)
        for rc in r_components:
            Rk += disc * rc
            disc *= gamma

        # align K
        if Rk.shape[0] != self.K:
            # allow mismatch (e.g., if env only provided fewer)
            # pad with zeros
            if Rk.shape[0] < self.K:
                pad = np.zeros((self.K - Rk.shape[0],), dtype=np.float32)
                Rk = np.concatenate([Rk, pad], axis=0)
            else:
                Rk = Rk[:self.K]

        sum_logp = torch.stack(logps).sum()
        sum_kl = torch.stack(kls).sum()
        sum_ent = torch.stack(ents).sum()
        return sum_logp, sum_kl, sum_ent, Rk, int(steps)

    def train(self, log_every=1, metrics_csv_path: Optional[str] = None):
        """Train GDPO and optionally write one CSV row per policy update."""
        eps = 1e-4
        metrics_file = None
        writer = None
        start_wall = time.time()
        if metrics_csv_path is not None:
            os.makedirs(os.path.dirname(metrics_csv_path), exist_ok=True)
            metrics_file = open(metrics_csv_path, "w", newline="")
            writer = csv.writer(metrics_file)
            writer.writerow([
                "Policy", "Update", "Steps", "StepsThisUpdate", "WallTime_s",
                "EpisodeRewardMean", "EpisodeRewardStd",
                "PolicyGradientLoss", "ValueLoss", "ExplainedVariance",
                "KL_per_step", "EntropyMean", "TotalLoss", "KLBeta"
            ])
            metrics_file.flush()

        try:
            while self.total_steps < self.cfg.total_env_steps:
                group = [self._rollout_one(env) for env in self.envs]

                sum_logps = torch.stack([g[0] for g in group])  # [G]
                sum_kls   = torch.stack([g[1] for g in group])  # [G]
                sum_ents  = torch.stack([g[2] for g in group])  # [G]
                steps     = torch.tensor([g[4] for g in group], dtype=torch.float32, device=self.device)  # [G]

                returns_per_func = torch.tensor(
                    np.stack([g[3] for g in group], axis=0), dtype=torch.float32, device=self.device
                )  # [G, K]
                returns_per_func = torch.nan_to_num(returns_per_func)

                steps_this_update = int(steps.sum().item())
                self.total_steps += steps_this_update

                # -------- GDPO advantage --------
                all_adv = []
                for k in range(self.K):
                    r_k = returns_per_func[:, k]          # [G]
                    m_k = r_k.mean()
                    s_k = r_k.std(unbiased=False)
                    adv_k = (r_k - m_k) / (s_k + eps)     # per-reward group norm
                    all_adv.append(adv_k)

                combined_adv = torch.stack(all_adv, dim=1)  # [G, K]
                pre_bn_adv = (combined_adv * self.reward_weights.unsqueeze(0)).nansum(dim=1)  # [G]

                bn_m = pre_bn_adv.mean()
                bn_s = pre_bn_adv.std(unbiased=False)
                advantages = (pre_bn_adv - bn_m) / (bn_s + eps)
                advantages = advantages.detach()

                # policy gradient + KL + entropy
                loss_pg = -(advantages * sum_logps).mean()

                kl_per_step = (sum_kls / torch.clamp(steps, min=1.0)).detach()
                mean_kl = float(kl_per_step.mean().item())

                loss_kl = self.kl_beta * (sum_kls.mean())
                loss_ent = -self.cfg.ent_coef * (sum_ents.mean())
                loss = loss_pg + loss_kl + loss_ent

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
                self.opt.step()

                self.update_id += 1

                if (self.update_id % self.cfg.ref_update_every) == 0:
                    self.ref_policy.load_state_dict(self.policy.state_dict())

                if self.cfg.adaptive_kl:
                    if mean_kl > self.cfg.target_kl * 1.5:
                        self.kl_beta = min(self.kl_beta * self.cfg.beta_mult, self.cfg.beta_max)
                    elif mean_kl < self.cfg.target_kl / 1.5:
                        self.kl_beta = max(self.kl_beta / self.cfg.beta_mult, self.cfg.beta_min)

                weighted_ret = (returns_per_func * self.reward_weights.unsqueeze(0)).sum(dim=1)
                entropy_mean = float((sum_ents / torch.clamp(steps, min=1.0)).mean().item())

                if writer is not None:
                    writer.writerow([
                        "GDPO", self.update_id, self.total_steps, steps_this_update, time.time() - start_wall,
                        float(weighted_ret.mean().item()), float(weighted_ret.std(unbiased=False).item()),
                        float(loss_pg.item()), np.nan, np.nan,
                        mean_kl, entropy_mean, float(loss.item()), float(self.kl_beta)
                    ])
                    metrics_file.flush()

                if (self.update_id % log_every) == 0:
                    print(
                        f"[GDPO] upd={self.update_id:04d} | env_steps={self.total_steps} | "
                        f"R_w(mean±std)={weighted_ret.mean().item():.2f}±{weighted_ret.std(unbiased=False).item():.2f} | "
                        f"loss_pg={loss_pg.item():.4f} | KL/step={mean_kl:.4f} | beta={self.kl_beta:.4f}"
                    )

            print("[GDPO] Training done.")
        finally:
            if metrics_file is not None:
                metrics_file.close()

    def save(self, path_prefix: str):
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        torch.save({
            "policy": self.policy.state_dict(),
            "ref_policy": self.ref_policy.state_dict(),
            "obs_mean": self.obs_rms.mean.detach().cpu(),
            "obs_var": self.obs_rms.var.detach().cpu(),
            "obs_count": float(self.obs_rms.count),
            "cfg": self.cfg.__dict__,
            "kl_beta": float(self.kl_beta),
            "reward_weights": self.reward_weights.detach().cpu(),
        }, path_prefix + ".pth")
        print("[GDPO] Saved:", path_prefix + ".pth")

    @staticmethod
    def load(path_pth: str, obs_dim: int, act_dim: int, device=DEVICE):
        ckpt = torch.load(path_pth, map_location=device)
        cfg = ActorOnlyConfig(**ckpt.get("cfg", {}))
        cfg.device = device

        reward_weights = ckpt.get("reward_weights", None)
        if reward_weights is None:
            reward_weights = torch.ones(4)
        reward_weights = reward_weights.to(device)

        policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(device)
        policy.load_state_dict(ckpt["policy"])

        ref = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(device)
        ref.load_state_dict(ckpt["ref_policy"])
        for p in ref.parameters():
            p.requires_grad = False

        rms = RunningMeanStd(shape=(obs_dim,), device=device)
        rms.mean = ckpt["obs_mean"].to(device)
        rms.var  = ckpt["obs_var"].to(device)
        rms.count = ckpt["obs_count"]

        kl_beta = float(ckpt.get("kl_beta", cfg.kl_beta))
        return policy, ref, rms, cfg, kl_beta, reward_weights




# ==========================================================
# 6B) GSPO Trainer (Group Sequence Policy Optimization)
# ==========================================================
class GSPOTrainer:
    """
    GSPO adaptation for AIRSG beam-tilt control.

    Core idea:
      - Treat each complete AIRSG episode/rollout as one sequence.
      - Estimate group-normalized sequence returns across multiple rollouts.
      - Use a sequence-level clipped likelihood-ratio objective, analogous to PPO,
        but without a critic/value model.

    Difference vs GRPO in this script:
      GRPO uses the sampled trajectory log-probability directly.
      GSPO stores the old sequence log-probability and performs a clipped
      sequence-level update. This usually improves training stability while
      keeping the actor-only structure.
    """
    def __init__(self, make_env_fn, obs_dim, act_dim, cfg: ActorOnlyConfig):
        self.make_env_fn = make_env_fn
        self.cfg = cfg
        self.device = cfg.device

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(self.device)
        self.ref_policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(self.device)
        self.ref_policy.load_state_dict(self.policy.state_dict())
        for p in self.ref_policy.parameters():
            p.requires_grad = False

        self.opt = optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.obs_rms = RunningMeanStd(shape=(obs_dim,), device=self.device)

        self.envs = [self.make_env_fn() for _ in range(cfg.group_size)]
        self.total_steps = 0
        self.update_id = 0
        self.kl_beta = float(cfg.kl_beta)

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:
                pass

    def _rollout_one(self, env):
        obs, _ = env.reset()
        done = False

        obs_seq = []
        act_seq = []
        old_logps, old_kls, old_ents = [], [], []
        rewards = []
        steps = 0

        for _ in range(self.cfg.max_steps_per_ep):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            self.obs_rms.update(obs_t)
            obs_n = self.obs_rms.normalize(obs_t)

            with torch.no_grad():
                a, logp, ent, mu, log_std = self.policy.sample(obs_n)
                mu_ref, log_std_ref = self.ref_policy(obs_n)
                kl = kl_normal(mu, log_std, mu_ref, log_std_ref).sum(dim=-1)

            action_np = a.squeeze(0).detach().cpu().numpy().astype(np.float32)
            obs, r, terminated, truncated, info = env.step(action_np)
            done = bool(terminated or truncated)

            obs_seq.append(obs_n.squeeze(0).detach())
            act_seq.append(a.squeeze(0).detach())
            old_logps.append(logp.squeeze(0).detach())
            old_kls.append(kl.squeeze(0).detach())
            old_ents.append(ent.squeeze(0).detach())
            rewards.append(float(r))

            steps += 1
            if done:
                break

        gamma = self.cfg.gamma
        disc = 1.0
        R = 0.0
        for rr in rewards:
            R += disc * rr
            disc *= gamma

        return {
            "obs": torch.stack(obs_seq),
            "actions": torch.stack(act_seq),
            "old_sum_logp": torch.stack(old_logps).sum().detach(),
            "old_sum_kl": torch.stack(old_kls).sum().detach(),
            "old_sum_ent": torch.stack(old_ents).sum().detach(),
            "return": float(R),
            "steps": int(steps),
        }

    def _sequence_logp_kl_entropy(self, traj):
        obs_seq = traj["obs"].to(self.device)
        act_seq = traj["actions"].to(self.device)
        logp, ent, mu, log_std = self.policy.log_prob_from_action(obs_seq, act_seq)
        with torch.no_grad():
            mu_ref, log_std_ref = self.ref_policy(obs_seq)
        kl = kl_normal(mu, log_std, mu_ref, log_std_ref).sum(dim=-1)
        return logp.sum(), kl.sum(), ent.sum()

    def train(self, log_every=1, metrics_csv_path: Optional[str] = None):
        """Train GSPO and optionally write one CSV row per group update."""
        metrics_file = None
        writer = None
        start_wall = time.time()
        if metrics_csv_path is not None:
            os.makedirs(os.path.dirname(metrics_csv_path), exist_ok=True)
            metrics_file = open(metrics_csv_path, "w", newline="")
            writer = csv.writer(metrics_file)
            writer.writerow([
                "Policy", "Update", "Steps", "StepsThisUpdate", "WallTime_s",
                "EpisodeRewardMean", "EpisodeRewardStd",
                "PolicyGradientLoss", "ValueLoss", "ExplainedVariance",
                "KL_per_step", "EntropyMean", "TotalLoss", "KLBeta"
            ])
            metrics_file.flush()

        try:
            while self.total_steps < self.cfg.total_env_steps:
                group = [self._rollout_one(env) for env in self.envs]

                old_sum_logps = torch.stack([g["old_sum_logp"] for g in group]).to(self.device)  # [G]
                rets = torch.tensor([g["return"] for g in group], dtype=torch.float32, device=self.device)
                steps = torch.tensor([g["steps"] for g in group], dtype=torch.float32, device=self.device)

                steps_this_update = int(steps.sum().item())
                self.total_steps += steps_this_update

                adv = (rets - rets.mean()) / (rets.std(unbiased=False) + 1e-8)
                adv = adv.detach()

                last_loss = None
                last_loss_pg = None
                last_mean_kl = 0.0
                last_entropy_mean = 0.0

                for _epoch in range(max(1, int(self.cfg.gspo_epochs))):
                    new_sum_logps = []
                    sum_kls = []
                    sum_ents = []
                    for traj in group:
                        slp, skl, sent = self._sequence_logp_kl_entropy(traj)
                        new_sum_logps.append(slp)
                        sum_kls.append(skl)
                        sum_ents.append(sent)

                    new_sum_logps = torch.stack(new_sum_logps)
                    sum_kls = torch.stack(sum_kls)
                    sum_ents = torch.stack(sum_ents)

                    log_ratio = new_sum_logps - old_sum_logps
                    ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                    clipped_ratio = torch.clamp(ratio, 1.0 - self.cfg.gspo_clip_range, 1.0 + self.cfg.gspo_clip_range)
                    loss_pg = -torch.min(ratio * adv, clipped_ratio * adv).mean()

                    kl_per_step = (sum_kls / torch.clamp(steps, min=1.0)).detach()
                    mean_kl = float(kl_per_step.mean().item())

                    loss_kl = self.kl_beta * sum_kls.mean()
                    loss_ent = -self.cfg.ent_coef * sum_ents.mean()
                    loss = loss_pg + loss_kl + loss_ent

                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.grad_clip)
                    self.opt.step()

                    last_loss = loss
                    last_loss_pg = loss_pg
                    last_mean_kl = mean_kl
                    last_entropy_mean = float((sum_ents / torch.clamp(steps, min=1.0)).mean().item())

                self.update_id += 1

                if (self.update_id % self.cfg.ref_update_every) == 0:
                    self.ref_policy.load_state_dict(self.policy.state_dict())

                if self.cfg.adaptive_kl:
                    if last_mean_kl > self.cfg.target_kl * 1.5:
                        self.kl_beta = min(self.kl_beta * self.cfg.beta_mult, self.cfg.beta_max)
                    elif last_mean_kl < self.cfg.target_kl / 1.5:
                        self.kl_beta = max(self.kl_beta / self.cfg.beta_mult, self.cfg.beta_min)

                if writer is not None:
                    writer.writerow([
                        "GSPO", self.update_id, self.total_steps, steps_this_update, time.time() - start_wall,
                        float(rets.mean().item()), float(rets.std(unbiased=False).item()),
                        float(last_loss_pg.item()) if last_loss_pg is not None else np.nan,
                        np.nan, np.nan,
                        last_mean_kl, last_entropy_mean,
                        float(last_loss.item()) if last_loss is not None else np.nan,
                        float(self.kl_beta)
                    ])
                    metrics_file.flush()

                if (self.update_id % log_every) == 0:
                    print(
                        f"[GSPO] upd={self.update_id:04d} | env_steps={self.total_steps} | "
                        f"R(mean±std)={rets.mean().item():.2f}±{rets.std(unbiased=False).item():.2f} | "
                        f"loss_pg={last_loss_pg.item() if last_loss_pg is not None else float('nan'):.4f} | "
                        f"KL/step={last_mean_kl:.4f} | beta={self.kl_beta:.4f} | "
                        f"clip={self.cfg.gspo_clip_range:.2f}"
                    )

            print("[GSPO] Training done.")
        finally:
            if metrics_file is not None:
                metrics_file.close()

    def save(self, path_prefix: str):
        os.makedirs(os.path.dirname(path_prefix), exist_ok=True)
        torch.save({
            "policy": self.policy.state_dict(),
            "ref_policy": self.ref_policy.state_dict(),
            "obs_mean": self.obs_rms.mean.detach().cpu(),
            "obs_var": self.obs_rms.var.detach().cpu(),
            "obs_count": float(self.obs_rms.count),
            "cfg": self.cfg.__dict__,
            "kl_beta": float(self.kl_beta),
        }, path_prefix + ".pth")
        print("[GSPO] Saved:", path_prefix + ".pth")

    @staticmethod
    def load(path_pth: str, obs_dim: int, act_dim: int, device=DEVICE):
        ckpt = torch.load(path_pth, map_location=device)
        cfg = ActorOnlyConfig(**ckpt.get("cfg", {}))
        cfg.device = device

        policy = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(device)
        policy.load_state_dict(ckpt["policy"])

        ref = SquashedGaussianPolicy(obs_dim, act_dim, hidden=256).to(device)
        ref.load_state_dict(ckpt["ref_policy"])
        for p in ref.parameters():
            p.requires_grad = False

        rms = RunningMeanStd(shape=(obs_dim,), device=device)
        rms.mean = ckpt["obs_mean"].to(device)
        rms.var = ckpt["obs_var"].to(device)
        rms.count = ckpt["obs_count"]

        kl_beta = float(ckpt.get("kl_beta", cfg.kl_beta))
        return policy, ref, rms, cfg, kl_beta


# ==========================================================
# 7) Train or load GRPO / GDPO / GSPO
# ==========================================================
def get_obs_act_dims() -> Tuple[int, int]:
    tmp = make_env_eval()
    env0 = tmp.env if hasattr(tmp, "env") else tmp
    obs_dim = env0.observation_space.shape[0]
    act_dim = env0.action_space.shape[0]
    tmp.close()
    return obs_dim, act_dim

# OBS_DIM and ACT_DIM are set in main() after scenario initialization.

def train_or_load_grpo() -> str:
    os.makedirs(CKPT_DIR_GRPO, exist_ok=True)
    ckpt = os.path.join(CKPT_DIR_GRPO, "grpo_tilt_final.pth")
    if os.path.exists(ckpt):
        print("[GRPO] Found existing checkpoint. Skipping training.")
        return ckpt

    cfg = ActorOnlyConfig(
        total_env_steps=TOTAL_STEPS_GRPO,
        group_size=8,
        lr=1e-4,
        kl_beta=0.03,
        ent_coef=0.001,
        ref_update_every=2,
        max_steps_per_ep=ENV_MAX_STEPS,
        gamma=0.99,
        device=DEVICE,
        seed=0,
        adaptive_kl=True,
        target_kl=0.02,
    )

    trainer = GRPOTrainer(make_env_fn=make_env_eval, obs_dim=OBS_DIM, act_dim=ACT_DIM, cfg=cfg)
    trainer.train(log_every=1, metrics_csv_path=CSV_TRAIN_GRPO)
    trainer.save(os.path.join(CKPT_DIR_GRPO, "grpo_tilt_final"))
    trainer.close()
    return ckpt

def train_or_load_gdpo() -> str:
    os.makedirs(CKPT_DIR_GDPO, exist_ok=True)
    ckpt = os.path.join(CKPT_DIR_GDPO, "gdpo_tilt_final.pth")
    if os.path.exists(ckpt):
        print("[GDPO] Found existing checkpoint. Skipping training.")
        return ckpt

    cfg = ActorOnlyConfig(
        total_env_steps=TOTAL_STEPS_GDPO,
        group_size=8,
        lr=1e-4,
        kl_beta=0.03,
        ent_coef=0.001,
        ref_update_every=2,
        max_steps_per_ep=ENV_MAX_STEPS,
        gamma=0.99,
        device=DEVICE,
        seed=0,
        adaptive_kl=True,
        target_kl=0.02,
    )

    # reward weights correspond to env reward_components:
    # [meanQoS, minQoS, -tilt_change_deg, -failure]
    reward_weights = torch.tensor(
        [REWARD_ALPHA_MEAN, (1.0 - REWARD_ALPHA_MEAN), REWARD_LAMBDA_TILT, FAILURE_WEIGHT],
        dtype=torch.float32
    )

    trainer = GDPOTrainer(make_env_fn=make_env_eval, obs_dim=OBS_DIM, act_dim=ACT_DIM, cfg=cfg, reward_weights=reward_weights)
    trainer.train(log_every=1, metrics_csv_path=CSV_TRAIN_GDPO)
    trainer.save(os.path.join(CKPT_DIR_GDPO, "gdpo_tilt_final"))
    trainer.close()
    return ckpt




def train_or_load_gspo() -> str:
    os.makedirs(CKPT_DIR_GSPO, exist_ok=True)
    ckpt = os.path.join(CKPT_DIR_GSPO, "gspo_tilt_final.pth")
    if os.path.exists(ckpt):
        print("[GSPO] Found existing checkpoint. Skipping training.")
        return ckpt

    cfg = ActorOnlyConfig(
        total_env_steps=TOTAL_STEPS_GSPO,
        group_size=8,
        lr=1e-4,
        kl_beta=0.03,
        ent_coef=0.001,
        ref_update_every=2,
        max_steps_per_ep=ENV_MAX_STEPS,
        gamma=0.99,
        device=DEVICE,
        seed=0,
        adaptive_kl=True,
        target_kl=0.02,
        gspo_clip_range=0.20,
        gspo_epochs=4,
    )

    trainer = GSPOTrainer(make_env_fn=make_env_eval, obs_dim=OBS_DIM, act_dim=ACT_DIM, cfg=cfg)
    trainer.train(log_every=1, metrics_csv_path=CSV_TRAIN_GSPO)
    trainer.save(os.path.join(CKPT_DIR_GSPO, "gspo_tilt_final"))
    trainer.close()
    return ckpt


# ==========================================================
# 8) Evaluation helpers + CSV logger (consistent for 6 policies)
# ==========================================================
def _ensure_mbps_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure throughput columns exist for every UE in a variable-size network."""
    pct_cols = _ue_percent_cols(df)
    for pct_col in pct_cols:
        idx = re.fullmatch(r"UE(\d+)_QoS_percent", pct_col).group(1)
        mbps_col = f"UE{idx}_QoS_Mbps"
        if mbps_col not in df.columns:
            df[mbps_col] = (pd.to_numeric(df[pct_col], errors="coerce") / 100.0) * TARGET_RATE_MBPS

    ue_mbps = _ue_mbps_cols(df)
    if ue_mbps:
        vals = df[ue_mbps].apply(pd.to_numeric, errors="coerce")
        if "Avg_QoS_Mbps" not in df.columns:
            df["Avg_QoS_Mbps"] = vals.mean(axis=1)
        if "Min_QoS_Mbps" not in df.columns:
            df["Min_QoS_Mbps"] = vals.min(axis=1)

    if "Avg_QoS_Mbps" not in df.columns and "Avg_QoS_percent" in df.columns:
        df["Avg_QoS_Mbps"] = (pd.to_numeric(df["Avg_QoS_percent"], errors="coerce") / 100.0) * TARGET_RATE_MBPS
    if "Min_QoS_Mbps" not in df.columns and "Min_QoS_percent" in df.columns:
        df["Min_QoS_Mbps"] = (pd.to_numeric(df["Min_QoS_percent"], errors="coerce") / 100.0) * TARGET_RATE_MBPS
    return df


def rollout_to_csv(
    scheme_name: str,
    make_env_fn,
    out_csv_path: str,
    episodes: int,
    policy: str,
    fixed_tilt_deg: float = 0.0,
    seed: int = 0,
    ppo_model_path: Optional[str] = None,
    vecnorm_path: Optional[str] = None,
    grpo_pth_path: Optional[str] = None,
    gdpo_pth_path: Optional[str] = None,
    gspo_pth_path: Optional[str] = None,
    deterministic: bool = True,
):
    """Evaluate a policy and write a variable-size CSV for 3 cells / 12 UEs."""
    np.random.seed(seed)

    env = DummyVecEnv([make_env_fn])
    env0 = env.envs[0].env if hasattr(env.envs[0], "env") else env.envs[0]

    # PPO loader
    ppo = None
    if policy == "ppo":
        assert ppo_model_path is not None and vecnorm_path is not None
        env = VecNormalize.load(vecnorm_path, env)
        env.training = False
        env.norm_reward = False
        ppo = PPO.load(ppo_model_path)
        ppo.set_env(env)
        env0 = env.venv.envs[0].env if hasattr(env.venv.envs[0], "env") else env.venv.envs[0]

    # GRPO loader
    grpo_policy = None
    grpo_rms = None
    if policy == "grpo":
        assert grpo_pth_path is not None
        grpo_policy, _, grpo_rms, _, _ = GRPOTrainer.load(grpo_pth_path, obs_dim=OBS_DIM, act_dim=ACT_DIM, device=DEVICE)

    # GDPO loader
    gdpo_policy = None
    gdpo_rms = None
    if policy == "gdpo":
        assert gdpo_pth_path is not None
        gdpo_policy, _, gdpo_rms, _, _, _ = GDPOTrainer.load(gdpo_pth_path, obs_dim=OBS_DIM, act_dim=ACT_DIM, device=DEVICE)

    # GSPO loader
    gspo_policy = None
    gspo_rms = None
    if policy == "gspo":
        assert gspo_pth_path is not None
        gspo_policy, _, gspo_rms, _, _ = GSPOTrainer.load(gspo_pth_path, obs_dim=OBS_DIM, act_dim=ACT_DIM, device=DEVICE)

    max_ue = int(getattr(env0, "max_ue", EXPECTED_UES))
    cell_num = int(getattr(env0, "cell_num", EXPECTED_CELLS))

    # fixed action helper (absolute tilt)
    def fixed_action():
        tmin, tmax = env0.tilt_min, env0.tilt_max
        a = 2.0 * (fixed_tilt_deg - tmin) / (tmax - tmin) - 1.0
        return np.full((1, cell_num), np.clip(a, -1.0, 1.0), dtype=np.float32)

    ue_xy_cols = []
    for u in range(1, max_ue + 1):
        ue_xy_cols += [f"UE{u}_x", f"UE{u}_y"]
    cell_cols = [f"cell_{c}_tilt" for c in range(1, cell_num + 1)]
    ue_pct_cols = [f"UE{u}_QoS_percent" for u in range(1, max_ue + 1)]
    ue_mbps_cols = [f"UE{u}_QoS_Mbps" for u in range(1, max_ue + 1)]

    header = (
        ["Scheme", "Episode", "Steps"]
        + ue_xy_cols
        + cell_cols
        + ue_pct_cols
        + ["Avg_QoS_percent", "Min_QoS_percent", "tilt_change_deg", "reward", "time_s", "failure", "terminated_reason", "error"]
        + ue_mbps_cols
        + ["Avg_QoS_Mbps", "Min_QoS_Mbps"]
    )
    rows = []

    for ep in range(1, episodes + 1):
        obs = env.reset()
        done = [False]
        step_count = 0

        while not done[0]:
            step_count += 1

            if policy == "ppo":
                action, _ = ppo.predict(obs, deterministic=deterministic)

            elif policy == "grpo":
                obs_np = obs.squeeze(0)
                obs_t = torch.tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                obs_n = grpo_rms.normalize(obs_t)
                a = grpo_policy.act_deterministic(obs_n) if deterministic else grpo_policy.sample(obs_n)[0]
                action = a.detach().cpu().numpy().astype(np.float32)

            elif policy == "gdpo":
                obs_np = obs.squeeze(0)
                obs_t = torch.tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                obs_n = gdpo_rms.normalize(obs_t)
                a = gdpo_policy.act_deterministic(obs_n) if deterministic else gdpo_policy.sample(obs_n)[0]
                action = a.detach().cpu().numpy().astype(np.float32)

            elif policy == "gspo":
                obs_np = obs.squeeze(0)
                obs_t = torch.tensor(obs_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                obs_n = gspo_rms.normalize(obs_t)
                a = gspo_policy.act_deterministic(obs_n) if deterministic else gspo_policy.sample(obs_n)[0]
                action = a.detach().cpu().numpy().astype(np.float32)

            elif policy == "fixed":
                action = fixed_action()

            elif policy == "random":
                action = np.random.uniform(-1.0, 1.0, size=(1, cell_num)).astype(np.float32)

            else:
                raise ValueError("policy must be one of: ppo, grpo, gdpo, gspo, fixed, random")

            obs, r, done, info = env.step(action)
            info0 = info[0] if isinstance(info, (list, tuple)) else info

            ue_x = _pad_vector(info0.get("ue_x"), max_ue)
            ue_y = _pad_vector(info0.get("ue_y"), max_ue)
            ue_q = _pad_vector(info0.get("ue_qos_percent"), max_ue)
            tilts = _pad_vector(info0.get("cell_tilt_deg"), cell_num)

            avg_q = float(info0.get("avg_qos_percent", np.nan))
            min_q = float(info0.get("min_qos_percent", np.nan))
            tilt_change = float(info0.get("tilt_change_deg", np.nan))
            t_s = float(info0.get("time", np.nan))

            failure = int(info0.get("failure", 0))
            term_reason = str(info0.get("terminated_reason", ""))
            err = str(info0.get("error", ""))

            ue_q_mbps = (ue_q / 100.0) * TARGET_RATE_MBPS
            avg_mbps = float(np.nanmean(ue_q_mbps)) if np.any(~np.isnan(ue_q_mbps)) else np.nan
            min_mbps = float(np.nanmin(ue_q_mbps)) if np.any(~np.isnan(ue_q_mbps)) else np.nan
            r_scalar = float(np.asarray(r).flatten()[0])

            row = [scheme_name, ep, step_count]
            for u in range(max_ue):
                row += [float(ue_x[u]), float(ue_y[u])]
            row += [float(v) for v in tilts]
            row += [float(v) for v in ue_q]
            row += [float(avg_q), float(min_q), float(tilt_change), r_scalar, float(t_s), failure, term_reason, err]
            row += [float(v) for v in ue_q_mbps]
            row += [float(avg_mbps), float(min_mbps)]
            rows.append(row)

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    with open(out_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    env.close()
    print(f"[OK] Saved {len(rows)} rows -> {out_csv_path}")


# ==========================================================
# 9) Plotting + GIF animation (optional, but handy)
# ==========================================================

# ==========================================================
# 9A) Training metric extraction and plotting
# ==========================================================
def _find_latest_tensorboard_run(tb_root: str) -> Optional[str]:
    """Return newest directory containing TensorBoard scalar event files."""
    if not os.path.exists(tb_root):
        return None
    candidate_dirs = []
    for root, _, files in os.walk(tb_root):
        if any(f.startswith("events.out.tfevents") for f in files):
            candidate_dirs.append(root)
    if not candidate_dirs:
        return None
    return max(candidate_dirs, key=os.path.getmtime)


def extract_ppo_tensorboard_to_csv(tb_root: str, out_csv_path: str = CSV_TRAIN_PPO) -> Optional[str]:
    """Extract PPO training metrics from SB3 TensorBoard logs into a common CSV format."""
    if event_accumulator is None:
        print("[WARN] tensorboard is not installed; cannot extract PPO TensorBoard metrics.")
        print("       Install with: python -m pip install tensorboard")
        return None

    latest_run = _find_latest_tensorboard_run(tb_root)
    if latest_run is None:
        print(f"[WARN] No TensorBoard event files found under {tb_root}")
        return None

    ea = event_accumulator.EventAccumulator(latest_run)
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars", []))

    tag_to_col = {
        "rollout/ep_rew_mean": "EpisodeRewardMean",
        "train/policy_gradient_loss": "PolicyGradientLoss",
        "train/value_loss": "ValueLoss",
        "train/explained_variance": "ExplainedVariance",
        "train/approx_kl": "KL_per_step",
        "train/entropy_loss": "EntropyMean",
        "train/loss": "TotalLoss",
    }

    by_step: Dict[int, Dict[str, float]] = {}
    for tag, col in tag_to_col.items():
        if tag not in scalar_tags:
            continue
        for e in ea.Scalars(tag):
            by_step.setdefault(int(e.step), {})[col] = float(e.value)

    if not by_step:
        print(f"[WARN] TensorBoard run found, but required scalar tags are missing: {latest_run}")
        return None

    rows = []
    for i, step in enumerate(sorted(by_step.keys()), start=1):
        d = by_step[step]
        rows.append({
            "Policy": "PPO",
            "Update": i,
            "Steps": step,
            "StepsThisUpdate": np.nan,
            "WallTime_s": np.nan,
            "EpisodeRewardMean": d.get("EpisodeRewardMean", np.nan),
            "EpisodeRewardStd": np.nan,
            "PolicyGradientLoss": d.get("PolicyGradientLoss", np.nan),
            "ValueLoss": d.get("ValueLoss", np.nan),
            "ExplainedVariance": d.get("ExplainedVariance", np.nan),
            "KL_per_step": d.get("KL_per_step", np.nan),
            # SB3 entropy_loss is negative entropy coefficient convention; keep raw value.
            "EntropyMean": d.get("EntropyMean", np.nan),
            "TotalLoss": d.get("TotalLoss", np.nan),
            "KLBeta": np.nan,
        })

    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv_path, index=False)
    print(f"[OK] Extracted PPO TensorBoard metrics: {out_csv_path}")
    print(f"     Source TensorBoard run: {latest_run}")
    return out_csv_path


def _load_training_metric_csv(path: str, policy: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        print(f"[WARN] Missing training metric CSV for {policy}: {path}")
        return None
    df = pd.read_csv(path)
    if len(df) == 0:
        print(f"[WARN] Empty training metric CSV for {policy}: {path}")
        return None
    return df


def plot_training_key_metrics(train_csv_map: Dict[str, str]):
    """Plot Episode Reward, Policy Loss, Value Loss, and Explained Variance for PPO/GRPO/GDPO/GSPO."""
    dfs = {}
    for policy, path in train_csv_map.items():
        df = _load_training_metric_csv(path, policy)
        if df is not None:
            dfs[policy] = df

    if not dfs:
        print("[WARN] No training metric CSV files found. Skipping training metric plots.")
        return

    print("\n=== Training Metric Summary ===")
    summary_rows = []
    for policy, df in dfs.items():
        last = df.iloc[-1]
        summary_rows.append({
            "Policy": policy,
            "FinalSteps": last.get("Steps", np.nan),
            "FinalEpisodeRewardMean": last.get("EpisodeRewardMean", np.nan),
            "FinalPolicyGradientLoss": last.get("PolicyGradientLoss", np.nan),
            "FinalValueLoss": last.get("ValueLoss", np.nan),
            "FinalExplainedVariance": last.get("ExplainedVariance", np.nan),
            "FinalKL_per_step": last.get("KL_per_step", np.nan),
        })
    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(TRAIN_METRICS_DIR, "training_summary_ppo_grpo_gdpo_gspo.csv"), index=False)

    metric_specs = [
        ("EpisodeRewardMean", "Average Episode Reward", "Reward"),
        ("PolicyGradientLoss", "Policy Gradient / Actor Loss", "Loss"),
        ("ValueLoss", "Value Function Loss", "Loss"),
        ("ExplainedVariance", "Explained Variance", "Variance"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.ravel()
    for ax, (col, title, ylabel) in zip(axes, metric_specs):
        plotted = False
        for policy, df in dfs.items():
            if col not in df.columns:
                continue
            y = pd.to_numeric(df[col], errors="coerce")
            if y.notna().sum() == 0:
                continue
            x = pd.to_numeric(df.get("Steps", pd.Series(np.arange(len(df)))), errors="coerce")
            ax.plot(x, y, linewidth=2, label=policy)
            plotted = True
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if col == "ExplainedVariance":
            ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)
        if not plotted:
            ax.text(0.5, 0.5, "N/A for actor-only GRPO/GDPO/GSPO", ha="center", va="center", transform=ax.transAxes)
        ax.legend(loc="best")

    plt.tight_layout()
    out_png = os.path.join(FIG_DIR, "training_key_metrics_ppo_grpo_gdpo_gspo.png")
    plt.savefig(out_png, dpi=200)
    print(f"[OK] Saved training metric figure: {out_png}")
    plt.show()


def plot_evaluation_throughput_three(csv_map: Dict[str, str]):
    """Plot 12-UE throughput comparison for PPO, GRPO, GDPO, and GSPO."""
    policies = ["PPO", "GRPO", "GDPO", "GSPO"]
    dfs = {}
    for policy in policies:
        path = csv_map.get(policy)
        if path is None or not os.path.exists(path):
            print(f"[WARN] Missing evaluation CSV for {policy}: {path}")
            continue
        df = pd.read_csv(path)
        df = _ensure_mbps_cols(df)
        dfs[policy] = df

    if not dfs:
        print("[WARN] No PPO/GRPO/GDPO/GSPO evaluation CSV files found. Skipping throughput plots.")
        return

    summary_rows = []
    for policy, df in dfs.items():
        ue_cols = _ue_mbps_cols(df)
        if not ue_cols:
            print(f"[WARN] No UE throughput columns found for {policy}.")
            continue
        vals = df[ue_cols].apply(pd.to_numeric, errors="coerce")
        avg = pd.to_numeric(df.get("Avg_QoS_Mbps", vals.mean(axis=1)), errors="coerce")
        mn = pd.to_numeric(df.get("Min_QoS_Mbps", vals.min(axis=1)), errors="coerce")
        summary_rows.append({
            "Policy": policy,
            "NumUEs": len(ue_cols),
            f"AllUE_mean_{THROUGHPUT_UNIT_LABEL}": vals.stack().mean(),
            f"AvgUE_mean_{THROUGHPUT_UNIT_LABEL}": avg.mean(),
            f"WorstUE_mean_{THROUGHPUT_UNIT_LABEL}": mn.mean(),
            "AllUE_mean_abs_gap_to_target": (vals - TARGET_THROUGHPUT_BPSHZ).abs().stack().mean(),
            "WorstUE_mean_abs_gap_to_target": (mn - TARGET_THROUGHPUT_BPSHZ).abs().mean(),
            "AllUE_percent_samples_at_or_above_target": 100.0 * (vals >= TARGET_THROUGHPUT_BPSHZ).stack().mean(),
            "WorstUE_percent_steps_at_or_above_target": 100.0 * (mn >= TARGET_THROUGHPUT_BPSHZ).mean(),
        })
    S = pd.DataFrame(summary_rows)
    out_summary = os.path.join(OUTDIR, "eval_throughput_summary_12ue_3cell_ppo_grpo_gdpo_gspo.csv")
    S.to_csv(out_summary, index=False)
    print("\n=== Evaluation Throughput Summary: 12 UEs / 3 Cells ===")
    print(S.to_string(index=False))
    print(f"[OK] Saved evaluation throughput summary: {out_summary}")

    # 1) Compact comparison: average and worst-UE throughput over all 100 steps.
    plt.figure(figsize=(10.5, 5.8))
    for policy, df in dfs.items():
        df = _ensure_mbps_cols(df)
        avg = df.groupby("Steps")["Avg_QoS_Mbps"].mean()
        mn = df.groupby("Steps")["Min_QoS_Mbps"].mean()
        plt.plot(avg.index, avg.values, linewidth=2.0, label=f"{policy} Avg")
        plt.plot(mn.index, mn.values, linestyle="--", linewidth=1.5, label=f"{policy} Worst UE")
    plt.axhline(TARGET_THROUGHPUT_BPSHZ, linestyle=":", linewidth=1.6, label=f"Target = {TARGET_THROUGHPUT_BPSHZ:g} {THROUGHPUT_UNIT_LABEL}")
    plt.xlim(1, ENV_MAX_STEPS)
    plt.xlabel("Step")
    plt.ylabel(f"Throughput ({THROUGHPUT_UNIT_LABEL})")
    plt.title("12-UE / 3-Cell Throughput Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", ncol=2)
    plt.tight_layout()
    out_png1 = os.path.join(FIG_DIR, "eval_avg_worst_throughput_12ue_3cell_ppo_grpo_gdpo_gspo.png")
    plt.savefig(out_png1, dpi=220)
    print(f"[OK] Saved 12-UE average/worst throughput figure: {out_png1}")
    plt.show()

    # 2) Heatmap: all UE throughputs over time for each policy.
    n_pol = len(dfs)
    fig, axes = plt.subplots(n_pol, 1, figsize=(12.0, 3.0 * n_pol), sharex=True)
    if n_pol == 1:
        axes = [axes]
    for ax, (policy, df) in zip(axes, dfs.items()):
        df = _ensure_mbps_cols(df)
        ue_cols = _ue_mbps_cols(df)
        if not ue_cols:
            ax.text(0.5, 0.5, f"No UE columns for {policy}", ha="center", va="center", transform=ax.transAxes)
            continue
        # Average over evaluation episodes for each step, then transpose to UE x Step.
        step_ue = df.groupby("Steps")[ue_cols].mean().reindex(range(1, ENV_MAX_STEPS + 1))
        im = ax.imshow(step_ue.to_numpy().T, aspect="auto", origin="lower", interpolation="nearest")
        ax.set_title(f"{policy}: per-UE throughput heatmap")
        ax.set_ylabel("UE index")
        ax.set_yticks([0, len(ue_cols)//2, len(ue_cols)-1])
        ax.set_yticklabels(["1", str(len(ue_cols)//2 + 1), str(len(ue_cols))])
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
        cbar.set_label(THROUGHPUT_UNIT_LABEL)
    axes[-1].set_xlabel("Step")
    plt.tight_layout()
    out_png2 = os.path.join(FIG_DIR, "eval_ue_heatmap_12ue_3cell_ppo_grpo_gdpo_gspo.png")
    plt.savefig(out_png2, dpi=220)
    print(f"[OK] Saved 12-UE throughput heatmap figure: {out_png2}")
    plt.show()

    # 3) Cell tilt comparison: average tilt trajectory for 3 BS/cells.
    fig, axes = plt.subplots(1, len(dfs), figsize=(5.2 * len(dfs), 4.2), sharey=True)
    if len(dfs) == 1:
        axes = [axes]
    for ax, (policy, df) in zip(axes, dfs.items()):
        cell_cols = _cell_tilt_cols(df)
        if not cell_cols:
            ax.text(0.5, 0.5, f"No cell tilt columns for {policy}", ha="center", va="center", transform=ax.transAxes)
            continue
        for col in cell_cols:
            s = df.groupby("Steps")[col].mean()
            ax.plot(s.index, s.values, linewidth=1.1, label=col.replace("cell_", "BS").replace("_tilt", ""))
        ax.set_title(f"{policy}: BS tilt")
        ax.set_xlabel("Step")
        ax.set_xlim(1, ENV_MAX_STEPS)
        ax.grid(True, alpha=0.3)
        if len(cell_cols) <= 8:
            ax.legend(fontsize=8, loc="best")
    axes[0].set_ylabel("Tilt (deg)")
    plt.tight_layout()
    out_png3 = os.path.join(FIG_DIR, "eval_bs_tilt_12ue_3cell_ppo_grpo_gdpo_gspo.png")
    plt.savefig(out_png3, dpi=220)
    print(f"[OK] Saved 3-cell BS tilt figure: {out_png3}")
    plt.show()

def quick_summary_and_plot(csv_map: Dict[str, str]):
    dfs = {}
    print("\n=== CSV Sanity Check ===")
    for scheme, path in csv_map.items():
        if not os.path.exists(path):
            print(f"[MISSING] {scheme}: {path}")
            continue
        df = pd.read_csv(path)
        df = _ensure_mbps_cols(df)
        dfs[scheme] = df
        print(f"[OK] {scheme}: {path} | rows={len(df)} | episodes={df['Episode'].nunique()} | steps(max)={df['Steps'].max()}")

    if not dfs:
        print("No CSVs found to summarize.")
        return

    # summary
    rows = []
    for scheme, df in dfs.items():
        rows.append([scheme, df["reward"].mean(), df["Avg_QoS_Mbps"].mean()])
    S = pd.DataFrame(rows, columns=["Scheme", "MeanReward", "MeanAvgQoS_Mbps"]).sort_values("MeanAvgQoS_Mbps", ascending=False)
    print("\n=== Quick Summary (over all steps) ===")
    print(S.to_string(index=False))
    S.to_csv(os.path.join(OUTDIR, "summary.csv"), index=False)

    # plot Avg QoS vs step (mean±std)
    plt.figure(figsize=(8.2, 4.8))
    for scheme, df in dfs.items():
        g = df.groupby("Steps")["Avg_QoS_Mbps"]
        m = g.mean()
        s = g.std()
        plt.plot(m.index, m.values, label=scheme)
        plt.fill_between(m.index, (m - s).values, (m + s).values, alpha=0.12)

    plt.axhline(TARGET_THROUGHPUT_BPSHZ, linestyle="--", alpha=0.7, label=f"Target {TARGET_THROUGHPUT_BPSHZ:.0f} {THROUGHPUT_UNIT_LABEL}")
    plt.xlabel("Step")
    plt.ylabel(f"Avg Throughput ({THROUGHPUT_UNIT_LABEL})")
    plt.title("Average QoS Throughput vs Step (mean ± std over episodes)")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, "avg_qos_vs_step.png"), dpi=200)
    plt.show()

def animate_from_csv(csv_map: Dict[str, str], episode=1, fps=6):
    """Create one GIF per scheme using dynamic UE/cell columns.

    For the 3-cell/12-UE scenario, each frame shows:
      (1) all UE positions and their trajectories,
      (2) the three BS electrical tilts,
      (3) all 12 UE QoS-throughput bars with the target line.
    """
    def animate_scheme(scheme: str):
        csv_path = csv_map[scheme]
        if not os.path.exists(csv_path):
            print(f"[WARN] Missing CSV for animation: {scheme}: {csv_path}")
            return

        df = pd.read_csv(csv_path)
        df = _ensure_mbps_cols(df)
        d = df[df["Episode"] == episode].copy()
        if len(d) == 0:
            print(f"[WARN] No rows for animation episode={episode}: {scheme}")
            return
        d = d.sort_values("Steps").reset_index(drop=True)

        ue_x_cols = _extract_indexed_cols(d, r"UE(\d+)_x")
        ue_y_cols = _extract_indexed_cols(d, r"UE(\d+)_y")
        ue_q_cols = _ue_mbps_cols(d)
        cell_cols = _cell_tilt_cols(d)

        n_ues = min(len(ue_x_cols), len(ue_y_cols), len(ue_q_cols))
        n_cells = len(cell_cols)

        if n_ues == 0 or n_cells == 0:
            print(f"[WARN] Animation skipped for {scheme}: missing UE/cell columns.")
            return

        ue_x_cols = ue_x_cols[:n_ues]
        ue_y_cols = ue_y_cols[:n_ues]
        ue_q_cols = ue_q_cols[:n_ues]

        x_all = d[ue_x_cols].to_numpy(dtype=float).ravel()
        y_all = d[ue_y_cols].to_numpy(dtype=float).ravel()
        x_min, x_max = np.nanmin(x_all), np.nanmax(x_all)
        y_min, y_max = np.nanmin(y_all), np.nanmax(y_all)
        pad_x = 0.08 * (x_max - x_min + 1e-6)
        pad_y = 0.08 * (y_max - y_min + 1e-6)

        tilt_all = d[cell_cols].to_numpy(dtype=float).ravel()
        tmin, tmax = np.nanmin(tilt_all), np.nanmax(tilt_all)
        tpad = max(1.0, 0.12 * (tmax - tmin + 1e-6))

        q_all = d[ue_q_cols].to_numpy(dtype=float).ravel()
        qmin, qmax = np.nanmin(q_all), np.nanmax(q_all)
        qpad = max(0.5, 0.10 * (qmax - qmin + 1e-6))

        fig = plt.figure(figsize=(12.5, 4.2))
        ax_xy   = fig.add_axes([0.055, 0.15, 0.30, 0.74])
        ax_tilt = fig.add_axes([0.405, 0.15, 0.22, 0.74])
        ax_qos  = fig.add_axes([0.680, 0.15, 0.29, 0.74])

        # Panel 1: UE positions
        ax_xy.set_title("UE positions (x,y)")
        ax_xy.set_xlabel("x (m)")
        ax_xy.set_ylabel("y (m)")
        ax_xy.grid(True, alpha=0.3)
        ax_xy.set_xlim(x_min - pad_x, x_max + pad_x)
        ax_xy.set_ylim(y_min - pad_y, y_max + pad_y)

        scatter = ax_xy.scatter([], [], s=42)
        traj_lines = []
        for _ in range(n_ues):
            line, = ax_xy.plot([], [], linewidth=0.9, alpha=0.75)
            traj_lines.append(line)

        # Panel 2: BS tilt bars
        ax_tilt.set_title("BS tilts (deg)")
        ax_tilt.set_xlabel("Base station")
        ax_tilt.set_ylabel("Tilt (deg)")
        ax_tilt.grid(True, axis="y", alpha=0.3)
        ax_tilt.set_ylim(tmin - tpad, tmax + tpad)
        tilt_labels = [f"BS{i}" for i in range(1, n_cells + 1)]
        tilt_bars = ax_tilt.bar(tilt_labels, np.zeros(n_cells))

        # Panel 3: per-UE QoS bars
        ax_qos.set_title("QoS throughput")
        ax_qos.set_xlabel("UE")
        ax_qos.set_ylabel(THROUGHPUT_UNIT_LABEL)
        ax_qos.grid(True, axis="y", alpha=0.3)
        ax_qos.set_ylim(max(0, qmin - qpad), max(qmax + qpad, TARGET_THROUGHPUT_BPSHZ * 1.05))
        ax_qos.axhline(y=TARGET_THROUGHPUT_BPSHZ, linestyle="--", alpha=0.75)
        ue_labels = [f"U{i}" for i in range(1, n_ues + 1)]
        qos_bars = ax_qos.bar(ue_labels, np.zeros(n_ues))
        if n_ues > 8:
            ax_qos.tick_params(axis="x", labelrotation=90, labelsize=7)

        title_text = fig.text(0.5, 0.97, "", ha="center", va="top", fontsize=12, fontweight="bold")

        def init():
            scatter.set_offsets(np.empty((0, 2)))
            for line in traj_lines:
                line.set_data([], [])
            for b in tilt_bars:
                b.set_height(0)
            for b in qos_bars:
                b.set_height(0)
            title_text.set_text("")
            return [scatter, *traj_lines, *tilt_bars, *qos_bars, title_text]

        def update(i):
            row = d.iloc[i]
            x = row[ue_x_cols].to_numpy(dtype=float)
            y = row[ue_y_cols].to_numpy(dtype=float)
            scatter.set_offsets(np.column_stack([x, y]))

            for u, line in enumerate(traj_lines):
                line.set_data(
                    d.loc[:i, ue_x_cols[u]].to_numpy(dtype=float),
                    d.loc[:i, ue_y_cols[u]].to_numpy(dtype=float),
                )

            tilts = row[cell_cols].to_numpy(dtype=float)
            for b, val in zip(tilt_bars, tilts):
                b.set_height(float(val))

            qos = row[ue_q_cols].to_numpy(dtype=float)
            for b, val in zip(qos_bars, qos):
                b.set_height(float(val))

            step = int(row["Steps"])
            avg_q = float(row.get("Avg_QoS_Mbps", np.nan))
            min_q = float(row.get("Min_QoS_Mbps", np.nan))
            rew = float(row.get("reward", np.nan))
            title_text.set_text(
                f"{scheme} | Ep {episode} | Step {step} | "
                f"Avg={avg_q:.2f} {THROUGHPUT_UNIT_LABEL} | "
                f"Worst={min_q:.2f} {THROUGHPUT_UNIT_LABEL} | R={rew:.2f}"
            )
            return [scatter, *traj_lines, *tilt_bars, *qos_bars, title_text]

        anim = FuncAnimation(fig, update, frames=len(d), init_func=init, interval=int(1000 / fps), blit=True)
        out_gif = os.path.join(ANIM_DIR, f"anim_{scheme}_ep{episode}.gif")
        anim.save(out_gif, writer=PillowWriter(fps=fps))
        plt.close(fig)
        print("[OK] Saved:", out_gif)

    for scheme in csv_map.keys():
        animate_scheme(scheme)


# ==========================================================
# 10) Main driver
# ==========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="AIRSG PPO/GRPO/GDPO/GSPO beam-tilt benchmark")
    parser.add_argument("--scenario-name", type=str, default=SCENARIO_NAME, help="AIRSG scenario name containing the target topology")
    parser.add_argument("--num-bs", type=int, default=EXPECTED_CELLS, help="Total number of BS/cells")
    parser.add_argument("--users-per-bs", type=int, default=USERS_PER_BS, help="Number of UEs per BS/cell")
    parser.add_argument("--num-users", type=int, default=None, help="Total UEs; default = num_bs * users_per_bs")
    parser.add_argument("--ppo-steps", type=int, default=TOTAL_STEPS_PPO, help="PPO training env steps")
    parser.add_argument("--grpo-steps", type=int, default=TOTAL_STEPS_GRPO, help="GRPO training env steps")
    parser.add_argument("--gdpo-steps", type=int, default=TOTAL_STEPS_GDPO, help="GDPO training env steps")
    parser.add_argument("--gspo-steps", type=int, default=TOTAL_STEPS_GSPO, help="GSPO training env steps")
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES, help="Number of evaluation episodes per policy")
    parser.add_argument("--max-env-steps", type=int, default=ENV_MAX_STEPS, help="Maximum steps per episode")
    parser.add_argument("--adk-pace", action="store_true", help="Use adk_pace=True in simulation reset; slower but sometimes required")
    parser.add_argument("--skip-training", action="store_true", help="Skip training and use existing checkpoints")
    parser.add_argument("--only-eval", action="store_true", help="Same as --skip-training; run evaluation/plots only")
    parser.add_argument("--make-gif", action="store_true", help="Create GIF animations after evaluation; slow")
    return parser.parse_args()


def _require_file(path: str, label: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {label}: {path}. Remove --skip-training or train the policy first.")


def main():
    global TOTAL_STEPS_PPO, TOTAL_STEPS_GRPO, TOTAL_STEPS_GDPO, TOTAL_STEPS_GSPO, EVAL_EPISODES, ENV_MAX_STEPS, ADK_PACE, MAKE_GIFS
    global scenario, SCENARIO_NAME, EXPECTED_CELLS, USERS_PER_BS, EXPECTED_UES, OBS_DIM, ACT_DIM

    args = parse_args()
    SCENARIO_NAME = str(args.scenario_name)
    EXPECTED_CELLS = int(args.num_bs)
    USERS_PER_BS = int(args.users_per_bs)
    EXPECTED_UES = int(args.num_users) if args.num_users is not None else EXPECTED_CELLS * USERS_PER_BS

    TOTAL_STEPS_PPO = int(args.ppo_steps)
    TOTAL_STEPS_GRPO = int(args.grpo_steps)
    TOTAL_STEPS_GDPO = int(args.gdpo_steps)
    TOTAL_STEPS_GSPO = int(args.gspo_steps)
    EVAL_EPISODES = int(args.eval_episodes)
    ENV_MAX_STEPS = int(args.max_env_steps)
    ADK_PACE = bool(args.adk_pace)
    MAKE_GIFS = bool(args.make_gif)

    print("\n=== Run Configuration ===")
    print(f"PPO steps={TOTAL_STEPS_PPO}, GRPO steps={TOTAL_STEPS_GRPO}, GDPO steps={TOTAL_STEPS_GDPO}, GSPO steps={TOTAL_STEPS_GSPO}")
    print(f"Eval episodes={EVAL_EPISODES}, max_env_steps={ENV_MAX_STEPS}, adk_pace={ADK_PACE}, make_gif={MAKE_GIFS}")
    print(f"Target throughput={TARGET_THROUGHPUT_BPSHZ:g} {THROUGHPUT_UNIT_LABEL}")
    print(f"Outputs -> {OUTDIR}")
    print(f"Scenario={SCENARIO_NAME}")
    print(f"Topology: {EXPECTED_CELLS} BS/cells x {USERS_PER_BS} UEs/cell = {EXPECTED_UES} UEs")

    scenario = Scenario(SCENARIO_NAME, RSG_ADDRESS, offline=True)
    print("[OK] Scenario loaded:", SCENARIO_NAME)
    OBS_DIM, ACT_DIM = get_obs_act_dims()
    print(f"[OK] Dimensions: obs_dim={OBS_DIM}, act_dim={ACT_DIM}\n")

    if args.skip_training or args.only_eval:
        print("[INFO] Skipping training and using existing checkpoints.")
        ppo_model_path = os.path.join(CKPT_DIR_PPO, "ppo_tilt_final.zip")
        ppo_vec_path = os.path.join(CKPT_DIR_PPO, "vecnorm_final.pkl")
        grpo_ckpt = os.path.join(CKPT_DIR_GRPO, "grpo_tilt_final.pth")
        gdpo_ckpt = os.path.join(CKPT_DIR_GDPO, "gdpo_tilt_final.pth")
        gspo_ckpt = os.path.join(CKPT_DIR_GSPO, "gspo_tilt_final.pth")
        _require_file(ppo_model_path, "PPO checkpoint")
        _require_file(ppo_vec_path, "PPO VecNormalize checkpoint")
        _require_file(grpo_ckpt, "GRPO checkpoint")
        _require_file(gdpo_ckpt, "GDPO checkpoint")
        _require_file(gspo_ckpt, "GSPO checkpoint")
    else:
        # Train / load policies. Each trainer is finite because total_env_steps is finite.
        ppo_model_path, ppo_vec_path = train_or_load_ppo()
        grpo_ckpt = train_or_load_grpo()
        gdpo_ckpt = train_or_load_gdpo()
        gspo_ckpt = train_or_load_gspo()

    # Extract/plot training metrics.
    extract_ppo_tensorboard_to_csv(TB_DIR_PPO, CSV_TRAIN_PPO)
    train_csv_map = {
        "PPO": CSV_TRAIN_PPO,
        "GRPO": CSV_TRAIN_GRPO,
        "GDPO": CSV_TRAIN_GDPO,
        "GSPO": CSV_TRAIN_GSPO,
    }
    plot_training_key_metrics(train_csv_map)

    # Rollout to CSVs (consistent schema)
    rollout_to_csv("PPO", make_env_eval, CSV_PPO, EVAL_EPISODES, "ppo",
                   ppo_model_path=ppo_model_path, vecnorm_path=ppo_vec_path, deterministic=True)

    rollout_to_csv("GRPO", make_env_eval, CSV_GRPO, EVAL_EPISODES, "grpo",
                   grpo_pth_path=grpo_ckpt, deterministic=True, seed=1)

    rollout_to_csv("GDPO", make_env_eval, CSV_GDPO, EVAL_EPISODES, "gdpo",
                   gdpo_pth_path=gdpo_ckpt, deterministic=True, seed=2)

    rollout_to_csv("GSPO", make_env_eval, CSV_GSPO, EVAL_EPISODES, "gspo",
                   gspo_pth_path=gspo_ckpt, deterministic=True, seed=5)

    # Optional baselines for reference.
    rollout_to_csv("Fixed", make_env_eval, CSV_FIXED, EVAL_EPISODES, "fixed",
                   fixed_tilt_deg=0.0, seed=3)

    rollout_to_csv("Random", make_env_eval, CSV_RANDOM, EVAL_EPISODES, "random",
                   seed=4)

    csv_map = {
        "PPO": CSV_PPO,
        "GRPO": CSV_GRPO,
        "GDPO": CSV_GDPO,
        "GSPO": CSV_GSPO,
        "Fixed": CSV_FIXED,
        "Random": CSV_RANDOM,
    }

    # Summary + requested QoS/throughput plots.
    quick_summary_and_plot(csv_map)
    plot_evaluation_throughput_three({"PPO": CSV_PPO, "GRPO": CSV_GRPO, "GDPO": CSV_GDPO, "GSPO": CSV_GSPO})

    if MAKE_GIFS:
        animate_from_csv(csv_map, episode=1, fps=6)
    else:
        print("[SKIP] GIF animation disabled. Use --make-gif if needed.")

    print("\nDone. Outputs saved under:", OUTDIR)
    print("Key figures:")
    print(" -", os.path.join(FIG_DIR, "training_key_metrics_ppo_grpo_gdpo_gspo.png"))
    print(" -", os.path.join(FIG_DIR, "eval_avg_worst_throughput_12ue_3cell_ppo_grpo_gdpo_gspo.png"))
    print(" -", os.path.join(FIG_DIR, "eval_ue_heatmap_12ue_3cell_ppo_grpo_gdpo_gspo.png"))


if __name__ == "__main__":
    main()
