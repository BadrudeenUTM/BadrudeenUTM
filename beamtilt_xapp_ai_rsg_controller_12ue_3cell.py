#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Beam-Tilt xApp-like Near-RT Controller for AI-RSG / VIAVI
=========================================================

This script converts your completed Non-RT rApp beam-tilt result into an
xApp-like online controller.

Recommended workflow:
  1) rApp trains/benchmarks PPO, GRPO, GDPO, GSPO offline.
  2) rApp selects GSPO as primary policy and GDPO as fairness fallback.
  3) This xApp-like controller loads GSPO/GDPO checkpoints.
  4) It reads AI-RSG telemetry, runs inference, applies safety, and optionally
     sends beam-tilt commands.

Modes:
  dry_run     : synthetic telemetry; no AI-RSG connection.
  shadow      : reads AI-RSG telemetry and recommends tilts, but does not apply.
  closed_loop : reads AI-RSG telemetry and applies safe tilt commands.
  once        : one observe/decide/apply cycle.

State expected by your rApp checkpoint:
  obs = [UE_x(12), UE_y(12), UE_QoS_percent(12), cell_tilt_deg(3)]  => 39 dims
  action = 3 normalized values in [-1, 1]

Author: generated for Abdulahi_Beyond-G 12UE/3Cell AIRSG beam-tilt xApp prototype.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except Exception as e:
    raise RuntimeError("PyTorch is required to load GSPO/GDPO checkpoints.") from e


# =============================================================================
# Utility
# =============================================================================

def natural_sort_key(name: Any) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower()
            for tok in re.split(r"(\d+)", str(name))]


def finite_float(value: Any, default: float = 0.0,
                 lo: Optional[float] = None,
                 hi: Optional[float] = None) -> float:
    try:
        v = float(value)
    except Exception:
        v = float(default)
    if not np.isfinite(v):
        v = float(default)
    if lo is not None:
        v = max(float(lo), v)
    if hi is not None:
        v = min(float(hi), v)
    return float(v)


def finite_np(x: Any, default: float = 0.0, pos: float = 1e6,
              neg: float = -1e6, dtype=np.float32) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=dtype),
                         nan=default, posinf=pos, neginf=neg).astype(dtype, copy=False)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def json_cell(x: Any) -> str:
    try:
        return json.dumps(x, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        return str(x)


# =============================================================================
# Model classes compatible with rApp GSPO/GDPO checkpoints
# =============================================================================

class SquashedGaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mu_head = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.ones(act_dim) * -0.5)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        obs = torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        h = self.net(obs)
        h = torch.nan_to_num(h, nan=0.0, posinf=10.0, neginf=-10.0)
        mu = self.mu_head(h)
        mu = torch.nan_to_num(mu, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-20.0, 20.0)
        log_std = self.log_std.expand_as(mu).clamp(-5.0, 2.0)
        return mu, log_std

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward(obs)
        return torch.tanh(mu)


class RunningMeanStd:
    def __init__(self, mean: torch.Tensor, var: torch.Tensor, count: float, device: str):
        self.device = device
        self.mean = mean.to(device).float()
        self.var = var.to(device).float()
        self.count = float(count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.to(self.device).float(), nan=0.0, posinf=1e6, neginf=-1e6)
        y = (x - self.mean) / (torch.sqrt(torch.clamp(self.var, min=1e-8)) + 1e-8)
        return torch.nan_to_num(y, nan=0.0, posinf=10.0, neginf=-10.0)


@dataclass
class LoadedPolicy:
    name: str
    checkpoint_path: Path
    policy: SquashedGaussianPolicy
    obs_rms: RunningMeanStd
    obs_dim: int
    act_dim: int
    device: str

    @torch.no_grad()
    def predict_normalized_action(self, obs_np: np.ndarray) -> np.ndarray:
        obs_np = finite_np(obs_np, default=0.0, pos=1e6, neg=-1e6, dtype=np.float32)
        if obs_np.shape[0] != self.obs_dim:
            raise ValueError(f"{self.name}: obs_dim mismatch: got {obs_np.shape[0]}, expected {self.obs_dim}")
        obs_t = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        obs_n = self.obs_rms.normalize(obs_t)
        a = self.policy.act_deterministic(obs_n).squeeze(0)
        return finite_np(a.detach().cpu().numpy(), default=0.0, pos=1.0, neg=-1.0)


def torch_load_compat(path: Path, device: str) -> Dict[str, Any]:
    try:
        return torch.load(str(path), map_location=device, weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location=device)


def infer_policy_dims(ckpt: Dict[str, Any]) -> Tuple[int, int]:
    if "obs_mean" in ckpt:
        obs_dim = int(ckpt["obs_mean"].numel())
    else:
        obs_dim = int(ckpt["policy"]["net.0.weight"].shape[1])
    act_dim = int(ckpt["policy"]["mu_head.weight"].shape[0])
    return obs_dim, act_dim


def load_actor_only_policy(path: Path, name: str, device: str = "cpu") -> LoadedPolicy:
    if not path.exists():
        raise FileNotFoundError(f"{name} checkpoint not found: {path}")
    ckpt = torch_load_compat(path, device=device)
    obs_dim, act_dim = infer_policy_dims(ckpt)

    policy = SquashedGaussianPolicy(obs_dim=obs_dim, act_dim=act_dim, hidden=256).to(device)
    policy.load_state_dict(ckpt["policy"])
    policy.eval()

    mean = ckpt.get("obs_mean", torch.zeros(obs_dim))
    var = ckpt.get("obs_var", torch.ones(obs_dim))
    count = ckpt.get("obs_count", 1.0)
    rms = RunningMeanStd(mean=mean, var=var, count=float(count), device=device)

    return LoadedPolicy(name, path, policy, rms, obs_dim, act_dim, device)


# =============================================================================
# Config and telemetry
# =============================================================================

@dataclass
class BeamTiltConfig:
    rsg_address: str
    scenario_name: str
    expected_cells: int
    expected_ues: int
    users_per_bs: int
    beams_per_cell: int
    control_period_sec: float
    max_steps: int
    adk_pace: bool
    gspo_checkpoint: Path
    gdpo_checkpoint: Optional[Path]
    target_rate_mbps: float
    tilt_min_deg: float
    tilt_max_deg: float
    max_tilt_delta_deg: float
    initial_tilts_deg: List[float]
    fairness_floor_mbps: float
    severe_avg_drop_percent: float
    hold_if_missing_measurements: bool
    query_retry_attempts: int
    query_retry_sleep_sec: float
    output_dir: Path
    log_csv: Path
    cell_names_override: Optional[List[str]]
    ue_names_override: Optional[List[str]]


@dataclass
class Telemetry:
    sim_time_s: float
    ue_names: List[str]
    cell_names: List[str]
    ue_x: np.ndarray
    ue_y: np.ndarray
    ue_qos_percent: np.ndarray
    current_tilts_deg: np.ndarray
    missing_count: int
    raw_rows: int

    @property
    def avg_qos_percent(self) -> float:
        return float(np.nanmean(self.ue_qos_percent)) if self.ue_qos_percent.size else 0.0

    @property
    def min_qos_percent(self) -> float:
        return float(np.nanmin(self.ue_qos_percent)) if self.ue_qos_percent.size else 0.0

    def avg_mbps(self, target_rate_mbps: float) -> float:
        return self.avg_qos_percent / 100.0 * float(target_rate_mbps)

    def min_mbps(self, target_rate_mbps: float) -> float:
        return self.min_qos_percent / 100.0 * float(target_rate_mbps)

    def to_observation(self) -> np.ndarray:
        obs = np.concatenate([
            finite_np(self.ue_x, default=0.0),
            finite_np(self.ue_y, default=0.0),
            finite_np(self.ue_qos_percent, default=0.0, pos=100.0, neg=0.0),
            finite_np(self.current_tilts_deg, default=0.0),
        ]).astype(np.float32)
        return finite_np(obs, default=0.0, pos=1e6, neg=-1e6)


@dataclass
class ControlDecision:
    policy_used: str
    normalized_action: np.ndarray
    desired_tilts_deg: np.ndarray
    safe_tilts_deg: np.ndarray
    applied: bool
    reason: str
    safety_event: str


# =============================================================================
# RAN adapters
# =============================================================================

class BaseRanAdapter:
    def start(self) -> None:
        raise NotImplementedError
    def stop(self) -> None:
        raise NotImplementedError
    def query_telemetry(self, start_s: float, stop_s: float, current_tilts: np.ndarray) -> Telemetry:
        raise NotImplementedError
    def apply_tilts(self, tilts_deg: np.ndarray) -> None:
        raise NotImplementedError


class SyntheticAdapter(BaseRanAdapter):
    def __init__(self, cfg: BeamTiltConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(7)
        self.cell_names = [f"Cell-{i+1}" for i in range(cfg.expected_cells)]
        self.ue_names = [f"UE-{i+1}" for i in range(cfg.expected_ues)]
        self.base_x = np.linspace(-600, 600, cfg.expected_ues).astype(np.float32)
        self.base_y = self.rng.normal(0, 80, cfg.expected_ues).astype(np.float32)

    def start(self) -> None:
        print("[DRY_RUN] Synthetic adapter started.")

    def stop(self) -> None:
        print("[DRY_RUN] Synthetic adapter stopped.")

    def query_telemetry(self, start_s: float, stop_s: float, current_tilts: np.ndarray) -> Telemetry:
        t = float(stop_s)
        x = self.base_x + 10.0 * np.sin(0.03 * t + np.arange(self.cfg.expected_ues))
        y = self.base_y + 8.0 * np.cos(0.02 * t + np.arange(self.cfg.expected_ues))
        tilt_bonus = -0.15 * np.mean(np.abs(current_tilts))
        wave = 8.0 * np.sin(0.04 * t + np.arange(self.cfg.expected_ues) / 3.0)
        qos = np.clip(45.0 + wave + tilt_bonus + self.rng.normal(0, 2.5, self.cfg.expected_ues), 0, 100)
        return Telemetry(t, list(self.ue_names), list(self.cell_names),
                         x.astype(np.float32), y.astype(np.float32), qos.astype(np.float32),
                         current_tilts.astype(np.float32), 0, self.cfg.expected_ues)

    def apply_tilts(self, tilts_deg: np.ndarray) -> None:
        print(f"[DRY_RUN] Would apply tilts: {np.round(tilts_deg, 3).tolist()}")


class AirsRsgAdapter(BaseRanAdapter):
    def __init__(self, cfg: BeamTiltConfig):
        self.cfg = cfg
        self.scenario = None
        self.sim = None
        self.cell_names: List[str] = []
        self.ue_names: List[str] = []

    def start(self) -> None:
        try:
            from viavi.rsg import Scenario
        except Exception as e:
            raise RuntimeError("Could not import viavi.rsg.Scenario. Run inside your AI-RSG environment.") from e
        self.scenario = Scenario(self.cfg.scenario_name, self.cfg.rsg_address, offline=True)
        self.sim = self.scenario.simulation(adk_pace=bool(self.cfg.adk_pace), force_start=True)
        cell_reports = self._query_with_retry("CellReports", 0, 1)
        ue_reports = self._query_with_retry("UEReports", 0, 1)
        self.cell_names = self._extract_names(cell_reports, "Viavi.Cell.Name", self.cfg.expected_cells,
                                              self.cfg.cell_names_override, "cells")
        self.ue_names = self._extract_names(ue_reports, "Viavi.UE.Name", self.cfg.expected_ues,
                                            self.cfg.ue_names_override, "UEs")
        print("[AI-RSG] Adapter started.")
        print(f"[AI-RSG] selected_cells={self.cell_names}")
        print(f"[AI-RSG] selected_ues={self.ue_names}")

    def stop(self) -> None:
        if self.sim is not None:
            try:
                self.sim.finish(wait=False)
            except TypeError:
                try:
                    self.sim.finish()
                except Exception:
                    pass
            except Exception:
                pass
        self.sim = None
        print("[AI-RSG] Adapter stopped.")

    def _query_with_retry(self, table: str, start: float, stop: float):
        if self.sim is None:
            raise RuntimeError("AI-RSG simulation is not started.")
        last_err = None
        for i in range(1, int(self.cfg.query_retry_attempts) + 1):
            try:
                return self.sim.query(table, start=start, stop=stop)
            except Exception as e:
                last_err = e
                print(f"[WARN] AI-RSG query failed for {table} start={start}, stop={stop} "
                      f"({i}/{self.cfg.query_retry_attempts}): {e}")
                time.sleep(float(self.cfg.query_retry_sleep_sec))
        raise last_err

    @staticmethod
    def _extract_names(reports, col: str, expected: int,
                       override: Optional[List[str]], entity: str) -> List[str]:
        if override:
            names = list(override)
        else:
            if col not in reports.columns:
                raise KeyError(f"Column missing in {entity} reports: {col}")
            names = reports[col].dropna().unique().tolist()
            names.sort(key=natural_sort_key)
        if len(names) < expected:
            raise RuntimeError(f"AI-RSG reported only {len(names)} {entity}, expected {expected}. Names={names}")
        if len(names) != expected:
            print(f"[WARN] AI-RSG reported {len(names)} {entity}, expected {expected}. "
                  f"Using first {expected}. Extra ignored: {names[expected:]}")
        return names[:expected]

    def query_telemetry(self, start_s: float, stop_s: float, current_tilts: np.ndarray) -> Telemetry:
        ue_reports = self._query_with_retry("UEReports", start_s, stop_s)
        U = len(self.ue_names)
        xs = np.zeros(U, dtype=np.float32)
        ys = np.zeros(U, dtype=np.float32)
        qs = np.zeros(U, dtype=np.float32)
        missing = 0
        if ue_reports is None or len(ue_reports) == 0:
            missing = U
        else:
            latest = ue_reports[ue_reports["time"] == ue_reports["time"].max()] if "time" in ue_reports.columns else ue_reports
            for k, ue_name in enumerate(self.ue_names):
                row = latest[latest["Viavi.UE.Name"] == ue_name] if "Viavi.UE.Name" in latest.columns else []
                if len(row) == 0:
                    missing += 1
                    continue
                r0 = row.iloc[0]
                xs[k] = finite_float(r0.get("Viavi.Geo.x", 0.0), default=0.0)
                ys[k] = finite_float(r0.get("Viavi.Geo.y", 0.0), default=0.0)
                qs[k] = finite_float(r0.get("Viavi.QoS.Score", 0.0), default=0.0, lo=0.0, hi=100.0)
        return Telemetry(float(stop_s), list(self.ue_names), list(self.cell_names),
                         finite_np(xs), finite_np(ys), np.clip(finite_np(qs, pos=100.0, neg=0.0), 0, 100),
                         finite_np(current_tilts), int(missing), int(0 if ue_reports is None else len(ue_reports)))

    def apply_tilts(self, tilts_deg: np.ndarray) -> None:
        if self.sim is None:
            raise RuntimeError("AI-RSG simulation is not started.")
        tilts_deg = finite_np(tilts_deg, default=0.0, pos=self.cfg.tilt_max_deg, neg=self.cfg.tilt_min_deg)
        for i, cell_name in enumerate(self.cell_names):
            tilt_i = float(tilts_deg[i])
            for beam_id in range(1, int(self.cfg.beams_per_cell) + 1):
                self.sim.send_raw_command({
                    "type": "ARF: beamforming-information-update",
                    "data": {"cell-name": cell_name, "beam-id": int(beam_id), "digitalTilt": tilt_i},
                })


# =============================================================================
# Controller
# =============================================================================

class BeamTiltXAppController:
    def __init__(self, cfg: BeamTiltConfig, adapter: BaseRanAdapter, device: str = "cpu"):
        self.cfg = cfg
        self.adapter = adapter
        self.device = device
        self.gspo = load_actor_only_policy(cfg.gspo_checkpoint, name="GSPO", device=device)
        self.gdpo: Optional[LoadedPolicy] = None
        if cfg.gdpo_checkpoint is not None and cfg.gdpo_checkpoint.exists():
            self.gdpo = load_actor_only_policy(cfg.gdpo_checkpoint, name="GDPO", device=device)
        self._validate_model_dims()
        self.current_tilts = np.asarray(cfg.initial_tilts_deg, dtype=np.float32)
        if self.current_tilts.size != cfg.expected_cells:
            self.current_tilts = np.zeros(cfg.expected_cells, dtype=np.float32)
        self.previous_safe_tilts = self.current_tilts.copy()
        self.previous_avg_mbps: Optional[float] = None
        self.step_index = 0
        ensure_dir(cfg.output_dir)
        ensure_dir(cfg.log_csv.parent)
        self._init_csv()

    def _validate_model_dims(self) -> None:
        expected_obs = self.cfg.expected_ues * 3 + self.cfg.expected_cells
        expected_act = self.cfg.expected_cells
        for p in [self.gspo, self.gdpo]:
            if p is None:
                continue
            if p.obs_dim != expected_obs:
                raise ValueError(f"{p.name} checkpoint obs_dim={p.obs_dim}, expected {expected_obs}.")
            if p.act_dim != expected_act:
                raise ValueError(f"{p.name} checkpoint act_dim={p.act_dim}, expected {expected_act}.")
        print(f"[MODEL] Loaded GSPO: {self.gspo.checkpoint_path} | obs_dim={self.gspo.obs_dim}, act_dim={self.gspo.act_dim}")
        if self.gdpo is not None:
            print(f"[MODEL] Loaded GDPO fallback: {self.gdpo.checkpoint_path} | obs_dim={self.gdpo.obs_dim}, act_dim={self.gdpo.act_dim}")

    def _init_csv(self) -> None:
        if self.cfg.log_csv.exists():
            return
        with open(self.cfg.log_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "wall_time_unix", "step_index", "sim_time_s", "mode_applied", "policy_used", "reason",
                "safety_event", "avg_qos_percent", "min_qos_percent", "avg_mbps", "min_mbps",
                "missing_count", "raw_rows", "normalized_action", "desired_tilts_deg", "safe_tilts_deg",
                "ue_qos_percent", "ue_x", "ue_y", "cell_names", "ue_names"
            ])

    def normalized_to_desired_tilts(self, action_norm: np.ndarray) -> np.ndarray:
        a = np.clip(finite_np(action_norm, default=0.0, pos=1.0, neg=-1.0), -1.0, 1.0)
        desired = self.cfg.tilt_min_deg + (a + 1.0) * 0.5 * (self.cfg.tilt_max_deg - self.cfg.tilt_min_deg)
        return finite_np(desired, default=0.0, pos=self.cfg.tilt_max_deg, neg=self.cfg.tilt_min_deg)

    def choose_policy(self, telemetry: Telemetry) -> Tuple[LoadedPolicy, str]:
        min_mbps = telemetry.min_mbps(self.cfg.target_rate_mbps)
        if self.gdpo is not None and min_mbps < self.cfg.fairness_floor_mbps:
            return self.gdpo, f"fallback_gdpo_min_mbps_{min_mbps:.3f}"
        return self.gspo, "primary_gspo"

    def safety_filter(self, desired_tilts: np.ndarray, telemetry: Telemetry) -> Tuple[np.ndarray, str]:
        desired_tilts = np.clip(finite_np(desired_tilts), self.cfg.tilt_min_deg, self.cfg.tilt_max_deg)
        delta = np.clip(desired_tilts - self.current_tilts,
                        -self.cfg.max_tilt_delta_deg, self.cfg.max_tilt_delta_deg)
        safe = np.clip(self.current_tilts + delta, self.cfg.tilt_min_deg, self.cfg.tilt_max_deg).astype(np.float32)
        events = []
        if telemetry.missing_count > 0 and self.cfg.hold_if_missing_measurements:
            safe = self.current_tilts.copy()
            events.append("hold_missing_measurements")
        current_avg = telemetry.avg_mbps(self.cfg.target_rate_mbps)
        if self.previous_avg_mbps is not None and self.cfg.severe_avg_drop_percent > 0:
            threshold = self.previous_avg_mbps * (1.0 - self.cfg.severe_avg_drop_percent / 100.0)
            if current_avg < threshold:
                safe = self.previous_safe_tilts.copy()
                events.append("rollback_avg_qos_drop")
        if not events:
            events.append("ok")
        return safe.astype(np.float32), "|".join(events)

    def decide(self, telemetry: Telemetry) -> ControlDecision:
        selected_policy, reason = self.choose_policy(telemetry)
        obs = telemetry.to_observation()
        action_norm = selected_policy.predict_normalized_action(obs)
        desired_tilts = self.normalized_to_desired_tilts(action_norm)
        safe_tilts, safety_event = self.safety_filter(desired_tilts, telemetry)
        return ControlDecision(selected_policy.name, action_norm, desired_tilts, safe_tilts, False, reason, safety_event)

    def log_step(self, telemetry: Telemetry, decision: ControlDecision, applied: bool) -> None:
        with open(self.cfg.log_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                time.time(), self.step_index, telemetry.sim_time_s, int(applied), decision.policy_used,
                decision.reason, decision.safety_event, telemetry.avg_qos_percent, telemetry.min_qos_percent,
                telemetry.avg_mbps(self.cfg.target_rate_mbps), telemetry.min_mbps(self.cfg.target_rate_mbps),
                telemetry.missing_count, telemetry.raw_rows,
                json_cell(np.round(decision.normalized_action, 6).tolist()),
                json_cell(np.round(decision.desired_tilts_deg, 6).tolist()),
                json_cell(np.round(decision.safe_tilts_deg, 6).tolist()),
                json_cell(np.round(telemetry.ue_qos_percent, 6).tolist()),
                json_cell(np.round(telemetry.ue_x, 6).tolist()), json_cell(np.round(telemetry.ue_y, 6).tolist()),
                json_cell(telemetry.cell_names), json_cell(telemetry.ue_names)
            ])

    def run(self, mode: str, max_steps: int) -> None:
        mode = mode.lower().strip()
        if mode not in {"dry_run", "shadow", "closed_loop", "once"}:
            raise ValueError("mode must be one of dry_run, shadow, closed_loop, once")
        apply_control = (mode == "closed_loop")
        if mode == "once":
            max_steps = 1
        self.adapter.start()
        try:
            t0 = 0.0
            t1 = float(self.cfg.control_period_sec)
            telemetry = self.adapter.query_telemetry(t0, t1, self.current_tilts)
            self.previous_avg_mbps = telemetry.avg_mbps(self.cfg.target_rate_mbps)
            for k in range(int(max_steps)):
                self.step_index = k + 1
                decision = self.decide(telemetry)
                if apply_control:
                    self.adapter.apply_tilts(decision.safe_tilts_deg)
                    decision.applied = True
                    applied = True
                    self.previous_safe_tilts = self.current_tilts.copy()
                    self.current_tilts = decision.safe_tilts_deg.copy()
                else:
                    applied = False
                    if mode == "dry_run":
                        self.previous_safe_tilts = self.current_tilts.copy()
                        self.current_tilts = decision.safe_tilts_deg.copy()
                self.log_step(telemetry, decision, applied=applied)
                print(
                    f"[xAPP] step={self.step_index:04d} mode={mode} policy={decision.policy_used} "
                    f"applied={applied} avg={telemetry.avg_mbps(self.cfg.target_rate_mbps):.3f} Mbps "
                    f"min={telemetry.min_mbps(self.cfg.target_rate_mbps):.3f} Mbps "
                    f"tilt={np.round(decision.safe_tilts_deg, 3).tolist()} "
                    f"reason={decision.reason} safety={decision.safety_event}"
                )
                self.previous_avg_mbps = telemetry.avg_mbps(self.cfg.target_rate_mbps)
                t0 = t1
                t1 += float(self.cfg.control_period_sec)
                telemetry = self.adapter.query_telemetry(t0, t1, self.current_tilts)
                if mode == "once":
                    break
        finally:
            self.adapter.stop()
            print(f"[xAPP] Log saved: {self.cfg.log_csv}")


# =============================================================================
# CLI / config
# =============================================================================

def make_config(d: Dict[str, Any], cli_args: argparse.Namespace) -> BeamTiltConfig:
    root = Path(d.get("project_root", ".")).expanduser()
    def resolve_path(x: Optional[str]) -> Optional[Path]:
        if x is None or str(x).strip() == "":
            return None
        p = Path(str(x)).expanduser()
        return p if p.is_absolute() else root / p
    max_steps = int(cli_args.max_steps) if cli_args.max_steps is not None else int(d.get("max_steps", 100))
    control_period = float(cli_args.control_period_sec) if cli_args.control_period_sec is not None else float(d.get("control_period_sec", 10.0))
    output_dir = resolve_path(d.get("output_dir", "beamtilt_xapp_outputs_12ue_3cell"))
    log_csv = resolve_path(d.get("log_csv", str(output_dir / "beamtilt_xapp_log.csv")))
    return BeamTiltConfig(
        rsg_address=str(d.get("rsg_address", "http://166.104.28.68")),
        scenario_name=str(d.get("scenario_name", "Hanyang Demo_3Cell_12UE_500m_1mps")),
        expected_cells=int(d.get("expected_cells", 3)),
        expected_ues=int(d.get("expected_ues", 12)),
        users_per_bs=int(d.get("users_per_bs", 4)),
        beams_per_cell=int(d.get("beams_per_cell", 1)),
        control_period_sec=control_period,
        max_steps=max_steps,
        adk_pace=bool(d.get("adk_pace", True)),
        gspo_checkpoint=resolve_path(d.get("gspo_checkpoint", "benchmark_outputs_3cell_12ue/checkpoints_gspo/gspo_tilt_final.pth")),
        gdpo_checkpoint=resolve_path(d.get("gdpo_checkpoint", "benchmark_outputs_3cell_12ue/checkpoints_gdpo/gdpo_tilt_final.pth")),
        target_rate_mbps=float(d.get("target_rate_mbps", 15.0)),
        tilt_min_deg=float(d.get("tilt_min_deg", -15.0)),
        tilt_max_deg=float(d.get("tilt_max_deg", 15.0)),
        max_tilt_delta_deg=float(d.get("max_tilt_delta_deg", 1.0)),
        initial_tilts_deg=list(d.get("initial_tilts_deg", [0.0, 0.0, 0.0])),
        fairness_floor_mbps=float(d.get("fairness_floor_mbps", 1.0)),
        severe_avg_drop_percent=float(d.get("severe_avg_drop_percent", 20.0)),
        hold_if_missing_measurements=bool(d.get("hold_if_missing_measurements", True)),
        query_retry_attempts=int(d.get("query_retry_attempts", 12)),
        query_retry_sleep_sec=float(d.get("query_retry_sleep_sec", 10.0)),
        output_dir=output_dir,
        log_csv=log_csv,
        cell_names_override=d.get("cell_names_override", None),
        ue_names_override=d.get("ue_names_override", None),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AI-RSG beam-tilt xApp-like inference controller")
    p.add_argument("--config", type=str, required=True, help="Path to xApp JSON config")
    p.add_argument("--mode", type=str, default="shadow", choices=["dry_run", "shadow", "closed_loop", "once"],
                   help="dry_run=no AI-RSG, shadow=telemetry only, closed_loop=apply tilt, once=one cycle")
    p.add_argument("--max-steps", type=int, default=None, help="Override number of xApp control steps")
    p.add_argument("--control-period-sec", type=float, default=None, help="Override control period")
    p.add_argument("--device", type=str, default="cpu", help="cpu or cuda; cpu recommended on your VM")
    p.add_argument("--print-config", action="store_true", help="Print parsed config and exit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_dict = load_json(Path(args.config).expanduser())
    cfg = make_config(cfg_dict, args)
    if args.print_config:
        print(json.dumps(cfg_dict, indent=2))
        print("[PARSED]", cfg)
        return
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available. Falling back to CPU.")
        device = "cpu"
    adapter: BaseRanAdapter = SyntheticAdapter(cfg) if args.mode == "dry_run" else AirsRsgAdapter(cfg)
    controller = BeamTiltXAppController(cfg=cfg, adapter=adapter, device=device)
    controller.run(mode=args.mode, max_steps=cfg.max_steps)


if __name__ == "__main__":
    main()
