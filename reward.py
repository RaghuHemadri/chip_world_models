"""Reward function utilities for world model training based on LaMPlace-style labels.

We define a composite reward that encourages lower HPWL, lower congestion, lower density overflow,
optionally scaled by inverse of l_flow_value (which approximates cost). The reward is higher when
placement is better (lower costs).
"""
from typing import Dict, Any
import torch

DEFAULT_REWARD_WEIGHTS = {
    'hpwl': 1.0,
    'l_flow_value': 0.2,
    'congestion': 0.5,
    'density': 0.1,
}


def compute_reward(sample: Dict[str, Any], weights: Dict[str, float] = None) -> float:
    """Compute scalar reward from labeled sample dict.
    Reward = -(w_hpwl * norm_hpwl + w_lflow * norm_lflow + w_cong * congestion + w_density * density)
    where norm metrics are normalized by simple per-sample scaling factors.
    """
    if weights is None:
        weights = DEFAULT_REWARD_WEIGHTS
    hpwl = sample.get('hpwl', 0.0)
    l_flow_value = sample.get('l_flow_value', 0.0)
    congestion = sample.get('congestion', 0.0)
    density = sample.get('density', 0.0)
    # Simple normalization to keep magnitudes in comparable ranges
    hpwl_norm = hpwl / (hpwl + 1e-6)
    lflow_norm = l_flow_value / (l_flow_value + 1e-6)
    reward = -(
        weights['hpwl'] * hpwl_norm +
        weights['l_flow_value'] * lflow_norm +
        weights['congestion'] * congestion +
        weights['density'] * density
    )
    return float(reward)


def batch_rewards(dataset, weights: Dict[str, float] = None) -> torch.Tensor:
    """Vectorized reward computation for list of sample dicts."""
    rs = [compute_reward(s, weights) for s in dataset]
    return torch.tensor(rs, dtype=torch.float32)
