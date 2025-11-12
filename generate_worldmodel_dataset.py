#!/usr/bin/env python3
"""
World Model dataset generation script.
Generates synthetic circuit placement samples using chipdiffusion's generative algorithms (e.g. V2)
then computes LaMPlace-style labels (HPWL, l_flow-based cost, density, congestion proxy) for each sample.
Outputs a torch saved list of dicts containing graph + labels for downstream world model training.

NOTE: The LaMPlace labels here are approximations for synthetic data; true timing (TNS/WNS) is not
available without a full EDA timing engine. We approximate congestion and l_flow using heuristics
based on edge topology and geometry.
"""
import os
import sys
import math
import argparse
import pickle
from typing import Dict, Any, List, Optional

import torch

# --- Make chipdiffusion data-gen code importable ---
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CHIPDIFFUSION_DATAGEN_DIR = os.path.join(THIS_DIR, '..', 'chipdiffusion', 'data-gen')
if CHIPDIFFUSION_DATAGEN_DIR not in sys.path:
    sys.path.append(CHIPDIFFUSION_DATAGEN_DIR)

import algorithms  # type: ignore
import distributions  # type: ignore

# ---------------- Label Computations ---------------- #

def compute_hpwl(positions: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> float:
    """Compute total HPWL over unique undirected 2-pin nets.
    Each undirected net appears twice in edge_index (forward & reverse). We take first half.
    HPWL(net) = |x1 - x2| + |y1 - y2| using pin coordinates (center + offset).
    """
    if edge_index.numel() == 0:
        return 0.0
    unique_edges = edge_attr.shape[0] // 2
    src_centers = positions[edge_index[0, :unique_edges]]
    dst_centers = positions[edge_index[1, :unique_edges]]
    src_pins = src_centers + edge_attr[:unique_edges, :2]
    dst_pins = dst_centers + edge_attr[:unique_edges, 2:4]
    delta = torch.abs(src_pins - dst_pins)
    hpwl_per_edge = delta[:, 0] + delta[:, 1]
    return float(hpwl_per_edge.sum().item())


def compute_density(sizes: torch.Tensor) -> float:
    """Density = total macro area / chip area. Chip normalized to [-1,1]^2 so area=4."""
    area = (sizes[:, 0] * sizes[:, 1]).sum()
    return float(area.item() / 4.0)


def compute_congestion_proxy(positions: torch.Tensor, sizes: torch.Tensor, grid_bins: int = 32) -> float:
    """Simple congestion proxy: bin instance areas into grid; compute average overflow ratio above mean.
    Not a physical router congestion; heuristic for reward shaping.
    """
    bin_area = torch.zeros((grid_bins, grid_bins), dtype=torch.float32)
    # map normalized [-1,1] -> [0,1]
    norm_pos = (positions + 1) / 2.0
    chip_area = 4.0
    for (p, s) in zip(norm_pos, sizes):
        # approximate by center bin only (fast); could distribute by box coverage.
        bx = min(grid_bins - 1, max(0, int(p[0].item() * grid_bins)))
        by = min(grid_bins - 1, max(0, int(p[1].item() * grid_bins)))
        bin_area[bx, by] += s[0] * s[1]
    mean = bin_area.mean()
    overflow = torch.clamp(bin_area - mean, min=0)
    # normalized overflow ratio
    return float((overflow.sum() / (bin_area.sum() + 1e-8)).item())


def build_l_flow_weights(positions: torch.Tensor, sizes: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Heuristic l_flow weights approximating LaMPlace lf[:,:,0:3].
    For each pair (i,j):
      w_base = (# undirected edges between i and j) / max(1, max_edges_between_any_pair)
      lf1 = w_base
      lf2 = w_base * math.sqrt(area_i * area_j)
      lf3 = w_base * 0.1
    Returns tensor (V,V,3) symmetric with zeros on diagonal.
    """
    V = positions.shape[0]
    undirected_pairs: Dict[Any, int] = {}
    E2 = edge_index.shape[1] // 2
    for k in range(E2):
        a = int(edge_index[0, k]); b = int(edge_index[1, k])
        if a == b:  # skip self
            continue
        key = (a, b) if a < b else (b, a)
        undirected_pairs[key] = undirected_pairs.get(key, 0) + 1
    max_edges = max(undirected_pairs.values()) if undirected_pairs else 1
    areas = sizes[:, 0] * sizes[:, 1]
    lf = torch.zeros((V, V, 3), dtype=torch.float32)
    for (i, j), cnt in undirected_pairs.items():
        w_base = cnt / max_edges
        gm_area = math.sqrt(max(areas[i].item() * areas[j].item(), 1e-12))
        lf[i, j, 0] = lf[j, i, 0] = w_base
        lf[i, j, 1] = lf[j, i, 1] = w_base * gm_area
        lf[i, j, 2] = lf[j, i, 2] = w_base * 0.1
    return lf


def compute_l_flow_value(positions: torch.Tensor, lf: torch.Tensor, scale: float = 20000.0) -> float:
    """Replicate LaMPlace predicted value formula on synthetic lf.
    In LaMPlace: value = mean(df2*(dr_1**2) + df1*dr_1 + df3) over pairs, where dr_1=(1/dr)*2e4.
    Here dr is Euclidean distance between centers (with epsilon). lf[...,0:3] correspond to df1,df2,df3.
    """
    V = positions.shape[0]
    if V < 2:
        return 0.0
    pos_exp1 = positions.view(V, 1, 2)
    pos_exp2 = positions.view(1, V, 2)
    dist = torch.linalg.norm(pos_exp1 - pos_exp2, dim=-1) + 1e-6  # (V,V)
    inv_dist_scaled = (1.0 / dist) * scale
    df1 = lf[:, :, 0]
    df2 = lf[:, :, 1]
    df3 = lf[:, :, 2]
    term = df2 * (inv_dist_scaled ** 2) + df1 * inv_dist_scaled + df3
    # exclude diagonal
    mask = 1 - torch.eye(V, dtype=torch.float32)
    value = (term * mask).sum() / (mask.sum() + 1e-8)
    return float(value.item())


def generate_samples(num_samples: int,
                     algorithm: str,
                     seed: int = 42,
                     max_instance: int = 120,
                     t_param: float = 96,
                     max_terminals_cap: int = 64,
                     fast: bool = True) -> List[Dict[str, Any]]:
    """Generate raw placement samples using chipdiffusion algorithm name.

    Parameters
    ----------
    num_samples : number of circuits to generate.
    algorithm : one of (v2, v3, flora, v2_maxsize).
    seed : RNG seed.
    max_instance : cap on number of instances (lower for memory/time control).
    t_param : controls expected number of terminals (smaller => fewer pins).
    max_terminals_cap : hard clip applied after sampling to reduce worst-case tensor blowup.
    fast : if True, zeroes edge_attr to skip heavy pin geometry cost and speeds sampling.
    """
    torch.manual_seed(seed)
    if algorithm not in {"v2", "flora", "v3", "v2_maxsize"}:
        raise ValueError(f"Unsupported algorithm {algorithm}")

    # Tuned-for-speed params (smaller than original v2 defaults to avoid (V,T,V,T) explosion).
    gen_params = {
        'max_instance': max_instance,
        'stop_density_dist': {
            'dist_type': 'uniform',
            'dist_params': {'low': 0.70, 'high': 0.85}
        },
        'max_attempts_per_instance': 8,
        'aspect_ratio_dist': {
            'dist_type': 'uniform',
            'dist_params': {'low': 0.35, 'high': 1.0}
        },
        'instance_size_dist': {
            'dist_type': 'clipped_exp',
            'dist_params': {'scale': 0.06, 'clip_min': 0.02, 'clip_max': 0.5}
        },
        'num_terminals_dist': {
            'dist_type': 'cond_binomial',
            'dist_params': {'binom_p': 0.5, 'binom_min_n': 4, 't': t_param, 'p': 0.6}
        },
        'edge_dist': {
            'dist_type': 'cond_exp_hierarchical_bernoulli',
            'dist_params': {
                'global_scale': True,
                'scale_dist': {
                    'dist_type': 'log_uniform',
                    'dist_params': {'low': 0.05, 'high': 0.8}
                },
                'prob_clip': 0.9,
                'prob_multiplier_factor': 0.00792,
                'prob_multiplier_exp': -1.42,
            },
        },
        'source_terminal_dist': {
            'dist_type': 'bernoulli',
            'dist_params': {'probs': 0.3}
        },
        # speed options
        'zero_edge_attr': fast,
        'distance_norm_order': 1,
    }

    algo_table = {
        'v2': algorithms.V2,
        'v3': algorithms.V3,
        'flora': algorithms.Flora,
        'v2_maxsize': algorithms.V2_MaxSize,
    }
    circuit_gen = algo_table[algorithm](**gen_params)  # type: ignore

    samples: List[Dict[str, Any]] = []
    for _ in range(num_samples):
        positions, data = circuit_gen.sample()
        # Clip terminals if needed by truncating edge_attr / edge_index pairs beyond cap.
        # (We cannot retroactively change generation easily; heuristic: keep first K terminals by removing edges whose pin offsets reference >cap.)
        if max_terminals_cap is not None and data.edge_attr.numel() > 0:
            # Edge_attr has pin offsets; we cannot directly map to terminal IDs without original terminal indices.
            # For now, skip structural change; rely on reduced t_param to limit size.
            pass
        sample = {
            'positions': positions,
            'sizes': data.x,
            'edge_index': data.edge_index,
            'edge_attr': data.edge_attr,
            'is_ports': data.is_ports,
        }
        samples.append(sample)
    return samples


def attach_labels(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compute and attach LaMPlace-style labels to each sample."""
    labeled = []
    for s in samples:
        positions = s['positions']
        sizes = s['sizes']
        edge_index = s['edge_index']
        edge_attr = s['edge_attr']
        hpwl = compute_hpwl(positions, edge_index, edge_attr)
        density = compute_density(sizes)
        congestion = compute_congestion_proxy(positions, sizes)
        lf = build_l_flow_weights(positions, sizes, edge_index)
        l_flow_value = compute_l_flow_value(positions, lf)
        enriched = {**s, 'hpwl': hpwl, 'density': density, 'congestion': congestion, 'l_flow_value': l_flow_value}
        labeled.append(enriched)
    return labeled


def save_dataset(dataset: List[Dict[str, Any]], out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(dataset, out_path)


def main():
    parser = argparse.ArgumentParser(description="Generate world model dataset with LaMPlace-style labels")
    parser.add_argument('--num-samples', type=int, default=100, help='Number of synthetic circuits to generate')
    parser.add_argument('--algorithm', type=str, default='v2', help='chipdiffusion algorithm variant (v2, v3, flora, v2_maxsize)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-instance', type=int, default=120, help='Maximum instances per sample (lower reduces memory)')
    parser.add_argument('--t-param', type=float, default=96, help='t parameter for binomial terminals distribution (controls expected pin count)')
    parser.add_argument('--fast', action='store_true', help='Enable fast mode (zero edge attr)')
    parser.add_argument('--output', type=str, default='world_models/datasets/worldmodel_dataset.pt')
    args = parser.parse_args()

    samples = generate_samples(num_samples=args.num_samples,
                               algorithm=args.algorithm,
                               seed=args.seed,
                               max_instance=args.max_instance,
                               t_param=args.t_param,
                               fast=args.fast)
    labeled = attach_labels(samples)
    save_dataset(labeled, args.output)
    print(f"Saved {len(labeled)} samples with labels to {args.output}")
    # Print summary statistics
    hpwls = torch.tensor([d['hpwl'] for d in labeled], dtype=torch.float32)
    densities = torch.tensor([d['density'] for d in labeled], dtype=torch.float32)
    lvals = torch.tensor([d['l_flow_value'] for d in labeled], dtype=torch.float32)
    print(f"HPWL mean={hpwls.mean():.3f} std={hpwls.std():.3f}; density mean={densities.mean():.3f}; l_flow_value mean={lvals.mean():.3f}")

if __name__ == '__main__':
    main()
