# World Models for Synthetic Chip Placement

This module provides a dataset generation and reward interface for training a world model
(or any generative RL / sequence model) on synthetic chip placement tasks.

## Components

- `generate_worldmodel_dataset.py`: Produces synthetic placement samples using the chipdiffusion
  generation algorithms (default: V2) and annotates each sample with LaMPlace-style labels:
  - `hpwl`: Half-perimeter wirelength over 2-pin nets.
  - `density`: Total macro area divided by chip area (normalized [-1,1]^2 => area=4).
  - `congestion`: Heuristic overflow ratio in a coarse grid (not a routed congestion metric).
  - `l_flow_value`: Polynomial inverse-distance cost approximating LaMPlace guidance.
- `reward.py`: Combines the labels into a scalar reward for RL training.

## Dataset Format
Each entry in the saved list is a dictionary with:
```
{
  'positions': Tensor (V,2)  # macro centers in normalized coordinates [-1,1]
  'sizes':     Tensor (V,2)  # macro width,height in same normalized space
  'edge_index': Tensor (2,E) # undirected edges stored as forward+reverse
  'edge_attr':  Tensor (E,4) # (src_pin_x,src_pin_y,dst_pin_x,dst_pin_y) offsets
  'is_ports':   Tensor (V,)  # boolean mask of ports if any
  'hpwl': float
  'density': float
  'congestion': float
  'l_flow_value': float
}
```

Saved via `torch.save(list, path)` so reload with:
```python
import torch
dataset = torch.load('world_models/datasets/worldmodel_dataset.pt')
```

## Quick Start
Generate 50 samples:
```bash
python world_models/generate_worldmodel_dataset.py --num-samples 50 --output world_models/datasets/small.pt
```
Inspect a sample and reward:
```python
import torch
from world_models.reward import compute_reward
D = torch.load('world_models/datasets/small.pt')
print(D[0].keys())
print('Reward:', compute_reward(D[0]))
```

## Notes & Limitations
- Timing labels (TNS/WNS) from LaMPlace benchmarks are not reproduced; they require a timing analysis engine.
- Congestion is an approximate proxy and should not be treated as a physical congestion metric.
- l_flow coefficients are heuristically derived from edge topology; you may replace `build_l_flow_weights`
  with a learned predictor or analytic estimator if desired.

## Extending
- Replace heuristic l_flow with actual LaMPlace graph model predictions by loading the trained GCN and
  mapping synthetic graphs into its feature space.
- Add overlap checks to penalize illegal placements (currently generation enforces legality).
- Incorporate hierarchical nets (multi-pin) by clustering edges instead of treating edges as 2-pin nets.

## License
Generated synthetic data inherits licensing from the repository components. Ensure compliance when distributing.
