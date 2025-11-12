"""Minimal test for world model dataset generation and reward computation."""
import torch
from reward import compute_reward, batch_rewards
from generate_worldmodel_dataset import generate_samples, attach_labels
from eda_eval import evaluate_sample

def run_test():
    samples = generate_samples(num_samples=5, algorithm='v2', seed=123)
    labeled = attach_labels(samples)
    rewards = batch_rewards(labeled)
    print('Num samples:', len(labeled))
    print('HPWLs:', [round(d['hpwl'],3) for d in labeled])
    print('Density:', [round(d['density'],3) for d in labeled])
    print('l_flow_value:', [round(d['l_flow_value'],3) for d in labeled])
    print('Rewards:', [round(r.item(),3) for r in rewards])
    
    print("\n--- EDA-based Evaluation ---")
    for i, s in enumerate(labeled):
        eda_metrics = evaluate_sample(s)
        print(f"Sample {i}: EDA HPWL={eda_metrics['hpwl']:.3f}, Overflow={eda_metrics['density_overflow']:.4f}, MaxDensity={eda_metrics['max_density']:.3f}")
        
    # basic sanity checks
    assert len(labeled) == 5
    assert all('hpwl' in d for d in labeled)
    assert rewards.shape[0] == 5

if __name__ == '__main__':
    run_test()
