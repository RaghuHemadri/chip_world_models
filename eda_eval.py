"""
EDA-style evaluation for synthetic placements.
Bridges the gap between chipdiffusion's synthetic data format and DreamPlace's evaluation engine.
This allows us to compute more realistic HPWL, density, and overflow metrics on the generated placements.
"""
import os
import sys
import torch
import numpy as np
from typing import Dict, Any

# --- Make dreamplace and other modules importable ---
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LAMPLACE_DIR = os.path.join(THIS_DIR, '..', 'AI4EDA-LaMPlace')
DREAMPLACE_DIR = os.path.join(LAMPLACE_DIR, 'dreamplace')
if LAMPLACE_DIR not in sys.path:
    sys.path.append(LAMPLACE_DIR)
if DREAMPLACE_DIR not in sys.path:
    sys.path.append(DREAMPLACE_DIR)

from dreamplace.PlaceDB import PlaceDB # type: ignore
from dreamplace.ops.hpwl import hpwl # type: ignore
from dreamplace.ops.density_overflow import density_overflow # type: ignore
import dreamplace.ops.pin_pos.pin_pos as pin_pos_op # type: ignore

# A mock class to satisfy the dependency of some dreamplace ops
class MockTimer:
    def __enter__(self):
        pass
    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

def create_placedb_from_sample(sample: Dict[str, Any], scale_factor: float = 20000.0) -> PlaceDB:
    """
    Converts a synthetic sample from chipdiffusion format to a DreamPlace PlaceDB object.
    This involves de-normalizing coordinates and sizes and constructing the necessary data structures.
    """
    placedb = PlaceDB()

    # De-normalize and scale positions and sizes
    # chipdiffusion uses [-1, 1] canvas, so center is (0,0) and span is 2.
    # We map this to a [0, scale_factor] canvas.
    positions = (sample['positions'] + 1.0) / 2.0 * scale_factor
    sizes = sample['sizes'] / 2.0 * scale_factor

    num_nodes = positions.shape[0]
    num_movable_nodes = num_nodes
    num_terminals = 0 # All synthetic nodes are treated as movable macros

    # Basic properties
    placedb.num_nodes = num_nodes
    placedb.num_movable_nodes = num_movable_nodes
    placedb.num_terminals = num_terminals
    placedb.node_x = positions[:, 0].contiguous()
    placedb.node_y = positions[:, 1].contiguous()
    placedb.node_size_x = sizes[:, 0].contiguous()
    placedb.node_size_y = sizes[:, 1].contiguous()
    placedb.node_weights = torch.ones(num_nodes, dtype=torch.float32)

    # Area and boundary
    placedb.total_movable_node_area = (sizes[:, 0] * sizes[:, 1]).sum()
    placedb.xl, placedb.yl = 0, 0
    placedb.xh, placedb.yh = scale_factor, scale_factor
    placedb.row_height = 1.0 # dummy value
    placedb.site_width = 1.0 # dummy value

    # Netlist information
    edge_index = sample['edge_index']
    edge_attr = sample['edge_attr']
    
    # In chipdiffusion, edge_index contains pairs for undirected nets.
    # We need to group pins by net. We can treat each unique undirected edge as a 2-pin net.
    unique_edges = edge_index[:, :edge_index.shape[1]//2]
    num_nets = unique_edges.shape[1]

    flat_net2pin_map = torch.cat([unique_edges[0], unique_edges[1]], dim=0)
    # Sort by net index (which is just range(num_nets))
    # This is not strictly needed for 2-pin nets but good practice.
    
    # For 2-pin nets, the map is simple. Net `i` connects nodes `unique_edges[0,i]` and `unique_edges[1,i]`.
    # The pin indices are just 0..2*num_nets-1
    flat_net2pin_start_map = torch.arange(0, 2 * num_nets, 2, dtype=torch.int32)
    
    # Pin offsets
    # De-normalize pin offsets from edge_attr
    pin_offsets_scaled = edge_attr / 2.0 * scale_factor
    
    # Each edge in unique_edges corresponds to two pins.
    # Pin 0 of net i is on node unique_edges[0,i] with offset edge_attr[i, :2]
    # Pin 1 of net i is on node unique_edges[1,i] with offset edge_attr[i, 2:4]
    pin2node_map = torch.cat([unique_edges[0], unique_edges[1]], dim=0)
    
    # The offsets need to be structured correctly.
    # edge_attr is (E, 4), where E is for directed edges. We only need the first half.
    src_pin_offsets = pin_offsets_scaled[:num_nets, :2]
    dst_pin_offsets = pin_offsets_scaled[:num_nets, 2:4]
    # We need to re-arrange this to match the flat_net2pin_map structure
    # For each net i, pin offsets are for node unique_edges[0,i] and unique_edges[1,i]
    # The order in flat_net2pin_map is [net0_pin0, net1_pin0, ...], [net0_pin1, net1_pin1, ...]
    # The order in pin2node_map is [node_of_net0_pin0, node_of_net1_pin0, ...], [node_of_net0_pin1, ...]
    # Let's assume a simple pin ordering for each 2-pin net.
    pin_x_offset = torch.cat([src_pin_offsets[:,0], dst_pin_offsets[:,0]], dim=0)
    pin_y_offset = torch.cat([src_pin_offsets[:,1], dst_pin_offsets[:,1]], dim=0)

    placedb.flat_net2pin_map = flat_net2pin_map.contiguous()
    placedb.flat_net2pin_start_map = flat_net2pin_start_map.contiguous()
    placedb.pin2node_map = pin2node_map.contiguous()
    placedb.pin_offset_x = pin_x_offset.contiguous()
    placedb.pin_offset_y = pin_y_offset.contiguous()
    placedb.net_weights = torch.ones(num_nets, dtype=torch.float32)
    placedb.num_pins = 2 * num_nets

    # Dummy values for other required attributes
    placedb.movable_macro_pins = torch.zeros(0, dtype=torch.int32)
    placedb.num_movable_macros = num_movable_nodes
    placedb.num_fixed_macros = 0
    
    # Density parameters
    placedb.target_density = torch.tensor(0.8, dtype=torch.float32) # typical value
    placedb.bin_size_x = scale_factor / 64
    placedb.bin_size_y = scale_factor / 64
    placedb.num_bins_x = 64
    placedb.num_bins_y = 64
    
    # Finalize initialization
    placedb.initialize_movable_nodes_info()
    placedb.initialize_pin_pos()

    return placedb


def evaluate_sample(sample: Dict[str, Any], scale_factor: float = 20000.0) -> Dict[str, float]:
    """
    Evaluates a synthetic sample using DreamPlace ops.
    Returns a dictionary of metrics.
    """
    if sample['edge_index'].numel() == 0:
        return {'hpwl': 0.0, 'density_overflow': 0.0, 'max_density': 0.0}

    placedb = create_placedb_from_sample(sample, scale_factor)
    
    pos = torch.cat([placedb.node_x.unsqueeze(1), placedb.node_y.unsqueeze(1)], dim=1)

    # 1. HPWL Evaluation
    hpwl_op = hpwl.HPWL(
        flat_netpin=placedb.flat_net2pin_map,
        netpin_start=placedb.flat_net2pin_start_map,
        pin2node_map=placedb.pin2node_map,
        net_weights=placedb.net_weights,
        pin_weights=None,
        gamma=torch.tensor(1.0), # for WA-HPWL, 1.0 is fine for normal HPWL
        num_movable_nodes=placedb.num_movable_nodes,
        num_terminals=placedb.num_terminals,
        num_filler_nodes=0
    )
    # Need to compute pin positions first
    pin_pos_op_inst = pin_pos_op.PinPos(
        pin_offset_x=placedb.pin_offset_x,
        pin_offset_y=placedb.pin_offset_y,
        pin2node_map=placedb.pin2node_map,
        flat_node2pin_map=placedb.flat_node2pin_map,
        flat_node2pin_start_map=placedb.flat_node2pin_start_map,
        num_physical_nodes=placedb.num_nodes,
        num_filler_nodes=0
    )
    pin_pos = pin_pos_op_inst(pos)
    hpwl_val = hpwl_op(pin_pos).item()

    # 2. Density/Overflow Evaluation
    density_op = density_overflow.DensityOverflow(
        node_size_x=placedb.node_size_x,
        node_size_y=placedb.node_size_y,
        bin_center_x=placedb.bin_center_x,
        bin_center_y=placedb.bin_center_y,
        target_density=placedb.target_density,
        num_movable_nodes=placedb.num_movable_nodes,
        num_terminals=placedb.num_terminals,
        num_filler_nodes=0,
        xl=placedb.xl,
        yl=placedb.yl,
        xh=placedb.xh,
        yh=placedb.yh,
        bin_size_x=placedb.bin_size_x,
        bin_size_y=placedb.bin_size_y,
        deterministic_flag=True,
        timer=MockTimer()
    )
    overflow, max_density = density_op(pos)
    
    # Normalize overflow by total movable area, as in EvalMetrics
    overflow_val = (overflow.item() / placedb.total_movable_node_area) if placedb.total_movable_node_area > 0 else 0.0
    max_density_val = max_density.item()

    return {
        'hpwl': hpwl_val,
        'density_overflow': overflow_val,
        'max_density': max_density_val
    }
