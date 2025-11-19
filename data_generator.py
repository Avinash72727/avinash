"""
Data generation for VRP instances
"""
import numpy as np
from typing import Optional, Tuple
from utils import VRPInstance


def generate_synthetic_instance(
    num_customers: int,
    vehicle_capacity: int = 100,
    num_vehicles: int = 5,
    coordinate_range: Tuple[float, float] = (0, 100),
    demand_range: Tuple[int, int] = (1, 20),
    seed: Optional[int] = None,
    use_time_windows: bool = False,
    time_window_width: int = 60
) -> VRPInstance:
    """
    Generate a synthetic VRP instance.
    
    Args:
        num_customers: Number of customer locations (excluding depot)
        vehicle_capacity: Capacity of each vehicle
        num_vehicles: Number of available vehicles
        coordinate_range: (min, max) for x and y coordinates
        demand_range: (min, max) for customer demands
        seed: Random seed for reproducibility
        use_time_windows: Whether to generate time windows
        time_window_width: Width of time windows in minutes
    
    Returns:
        VRPInstance object
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate depot at center
    depot_coord = np.array([
        (coordinate_range[0] + coordinate_range[1]) / 2,
        (coordinate_range[0] + coordinate_range[1]) / 2
    ])
    
    # Generate customer coordinates
    customer_coords = np.random.uniform(
        coordinate_range[0],
        coordinate_range[1],
        size=(num_customers, 2)
    )
    
    # Combine depot and customers
    coords = np.vstack([depot_coord, customer_coords])
    
    # Generate demands (depot has 0 demand)
    depot_demand = np.array([0])
    customer_demands = np.random.randint(
        demand_range[0],
        demand_range[1] + 1,
        size=num_customers
    )
    demands = np.concatenate([depot_demand, customer_demands])
    
    # Generate time windows if requested
    time_windows = None
    if use_time_windows:
        # Generate time windows for customers (depot has no time window)
        depot_tw = np.array([[0, 1440]])  # Depot open all day (1440 minutes)
        customer_tw_starts = np.random.uniform(0, 1440 - time_window_width, num_customers)
        customer_tw = np.column_stack([
            customer_tw_starts,
            customer_tw_starts + time_window_width
        ])
        time_windows = np.vstack([depot_tw, customer_tw])
    
    return VRPInstance(
        coords=coords,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        num_vehicles=num_vehicles,
        time_windows=time_windows
    )


def generate_clustered_instance(
    num_customers: int,
    num_clusters: int = 5,
    vehicle_capacity: int = 100,
    num_vehicles: int = 5,
    coordinate_range: Tuple[float, float] = (0, 100),
    demand_range: Tuple[int, int] = (1, 20),
    seed: Optional[int] = None
) -> VRPInstance:
    """
    Generate a clustered VRP instance (more realistic for delivery scenarios).
    
    Args:
        num_customers: Number of customer locations
        num_clusters: Number of customer clusters
        vehicle_capacity: Capacity of each vehicle
        num_vehicles: Number of available vehicles
        coordinate_range: (min, max) for overall coordinate range
        demand_range: (min, max) for customer demands
        seed: Random seed for reproducibility
    
    Returns:
        VRPInstance object
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate cluster centers
    cluster_centers = np.random.uniform(
        coordinate_range[0],
        coordinate_range[1],
        size=(num_clusters, 2)
    )
    
    # Generate depot at center
    depot_coord = np.array([
        (coordinate_range[0] + coordinate_range[1]) / 2,
        (coordinate_range[0] + coordinate_range[1]) / 2
    ])
    
    # Assign customers to clusters
    customers_per_cluster = num_customers // num_clusters
    customer_coords = []
    
    for i in range(num_clusters):
        cluster_size = customers_per_cluster if i < num_clusters - 1 else num_customers - i * customers_per_cluster
        cluster_std = (coordinate_range[1] - coordinate_range[0]) / (2 * num_clusters)
        
        cluster_coords = np.random.normal(
            loc=cluster_centers[i],
            scale=cluster_std,
            size=(cluster_size, 2)
        )
        customer_coords.append(cluster_coords)
    
    customer_coords = np.vstack(customer_coords)
    coords = np.vstack([depot_coord, customer_coords])
    
    # Generate demands
    depot_demand = np.array([0])
    customer_demands = np.random.randint(
        demand_range[0],
        demand_range[1] + 1,
        size=num_customers
    )
    demands = np.concatenate([depot_demand, customer_demands])
    
    return VRPInstance(
        coords=coords,
        demands=demands,
        vehicle_capacity=vehicle_capacity,
        num_vehicles=num_vehicles
    )


def load_solomon_instance(filepath: str) -> Optional[VRPInstance]:
    """
    Load a Solomon VRPTW benchmark instance.
    
    Note: This is a basic parser. Full Solomon format support would require
    more sophisticated parsing.
    """
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Parse header (simplified)
        # This would need more robust parsing for full Solomon format
        # For now, return None to indicate not implemented
        return None
    except Exception as e:
        print(f"Error loading Solomon instance: {e}")
        return None

