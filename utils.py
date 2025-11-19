"""
Utility functions for VRP project
"""
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class VRPInstance:
    """Data structure for a VRP problem instance"""
    coords: np.ndarray  # Shape: (n+1, 2) - includes depot at index 0
    demands: np.ndarray  # Shape: (n+1,) - demand[0] = 0 for depot
    vehicle_capacity: int
    num_vehicles: int
    time_windows: Optional[np.ndarray] = None  # Shape: (n+1, 2) - [start, end] times
    service_times: Optional[np.ndarray] = None  # Shape: (n+1,)
    depot_index: int = 0
    
    def __post_init__(self):
        """Validate instance data"""
        assert len(self.coords) == len(self.demands), "Coords and demands must have same length"
        assert self.demands[self.depot_index] == 0, "Depot demand must be 0"
        assert self.vehicle_capacity > 0, "Vehicle capacity must be positive"
        assert self.num_vehicles > 0, "Number of vehicles must be positive"


@dataclass
class VRPSolution:
    """Data structure for a VRP solution"""
    routes: List[List[int]]  # List of routes, each route is list of node indices
    total_distance: float
    num_vehicles_used: int
    runtime: float
    constraint_violations: dict = None
    
    def __post_init__(self):
        if self.constraint_violations is None:
            self.constraint_violations = {}


def compute_distance_matrix(coords: np.ndarray, metric: str = 'euclidean') -> np.ndarray:
    """
    Compute distance matrix between all pairs of nodes.
    
    Args:
        coords: Array of shape (n, 2) with (x, y) or (lat, lon) coordinates
        metric: 'euclidean' or 'haversine' (for lat/lon)
    
    Returns:
        Distance matrix of shape (n, n)
    """
    n = len(coords)
    
    if metric == 'euclidean':
        # Euclidean distance
        diff = coords[:, None, :] - coords[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=2)
    elif metric == 'haversine':
        # Haversine distance for lat/lon (approximate)
        from math import radians, sin, cos, sqrt, atan2
        R = 6371.0  # Earth radius in km
        
        lat1 = np.radians(coords[:, 0])
        lon1 = np.radians(coords[:, 1])
        lat2 = lat1[:, None]
        lon2 = lon1[:, None]
        
        dlat = lat2 - lat1[:, None]
        dlon = lon2 - lon1[:, None]
        
        a = np.sin(dlat/2)**2 + np.cos(lat1[:, None]) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
        dist_matrix = R * c
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return dist_matrix


def calculate_route_distance(route: List[int], coords: np.ndarray) -> float:
    """
    Calculate total distance for a route.
    
    Args:
        route: List of node indices
        coords: Array of coordinates
    
    Returns:
        Total distance
    """
    if len(route) < 2:
        return 0.0
    
    total = 0.0
    for i in range(len(route) - 1):
        a, b = route[i], route[i + 1]
        total += np.linalg.norm(coords[a] - coords[b])
    return total


def validate_solution(instance: VRPInstance, solution: VRPSolution) -> dict:
    """
    Validate a solution against problem constraints.
    
    Returns:
        Dictionary with violation counts and details
    """
    violations = {
        'capacity_violations': 0,
        'unvisited_customers': [],
        'invalid_routes': 0,
        'vehicle_limit_violation': False
    }
    
    # Check vehicle limit
    if solution.num_vehicles_used > instance.num_vehicles:
        violations['vehicle_limit_violation'] = True
    
    # Track visited customers
    visited = set()
    visited.add(instance.depot_index)  # Depot can be visited multiple times
    
    # Check each route
    for route in solution.routes:
        if len(route) < 2:
            violations['invalid_routes'] += 1
            continue
        
        # Check route starts and ends at depot
        if route[0] != instance.depot_index or route[-1] != instance.depot_index:
            violations['invalid_routes'] += 1
        
        # Check capacity
        route_demand = sum(instance.demands[node] for node in route)
        if route_demand > instance.vehicle_capacity:
            violations['capacity_violations'] += 1
        
        # Track visited customers
        for node in route[1:-1]:  # Exclude depot at start/end
            if node == instance.depot_index:
                continue
            visited.add(node)
    
    # Check all customers visited
    all_customers = set(range(1, len(instance.coords)))
    unvisited = all_customers - visited
    violations['unvisited_customers'] = list(unvisited)
    
    return violations


def two_opt_improvement(route: List[int], coords: np.ndarray, max_iterations: int = 10) -> List[int]:
    """
    Apply 2-opt local search to improve a route.
    
    Args:
        route: List of node indices (excluding depot endpoints)
        coords: Array of coordinates
        max_iterations: Maximum iterations of 2-opt
    
    Returns:
        Improved route
    """
    if len(route) <= 3:  # Too short to improve
        return route
    
    route = route.copy()
    best_distance = calculate_route_distance(route, coords)
    improved = True
    iterations = 0
    
    while improved and iterations < max_iterations:
        improved = False
        iterations += 1
        
        for i in range(1, len(route) - 2):
            for j in range(i + 1, len(route)):
                if j - i == 1:
                    continue
                
                # Try reversing segment between i and j
                new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
                new_distance = calculate_route_distance(new_route, coords)
                
                if new_distance < best_distance:
                    route = new_route
                    best_distance = new_distance
                    improved = True
                    break
            
            if improved:
                break
    
    return route


def save_instance(instance: VRPInstance, filepath: str):
    """Save VRP instance to file"""
    import pickle
    with open(filepath, 'wb') as f:
        pickle.dump(instance, f)


def load_instance(filepath: str) -> VRPInstance:
    """Load VRP instance from file"""
    import pickle
    with open(filepath, 'rb') as f:
        return pickle.load(f)

