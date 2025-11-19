"""
OR-Tools baseline solver for VRP
"""
import time
import numpy as np
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from typing import Tuple
from utils import VRPInstance, VRPSolution, calculate_route_distance


def solve_vrp_ortools(instance: VRPInstance, time_limit: int = 30) -> VRPSolution:
    """
    Solve VRP using Google OR-Tools.
    
    Args:
        instance: VRP problem instance
        time_limit: Time limit in seconds
    
    Returns:
        VRPSolution object
    """
    start_time = time.time()
    
    # Create data model
    n = len(instance.coords)
    distance_matrix = compute_distance_matrix(instance.coords)
    
    # Convert to integers (OR-Tools requires integers)
    distance_matrix = (distance_matrix * 1000).astype(int).tolist()
    
    data = {
        'distance_matrix': distance_matrix,
        'demands': [int(d) for d in instance.demands],
        'vehicle_capacities': [instance.vehicle_capacity] * instance.num_vehicles,
        'num_vehicles': instance.num_vehicles,
        'depot': instance.depot_index
    }
    
    # Create routing model
    manager = pywrapcp.RoutingIndexManager(
        len(data['distance_matrix']),
        data['num_vehicles'],
        data['depot']
    )
    
    routing = pywrapcp.RoutingModel(manager)
    
    # Distance callback
    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return data['distance_matrix'][from_node][to_node]
    
    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    # Capacity constraint
    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return data['demands'][from_node]
    
    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        data['vehicle_capacities'],
        True,  # start cumul to zero
        'Capacity'
    )
    
    # Time window constraints (if provided)
    if instance.time_windows is not None:
        def time_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            travel_time = data['distance_matrix'][from_node][to_node] / 1000.0  # Convert back
            return int(travel_time * 60)  # Convert to minutes
        
        time_callback_index = routing.RegisterTransitCallback(time_callback)
        routing.AddDimension(
            time_callback_index,
            30,  # allow waiting time
            1440,  # maximum time per vehicle (24 hours in minutes)
            False,  # don't force start cumul to zero
            'Time'
        )
        
        time_dimension = routing.GetDimensionOrDie('Time')
        for node_idx in range(n):
            if instance.time_windows[node_idx] is not None:
                index = manager.NodeToIndex(node_idx)
                time_dimension.CumulVar(index).SetRange(
                    int(instance.time_windows[node_idx][0]),
                    int(instance.time_windows[node_idx][1])
                )
    
    # Search parameters
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = time_limit
    
    # Solve
    solution = routing.SolveWithParameters(search_parameters)
    
    # Extract solution
    routes = []
    total_distance = 0.0
    
    if solution:
        for vehicle_id in range(data['num_vehicles']):
            route = []
            index = routing.Start(vehicle_id)
            
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                route.append(node)
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                
                # Add distance
                total_distance += distance_matrix[manager.IndexToNode(previous_index)][manager.IndexToNode(index)] / 1000.0
            
            # Add depot at end
            route.append(manager.IndexToNode(index))
            
            if len(route) > 2:  # Only add non-empty routes
                routes.append(route)
        
        # Calculate actual distance using original coordinates
        total_distance = sum(
            calculate_route_distance(route, instance.coords)
            for route in routes
        )
    else:
        print("OR-Tools could not find a solution")
        routes = []
        total_distance = float('inf')
    
    runtime = time.time() - start_time
    
    return VRPSolution(
        routes=routes,
        total_distance=total_distance,
        num_vehicles_used=len(routes),
        runtime=runtime
    )


def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance matrix"""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.linalg.norm(diff, axis=2)

