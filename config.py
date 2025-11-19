"""
Configuration parameters for VRP project
"""
import numpy as np

# PSO Parameters
PSO_CONFIG = {
    'swarm_size': 50,
    'max_iterations': 200,
    'inertia_weight': 0.7,
    'cognitive_coeff': 1.4,
    'social_coeff': 1.4,
    'velocity_clamp': 0.5,
    'position_bounds': (0.0, 1.0),
    'penalty_multiplier': 1e6,
    'use_2opt': True,
    '2opt_iterations': 3
}

# OR-Tools Parameters
ORTOOLS_CONFIG = {
    'time_limit_seconds': 30,
    'first_solution_strategy': 'PATH_CHEAPEST_ARC',
    'local_search_metaheuristic': 'GUIDED_LOCAL_SEARCH'
}

# Problem Generation Parameters
PROBLEM_CONFIG = {
    'min_customers': 20,
    'max_customers': 100,
    'default_customers': 50,
    'vehicle_capacity': 100,
    'num_vehicles': 5,
    'coordinate_range': (0, 100),  # For synthetic data
    'demand_range': (1, 20),
    'use_time_windows': False,
    'time_window_width': 60  # minutes
}

# Evaluation Parameters
EVAL_CONFIG = {
    'num_runs': 10,  # For PSO stability testing
    'metrics': ['total_distance', 'num_vehicles', 'runtime', 'constraint_violations']
}

