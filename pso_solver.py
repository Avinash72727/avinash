"""
Particle Swarm Optimization solver for VRP
"""
import time
import numpy as np
from typing import Tuple, Optional
from copy import deepcopy
from utils import (
    VRPInstance, VRPSolution, calculate_route_distance,
    two_opt_improvement
)
from config import PSO_CONFIG


class PSOVRPSolver:
    """
    Particle Swarm Optimization solver for Vehicle Routing Problem.
    
    Uses priority vector encoding: each particle has a real-valued vector
    that is decoded to a customer permutation via argsort, then split into
    routes using a greedy algorithm.
    """
    
    def __init__(
        self,
        instance: VRPInstance,
        swarm_size: int = None,
        max_iterations: int = None,
        inertia_weight: float = None,
        cognitive_coeff: float = None,
        social_coeff: float = None,
        use_2opt: bool = None,
        penalty_multiplier: float = None
    ):
        """
        Initialize PSO solver.
        
        Args:
            instance: VRP problem instance
            swarm_size: Number of particles
            max_iterations: Maximum iterations
            inertia_weight: PSO inertia weight (w)
            cognitive_coeff: Cognitive coefficient (c1)
            social_coeff: Social coefficient (c2)
            use_2opt: Whether to apply 2-opt local search
            penalty_multiplier: Penalty for constraint violations
        """
        self.instance = instance
        self.n = len(instance.coords) - 1  # Number of customers (excluding depot)
        self.depot_idx = instance.depot_index
        
        # Use config defaults if not provided
        self.swarm_size = swarm_size or PSO_CONFIG['swarm_size']
        self.max_iterations = max_iterations or PSO_CONFIG['max_iterations']
        self.w = inertia_weight or PSO_CONFIG['inertia_weight']
        self.c1 = cognitive_coeff or PSO_CONFIG['cognitive_coeff']
        self.c2 = social_coeff or PSO_CONFIG['social_coeff']
        self.use_2opt = use_2opt if use_2opt is not None else PSO_CONFIG['use_2opt']
        self.penalty_multiplier = penalty_multiplier or PSO_CONFIG['penalty_multiplier']
        
        # Problem dimension (one value per customer)
        self.dim = self.n
        
        # Initialize swarm
        self.swarm_pos = np.random.rand(self.swarm_size, self.dim)
        self.swarm_vel = np.random.uniform(
            -PSO_CONFIG['velocity_clamp'],
            PSO_CONFIG['velocity_clamp'],
            (self.swarm_size, self.dim)
        )
        
        # Personal best
        self.pbest = self.swarm_pos.copy()
        self.pbest_scores = np.full(self.swarm_size, np.inf)
        
        # Global best
        self.gbest = None
        self.gbest_score = np.inf
        
        # History for tracking
        self.history = {
            'best_fitness': [],
            'avg_fitness': [],
            'iterations': []
        }
    
    def decode(self, position: np.ndarray) -> list:
        """
        Decode particle position to VRP routes.
        
        Uses priority vector encoding: sort position values to get customer
        permutation, then greedily split into routes respecting capacity.
        
        Args:
            position: Real-valued vector of length n
        
        Returns:
            List of routes, each route is a list of node indices
        """
        # Map position to customer permutation via argsort
        # +1 because customers are 1..n (0 is depot)
        perm = np.argsort(position) + 1
        
        # Greedy split into routes
        routes = []
        current_route = [self.depot_idx]
        current_load = 0
        
        for cust_idx in perm:
            demand = self.instance.demands[cust_idx]
            
            # Check if customer fits in current route
            if current_load + demand <= self.instance.vehicle_capacity:
                current_route.append(cust_idx)
                current_load += demand
            else:
                # Close current route and start new one
                if len(current_route) > 1:  # Only add non-empty routes
                    current_route.append(self.depot_idx)
                    routes.append(current_route)
                
                current_route = [self.depot_idx, cust_idx]
                current_load = demand
        
        # Close last route
        if len(current_route) > 1:
            current_route.append(self.depot_idx)
            routes.append(current_route)
        
        return routes
    
    def fitness(self, position: np.ndarray) -> float:
        """
        Calculate fitness (total distance + penalties) for a particle position.
        
        Args:
            position: Particle position vector
        
        Returns:
            Fitness value (lower is better)
        """
        routes = self.decode(position)
        
        # Calculate total distance
        total_distance = sum(
            calculate_route_distance(route, self.instance.coords)
            for route in routes
        )
        
        # Apply 2-opt if enabled
        if self.use_2opt:
            improved_routes = []
            for route in routes:
                if len(route) > 3:  # Only improve routes with customers
                    # Extract customers (excluding depot endpoints)
                    customers = route[1:-1]
                    improved_customers = two_opt_improvement(
                        customers,
                        self.instance.coords,
                        max_iterations=PSO_CONFIG['2opt_iterations']
                    )
                    improved_route = [self.depot_idx] + improved_customers + [self.depot_idx]
                    improved_routes.append(improved_route)
                else:
                    improved_routes.append(route)
            
            # Recalculate distance with improved routes
            total_distance = sum(
                calculate_route_distance(route, self.instance.coords)
                for route in improved_routes
            )
        
        # Penalties for constraint violations
        penalty = 0.0
        
        # Penalty for exceeding vehicle limit
        if len(routes) > self.instance.num_vehicles:
            penalty += self.penalty_multiplier * (len(routes) - self.instance.num_vehicles)
        
        # Penalty for capacity violations
        for route in routes:
            route_demand = sum(self.instance.demands[node] for node in route)
            if route_demand > self.instance.vehicle_capacity:
                penalty += self.penalty_multiplier * (route_demand - self.instance.vehicle_capacity)
        
        return total_distance + penalty
    
    def update_swarm(self):
        """Update particle positions and velocities using PSO equations"""
        r1 = np.random.rand(self.swarm_size, self.dim)
        r2 = np.random.rand(self.swarm_size, self.dim)
        
        # PSO velocity update
        self.swarm_vel = (
            self.w * self.swarm_vel +
            self.c1 * r1 * (self.pbest - self.swarm_pos) +
            self.c2 * r2 * (self.gbest - self.swarm_pos)
        )
        
        # Clamp velocity
        vel_clamp = PSO_CONFIG['velocity_clamp']
        np.clip(self.swarm_vel, -vel_clamp, vel_clamp, out=self.swarm_vel)
        
        # Update position
        self.swarm_pos += self.swarm_vel
        
        # Clamp position to bounds
        pos_min, pos_max = PSO_CONFIG['position_bounds']
        np.clip(self.swarm_pos, pos_min, pos_max, out=self.swarm_pos)
    
    def solve(self, verbose: bool = True) -> VRPSolution:
        """
        Run PSO optimization.
        
        Args:
            verbose: Whether to print progress
        
        Returns:
            VRPSolution object
        """
        start_time = time.time()
        
        # Evaluate initial swarm
        for i in range(self.swarm_size):
            score = self.fitness(self.swarm_pos[i])
            self.pbest_scores[i] = score
            if score < self.gbest_score:
                self.gbest_score = score
                self.gbest = self.swarm_pos[i].copy()
        
        # Main optimization loop
        for iteration in range(self.max_iterations):
            # Update personal and global bests
            for i in range(self.swarm_size):
                score = self.fitness(self.swarm_pos[i])
                
                if score < self.pbest_scores[i]:
                    self.pbest_scores[i] = score
                    self.pbest[i] = self.swarm_pos[i].copy()
                
                if score < self.gbest_score:
                    self.gbest_score = score
                    self.gbest = self.swarm_pos[i].copy()
            
            # Update swarm
            self.update_swarm()
            
            # Track history
            avg_fitness = np.mean(self.pbest_scores)
            self.history['best_fitness'].append(self.gbest_score)
            self.history['avg_fitness'].append(avg_fitness)
            self.history['iterations'].append(iteration + 1)
            
            if verbose and (iteration + 1) % 20 == 0:
                print(f"Iteration {iteration + 1}/{self.max_iterations}: "
                      f"Best = {self.gbest_score:.2f}, Avg = {avg_fitness:.2f}")
        
        runtime = time.time() - start_time
        
        # Decode best solution
        best_routes = self.decode(self.gbest)
        
        # Apply 2-opt one more time to final solution if enabled
        if self.use_2opt:
            final_routes = []
            for route in best_routes:
                if len(route) > 3:
                    customers = route[1:-1]
                    improved_customers = two_opt_improvement(
                        customers,
                        self.instance.coords,
                        max_iterations=PSO_CONFIG['2opt_iterations'] * 2
                    )
                    final_routes.append([self.depot_idx] + improved_customers + [self.depot_idx])
                else:
                    final_routes.append(route)
            best_routes = final_routes
        
        # Calculate final distance
        total_distance = sum(
            calculate_route_distance(route, self.instance.coords)
            for route in best_routes
        )
        
        return VRPSolution(
            routes=best_routes,
            total_distance=total_distance,
            num_vehicles_used=len(best_routes),
            runtime=runtime
        )

