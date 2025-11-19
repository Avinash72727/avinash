"""
Test script to verify project functionality
"""
import sys
from data_generator import generate_synthetic_instance
from ortools_solver import solve_vrp_ortools
from pso_solver import PSOVRPSolver
from evaluator import VRPEvaluator
from utils import validate_solution

def test_data_generation():
    """Test data generation"""
    print("=" * 60)
    print("TEST 1: Data Generation")
    print("=" * 60)
    
    instance = generate_synthetic_instance(
        num_customers=15,
        vehicle_capacity=100,
        num_vehicles=3,
        seed=42
    )
    
    assert len(instance.coords) == 16, "Should have 15 customers + 1 depot"
    assert instance.demands[0] == 0, "Depot demand should be 0"
    assert instance.vehicle_capacity > 0, "Capacity should be positive"
    
    print(f"[OK] Generated instance: {len(instance.coords)-1} customers")
    print(f"  Depot at: {instance.coords[0]}")
    print(f"  Vehicle capacity: {instance.vehicle_capacity}")
    print(f"  Number of vehicles: {instance.num_vehicles}")
    print(f"  Total demand: {instance.demands.sum()}")
    
    return instance


def test_ortools_solver(instance):
    """Test OR-Tools solver"""
    print("\n" + "=" * 60)
    print("TEST 2: OR-Tools Solver")
    print("=" * 60)
    
    solution = solve_vrp_ortools(instance, time_limit=10)
    
    assert solution is not None, "Solution should not be None"
    assert len(solution.routes) > 0, "Should have at least one route"
    assert solution.total_distance > 0, "Distance should be positive"
    
    print(f"[OK] OR-Tools solution found")
    print(f"  Total distance: {solution.total_distance:.2f}")
    print(f"  Vehicles used: {solution.num_vehicles_used}")
    print(f"  Runtime: {solution.runtime:.4f} seconds")
    print(f"  Number of routes: {len(solution.routes)}")
    
    # Validate solution
    violations = validate_solution(instance, solution)
    is_feasible = (
        violations['capacity_violations'] == 0 and
        len(violations['unvisited_customers']) == 0 and
        violations['invalid_routes'] == 0
    )
    print(f"  Feasible: {is_feasible}")
    
    return solution


def test_pso_solver(instance):
    """Test PSO solver"""
    print("\n" + "=" * 60)
    print("TEST 3: PSO Solver")
    print("=" * 60)
    
    solver = PSOVRPSolver(
        instance,
        swarm_size=20,
        max_iterations=50,
        use_2opt=False  # Faster for testing
    )
    
    solution = solver.solve(verbose=False)
    
    assert solution is not None, "Solution should not be None"
    assert len(solution.routes) > 0, "Should have at least one route"
    assert solution.total_distance > 0, "Distance should be positive"
    
    print(f"[OK] PSO solution found")
    print(f"  Total distance: {solution.total_distance:.2f}")
    print(f"  Vehicles used: {solution.num_vehicles_used}")
    print(f"  Runtime: {solution.runtime:.4f} seconds")
    print(f"  Number of routes: {len(solution.routes)}")
    print(f"  Best fitness: {solver.gbest_score:.2f}")
    
    # Validate solution
    violations = validate_solution(instance, solution)
    is_feasible = (
        violations['capacity_violations'] == 0 and
        len(violations['unvisited_customers']) == 0 and
        violations['invalid_routes'] == 0
    )
    print(f"  Feasible: {is_feasible}")
    
    return solution, solver


def test_evaluator(instance, ortools_solution, pso_solution):
    """Test evaluator"""
    print("\n" + "=" * 60)
    print("TEST 4: Evaluator")
    print("=" * 60)
    
    evaluator = VRPEvaluator(instance)
    
    # Evaluate individual solutions
    ortools_metrics = evaluator.evaluate_solution(ortools_solution)
    pso_metrics = evaluator.evaluate_solution(pso_solution)
    
    print(f"[OK] OR-Tools metrics:")
    print(f"  Distance: {ortools_metrics['total_distance']:.2f}")
    print(f"  Vehicles: {ortools_metrics['num_vehicles_used']}")
    print(f"  Feasible: {ortools_metrics['is_feasible']}")
    
    print(f"\n[OK] PSO metrics:")
    print(f"  Distance: {pso_metrics['total_distance']:.2f}")
    print(f"  Vehicles: {pso_metrics['num_vehicles_used']}")
    print(f"  Feasible: {pso_metrics['is_feasible']}")
    
    # Compare solutions
    solutions = {
        'ortools': ortools_solution,
        'pso': pso_solution
    }
    comparison_df = evaluator.compare_solutions(solutions)
    
    print(f"\n[OK] Comparison:")
    print(comparison_df.to_string(index=False))
    
    return comparison_df


def test_utils():
    """Test utility functions"""
    print("\n" + "=" * 60)
    print("TEST 5: Utility Functions")
    print("=" * 60)
    
    from utils import compute_distance_matrix, calculate_route_distance
    import numpy as np
    
    # Test distance matrix
    coords = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    dist_matrix = compute_distance_matrix(coords)
    
    assert dist_matrix.shape == (4, 4), "Distance matrix should be 4x4"
    assert np.allclose(dist_matrix[0, 1], 1.0), "Distance should be 1.0"
    assert np.allclose(dist_matrix[0, 0], 0.0), "Diagonal should be 0"
    
    print("[OK] Distance matrix computation works")
    
    # Test route distance
    route = [0, 1, 3, 2, 0]
    route_dist = calculate_route_distance(route, coords)
    assert route_dist > 0, "Route distance should be positive"
    
    print(f"[OK] Route distance calculation works: {route_dist:.2f}")
    
    # Test 2-opt
    from utils import two_opt_improvement
    route_2opt = two_opt_improvement([1, 2, 3], coords, max_iterations=5)
    assert len(route_2opt) == 3, "2-opt should preserve route length"
    
    print("[OK] 2-opt improvement works")


def main():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("VRP PROJECT TEST SUITE")
    print("=" * 60)
    
    try:
        # Test 1: Data generation
        instance = test_data_generation()
        
        # Test 2: OR-Tools solver
        ortools_solution = test_ortools_solver(instance)
        
        # Test 3: PSO solver
        pso_solution, pso_solver = test_pso_solver(instance)
        
        # Test 4: Evaluator
        comparison_df = test_evaluator(instance, ortools_solution, pso_solution)
        
        # Test 5: Utility functions
        test_utils()
        
        # Summary
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)
        print("\nProject is working correctly!")
        print(f"\nSolution Comparison:")
        print(f"  OR-Tools distance: {ortools_solution.total_distance:.2f}")
        print(f"  PSO distance: {pso_solution.total_distance:.2f}")
        if ortools_solution.total_distance > 0:
            gap = ((pso_solution.total_distance - ortools_solution.total_distance) / 
                   ortools_solution.total_distance) * 100
            print(f"  Gap: {gap:.2f}%")
        
        return 0
        
    except Exception as e:
        print(f"\n[FAILED] TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

