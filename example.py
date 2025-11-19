"""
Simple example script demonstrating VRP solver usage
"""
from data_generator import generate_synthetic_instance
from ortools_solver import solve_vrp_ortools
from pso_solver import PSOVRPSolver
from evaluator import VRPEvaluator
from visualizer import plot_routes, plot_comparison

# Generate a small problem instance
print("Generating VRP instance...")
instance = generate_synthetic_instance(
    num_customers=25,
    vehicle_capacity=100,
    num_vehicles=3,
    seed=42
)

print(f"Instance created: {len(instance.coords) - 1} customers, "
      f"capacity={instance.vehicle_capacity}, vehicles={instance.num_vehicles}")

# Solve with OR-Tools
print("\nSolving with OR-Tools...")
ortools_solution = solve_vrp_ortools(instance, time_limit=10)
print(f"OR-Tools solution: distance={ortools_solution.total_distance:.2f}, "
      f"vehicles={ortools_solution.num_vehicles_used}, "
      f"runtime={ortools_solution.runtime:.4f}s")

# Solve with PSO
print("\nSolving with PSO...")
pso_solver = PSOVRPSolver(
    instance,
    swarm_size=30,
    max_iterations=100,
    use_2opt=True
)
pso_solution = pso_solver.solve(verbose=True)
print(f"PSO solution: distance={pso_solution.total_distance:.2f}, "
      f"vehicles={pso_solution.num_vehicles_used}, "
      f"runtime={pso_solution.runtime:.4f}s")

# Evaluate solutions
print("\nEvaluating solutions...")
evaluator = VRPEvaluator(instance)
solutions = {
    'ortools': ortools_solution,
    'pso': pso_solution
}
comparison_df = evaluator.compare_solutions(solutions)
print("\nComparison:")
print(comparison_df.to_string(index=False))

# Visualize
print("\nGenerating visualizations...")
plot_routes(instance, ortools_solution, title="OR-Tools Solution", show=False)
plot_routes(instance, pso_solution, title="PSO Solution", show=False)
plot_comparison(instance, solutions, show=False)
print("Visualizations generated (plots saved)")

print("\nDone!")

