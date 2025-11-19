"""
Main execution script for VRP project
"""
import argparse
import numpy as np
from data_generator import generate_synthetic_instance, generate_clustered_instance
from ortools_solver import solve_vrp_ortools
from pso_solver import PSOVRPSolver
from evaluator import VRPEvaluator, create_comparison_report
from visualizer import (
    plot_routes, plot_comparison, plot_convergence, plot_metrics_comparison
)
from utils import VRPInstance
from config import PSO_CONFIG, ORTOOLS_CONFIG, PROBLEM_CONFIG
import os


def run_single_experiment(
    instance: VRPInstance,
    run_pso: bool = True,
    run_ortools: bool = True,
    pso_runs: int = 1,
    save_results: bool = True,
    output_dir: str = "results"
):
    """
    Run a single experiment comparing solvers.
    
    Args:
        instance: VRP problem instance
        run_pso: Whether to run PSO solver
        run_ortools: Whether to run OR-Tools solver
        pso_runs: Number of PSO runs (for stability analysis)
        save_results: Whether to save results
        output_dir: Directory to save results
    """
    print("=" * 80)
    print("VRP SOLVER COMPARISON")
    print("=" * 80)
    print(f"\nProblem Instance:")
    print(f"  - Customers: {len(instance.coords) - 1}")
    print(f"  - Vehicle capacity: {instance.vehicle_capacity}")
    print(f"  - Number of vehicles: {instance.num_vehicles}")
    print()
    
    solutions = {}
    evaluator = VRPEvaluator(instance)
    
    # Run OR-Tools
    if run_ortools:
        print("Running OR-Tools solver...")
        ortools_solution = solve_vrp_ortools(instance, time_limit=ORTOOLS_CONFIG['time_limit_seconds'])
        solutions['ortools'] = ortools_solution
        ortools_metrics = evaluator.evaluate_solution(ortools_solution)
        print(f"  Distance: {ortools_metrics['total_distance']:.2f}")
        print(f"  Vehicles: {ortools_metrics['num_vehicles_used']}")
        print(f"  Runtime: {ortools_metrics['runtime']:.4f}s")
        print(f"  Feasible: {ortools_metrics['is_feasible']}")
        print()
    
    # Run PSO
    if run_pso:
        print("Running PSO solver...")
        pso_solutions = []
        pso_solver = None  # Keep reference for history
        
        for run in range(pso_runs):
            if pso_runs > 1:
                print(f"  Run {run + 1}/{pso_runs}...")
            
            solver = PSOVRPSolver(
                instance,
                swarm_size=PSO_CONFIG['swarm_size'],
                max_iterations=PSO_CONFIG['max_iterations'],
                use_2opt=PSO_CONFIG['use_2opt']
            )
            solution = solver.solve(verbose=(pso_runs == 1))
            pso_solutions.append(solution)
            
            # Keep reference to last solver for history
            if run == 0:
                pso_solver = solver
            
            if pso_runs == 1:
                pso_metrics = evaluator.evaluate_solution(solution)
                print(f"  Distance: {pso_metrics['total_distance']:.2f}")
                print(f"  Vehicles: {pso_metrics['num_vehicles_used']}")
                print(f"  Runtime: {pso_metrics['runtime']:.4f}s")
                print(f"  Feasible: {pso_metrics['is_feasible']}")
        
        # Use best solution or average if multiple runs
        if pso_runs > 1:
            best_idx = np.argmin([s.total_distance for s in pso_solutions])
            solutions['pso'] = pso_solutions[best_idx]
            
            # Print statistics
            stats = evaluator.evaluate_multiple_runs(pso_solutions)
            print(f"\nPSO Statistics ({pso_runs} runs):")
            print(f"  Mean distance: {stats['mean_distance']:.2f} ± {stats['std_distance']:.2f}")
            print(f"  Best distance: {stats['min_distance']:.2f}")
            print(f"  Mean runtime: {stats['mean_runtime']:.4f}s")
            print(f"  Feasible runs: {stats['feasible_count']}/{stats['num_runs']}")
        else:
            solutions['pso'] = pso_solutions[0]
            if pso_solver is not None:
                solutions['_pso_history'] = pso_solver.history
        
        print()
    
    # Compare solutions (filter out non-solution entries)
    solutions_to_compare = {k: v for k, v in solutions.items() if not k.startswith('_')}
    
    if len(solutions_to_compare) > 0:
        print("=" * 80)
        print("COMPARISON RESULTS")
        print("=" * 80)
        baseline = 'ortools' if 'ortools' in solutions_to_compare else list(solutions_to_compare.keys())[0]
        comparison_df = evaluator.compare_solutions(solutions_to_compare, baseline_name=baseline)
        print(comparison_df.to_string(index=False))
        print()
    else:
        print("No solutions to compare.")
        comparison_df = None
    
    # Save results
    if save_results:
        os.makedirs(output_dir, exist_ok=True)
        
        # Save comparison report
        if len(solutions_to_compare) > 0:
            report_path = os.path.join(output_dir, "comparison_report.txt")
            create_comparison_report(instance, solutions_to_compare, report_path)
            print(f"Report saved to {report_path}")
        
        # Save comparison DataFrame
        if comparison_df is not None:
            csv_path = os.path.join(output_dir, "comparison_results.csv")
            comparison_df.to_csv(csv_path, index=False)
            print(f"Results CSV saved to {csv_path}")
        
        # Visualizations
        print("\nGenerating visualizations...")
        
        # Individual route plots
        for solver_name, solution in solutions_to_compare.items():
            plot_path = os.path.join(output_dir, f"routes_{solver_name}.png")
            plot_routes(instance, solution, 
                       title=f"{solver_name.upper()} Solution", 
                       save_path=plot_path, show=False)
        
        # Comparison plot (if multiple solvers)
        if len(solutions_to_compare) > 1:
            plot_path = os.path.join(output_dir, "routes_comparison.png")
            plot_comparison(instance, solutions_to_compare,
                           save_path=plot_path, show=False)
        
        # Metrics comparison
        if comparison_df is not None:
            plot_path = os.path.join(output_dir, "metrics_comparison.png")
            plot_metrics_comparison(comparison_df, save_path=plot_path, show=False)
        
        # PSO convergence (if available)
        if '_pso_history' in solutions:
            plot_path = os.path.join(output_dir, "pso_convergence.png")
            plot_convergence(solutions['_pso_history'], save_path=plot_path, show=False)
        
        print(f"All visualizations saved to {output_dir}/")
    
    return solutions, comparison_df


def run_experiment_suite(
    num_customers_list: list = [20, 50, 100],
    num_instances: int = 3,
    output_dir: str = "results"
):
    """
    Run experiments on multiple problem sizes.
    
    Args:
        num_customers_list: List of customer counts to test
        num_instances: Number of instances per size
        output_dir: Output directory
    """
    all_results = []
    
    for num_customers in num_customers_list:
        print(f"\n{'=' * 80}")
        print(f"EXPERIMENTING WITH {num_customers} CUSTOMERS")
        print(f"{'=' * 80}\n")
        
        for instance_idx in range(num_instances):
            print(f"\nInstance {instance_idx + 1}/{num_instances}")
            
            # Generate instance
            instance = generate_synthetic_instance(
                num_customers=num_customers,
                vehicle_capacity=PROBLEM_CONFIG['vehicle_capacity'],
                num_vehicles=PROBLEM_CONFIG['num_vehicles'],
                seed=instance_idx
            )
            
            # Run experiment
            solutions, comparison_df = run_single_experiment(
                instance,
                save_results=False,  # Don't save individual results
                output_dir=output_dir
            )
            
            # Add problem size info
            comparison_df['num_customers'] = num_customers
            comparison_df['instance_id'] = instance_idx
            all_results.append(comparison_df)
    
    # Aggregate results
    import pandas as pd
    aggregated_df = pd.concat(all_results, ignore_index=True)
    
    # Save aggregated results
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "aggregated_results.csv")
    aggregated_df.to_csv(csv_path, index=False)
    print(f"\nAggregated results saved to {csv_path}")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    summary = aggregated_df.groupby(['solver', 'num_customers']).agg({
        'total_distance': ['mean', 'std'],
        'runtime': ['mean', 'std'],
        'num_vehicles_used': ['mean', 'std']
    }).round(2)
    print(summary)
    
    return aggregated_df


def main():
    parser = argparse.ArgumentParser(description='VRP Solver Comparison')
    parser.add_argument('--customers', type=int, default=50,
                       help='Number of customers (default: 50)')
    parser.add_argument('--capacity', type=int, default=100,
                       help='Vehicle capacity (default: 100)')
    parser.add_argument('--vehicles', type=int, default=5,
                       help='Number of vehicles (default: 5)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--pso-runs', type=int, default=1,
                       help='Number of PSO runs for stability (default: 1)')
    parser.add_argument('--no-ortools', action='store_true',
                       help='Skip OR-Tools solver')
    parser.add_argument('--no-pso', action='store_true',
                       help='Skip PSO solver')
    parser.add_argument('--suite', action='store_true',
                       help='Run experiment suite on multiple sizes')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory (default: results)')
    parser.add_argument('--clustered', action='store_true',
                       help='Use clustered instance generation')
    
    args = parser.parse_args()
    
    if args.suite:
        # Run experiment suite
        run_experiment_suite(
            num_customers_list=[20, 50, 100],
            num_instances=3,
            output_dir=args.output_dir
        )
    else:
        # Run single experiment
        if args.clustered:
            instance = generate_clustered_instance(
                num_customers=args.customers,
                vehicle_capacity=args.capacity,
                num_vehicles=args.vehicles,
                seed=args.seed
            )
        else:
            instance = generate_synthetic_instance(
                num_customers=args.customers,
                vehicle_capacity=args.capacity,
                num_vehicles=args.vehicles,
                seed=args.seed
            )
        
        run_single_experiment(
            instance,
            run_pso=not args.no_pso,
            run_ortools=not args.no_ortools,
            pso_runs=args.pso_runs,
            output_dir=args.output_dir
        )


if __name__ == "__main__":
    main()

