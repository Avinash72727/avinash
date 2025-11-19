"""
Evaluation and comparison utilities for VRP solvers
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from utils import VRPInstance, VRPSolution, validate_solution


class VRPEvaluator:
    """Evaluator for comparing VRP solutions"""
    
    def __init__(self, instance: VRPInstance):
        self.instance = instance
    
    def evaluate_solution(self, solution: VRPSolution) -> Dict:
        """
        Evaluate a single solution.
        
        Returns:
            Dictionary with evaluation metrics
        """
        violations = validate_solution(self.instance, solution)
        
        metrics = {
            'total_distance': solution.total_distance,
            'num_vehicles_used': solution.num_vehicles_used,
            'runtime': solution.runtime,
            'capacity_violations': violations['capacity_violations'],
            'unvisited_customers': len(violations['unvisited_customers']),
            'invalid_routes': violations['invalid_routes'],
            'vehicle_limit_violation': violations['vehicle_limit_violation'],
            'is_feasible': (
                violations['capacity_violations'] == 0 and
                len(violations['unvisited_customers']) == 0 and
                violations['invalid_routes'] == 0 and
                not violations['vehicle_limit_violation']
            )
        }
        
        return metrics
    
    def compare_solutions(
        self,
        solutions: Dict[str, VRPSolution],
        baseline_name: str = 'ortools'
    ) -> pd.DataFrame:
        """
        Compare multiple solutions.
        
        Args:
            solutions: Dictionary mapping solver names to solutions
            baseline_name: Name of baseline solver for gap calculation
        
        Returns:
            DataFrame with comparison metrics
        """
        results = []
        
        baseline_distance = None
        if baseline_name in solutions:
            baseline_distance = solutions[baseline_name].total_distance
        
        for solver_name, solution in solutions.items():
            metrics = self.evaluate_solution(solution)
            metrics['solver'] = solver_name
            
            # Calculate gap from baseline
            if baseline_distance is not None and baseline_distance > 0:
                gap = ((metrics['total_distance'] - baseline_distance) / baseline_distance) * 100
                metrics['gap_percent'] = gap
            else:
                metrics['gap_percent'] = None
            
            results.append(metrics)
        
        df = pd.DataFrame(results)
        return df
    
    def evaluate_multiple_runs(
        self,
        solutions_list: List[VRPSolution]
    ) -> Dict:
        """
        Evaluate multiple runs of the same solver (for stability analysis).
        
        Args:
            solutions_list: List of solutions from multiple runs
        
        Returns:
            Dictionary with statistics
        """
        distances = [s.total_distance for s in solutions_list]
        runtimes = [s.runtime for s in solutions_list]
        vehicles = [s.num_vehicles_used for s in solutions_list]
        
        stats = {
            'mean_distance': np.mean(distances),
            'std_distance': np.std(distances),
            'min_distance': np.min(distances),
            'max_distance': np.max(distances),
            'mean_runtime': np.mean(runtimes),
            'std_runtime': np.std(runtimes),
            'mean_vehicles': np.mean(vehicles),
            'std_vehicles': np.std(vehicles),
            'num_runs': len(solutions_list),
            'feasible_count': sum(
                1 for s in solutions_list
                if self.evaluate_solution(s)['is_feasible']
            )
        }
        
        return stats


def create_comparison_report(
    instance: VRPInstance,
    solutions: Dict[str, VRPSolution],
    output_file: str = None
) -> str:
    """
    Create a text report comparing solutions.
    
    Args:
        instance: VRP instance
        solutions: Dictionary of solver name -> solution
        output_file: Optional file to save report
    
    Returns:
        Report as string
    """
    evaluator = VRPEvaluator(instance)
    comparison_df = evaluator.compare_solutions(solutions)
    
    report_lines = [
        "=" * 80,
        "VRP SOLUTION COMPARISON REPORT",
        "=" * 80,
        f"\nProblem Instance:",
        f"  - Number of customers: {len(instance.coords) - 1}",
        f"  - Vehicle capacity: {instance.vehicle_capacity}",
        f"  - Number of vehicles: {instance.num_vehicles}",
        "\n" + "=" * 80,
        "\nSolution Comparison:\n"
    ]
    
    # Add comparison table
    report_lines.append(comparison_df.to_string(index=False))
    
    report_lines.append("\n" + "=" * 80)
    report_lines.append("\nDetailed Metrics:\n")
    
    for solver_name, solution in solutions.items():
        metrics = evaluator.evaluate_solution(solution)
        report_lines.append(f"\n{solver_name.upper()}:")
        report_lines.append(f"  Total Distance: {metrics['total_distance']:.2f}")
        report_lines.append(f"  Vehicles Used: {metrics['num_vehicles_used']}")
        report_lines.append(f"  Runtime: {metrics['runtime']:.4f} seconds")
        report_lines.append(f"  Feasible: {metrics['is_feasible']}")
        if metrics['capacity_violations'] > 0:
            report_lines.append(f"  Capacity Violations: {metrics['capacity_violations']}")
        if metrics['unvisited_customers'] > 0:
            report_lines.append(f"  Unvisited Customers: {metrics['unvisited_customers']}")
    
    report = "\n".join(report_lines)
    
    if output_file:
        with open(output_file, 'w') as f:
            f.write(report)
    
    return report

