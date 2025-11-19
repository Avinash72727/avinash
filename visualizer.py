"""
Visualization utilities for VRP solutions
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Optional
from utils import VRPInstance, VRPSolution


def plot_routes(
    instance: VRPInstance,
    solution: VRPSolution,
    title: str = "VRP Solution",
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot VRP solution routes on 2D plane.
    
    Args:
        instance: VRP problem instance
        solution: VRP solution to visualize
        title: Plot title
        save_path: Optional path to save figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    coords = instance.coords
    depot = coords[instance.depot_index]
    
    # Generate distinct colors for routes
    colors = plt.cm.tab20(np.linspace(0, 1, len(solution.routes)))
    
    # Plot depot
    ax.scatter(depot[0], depot[1], c='red', s=200, marker='s', 
               label='Depot', zorder=5, edgecolors='black', linewidths=2)
    
    # Plot customers
    customer_coords = coords[1:]
    ax.scatter(customer_coords[:, 0], customer_coords[:, 1], 
              c='lightblue', s=100, marker='o', 
              label='Customers', zorder=3, edgecolors='black', linewidths=1)
    
    # Plot routes
    for route_idx, route in enumerate(solution.routes):
        if len(route) < 2:
            continue
        
        route_coords = coords[route]
        color = colors[route_idx]
        
        # Draw route lines
        ax.plot(route_coords[:, 0], route_coords[:, 1], 
               color=color, linewidth=2, alpha=0.7, zorder=1)
        
        # Draw arrows to show direction
        for i in range(len(route) - 1):
            start = route_coords[i]
            end = route_coords[i + 1]
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            
            # Only draw arrow if segment is long enough
            if np.linalg.norm([dx, dy]) > 0.5:
                ax.annotate('', xy=end, xytext=start,
                           arrowprops=dict(arrowstyle='->', color=color, 
                                         lw=1.5, alpha=0.6))
    
    # Add customer labels
    for i in range(1, len(coords)):
        ax.annotate(f'{i}', (coords[i][0], coords[i][1]), 
                   fontsize=8, ha='center', va='center')
    
    ax.set_xlabel('X Coordinate', fontsize=12)
    ax.set_ylabel('Y Coordinate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_comparison(
    instance: VRPInstance,
    solutions: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot multiple solutions side by side for comparison.
    
    Args:
        instance: VRP problem instance
        solutions: Dictionary mapping solver names to solutions
        save_path: Optional path to save figure
        show: Whether to display the plot
    """
    num_solvers = len(solutions)
    fig, axes = plt.subplots(1, num_solvers, figsize=(6 * num_solvers, 6))
    
    if num_solvers == 1:
        axes = [axes]
    
    coords = instance.coords
    depot = coords[instance.depot_index]
    
    for ax_idx, (solver_name, solution) in enumerate(solutions.items()):
        ax = axes[ax_idx]
        
        # Generate colors for routes
        colors = plt.cm.tab20(np.linspace(0, 1, len(solution.routes)))
        
        # Plot depot
        ax.scatter(depot[0], depot[1], c='red', s=200, marker='s', 
                  zorder=5, edgecolors='black', linewidths=2)
        
        # Plot customers
        customer_coords = coords[1:]
        ax.scatter(customer_coords[:, 0], customer_coords[:, 1], 
                  c='lightblue', s=80, marker='o', 
                  zorder=3, edgecolors='black', linewidths=1)
        
        # Plot routes
        for route_idx, route in enumerate(solution.routes):
            if len(route) < 2:
                continue
            
            route_coords = coords[route]
            color = colors[route_idx]
            ax.plot(route_coords[:, 0], route_coords[:, 1], 
                   color=color, linewidth=2, alpha=0.7, zorder=1)
        
        ax.set_title(f'{solver_name.upper()}\n'
                    f'Distance: {solution.total_distance:.2f}\n'
                    f'Vehicles: {solution.num_vehicles_used}',
                    fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison figure saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_convergence(
    pso_history: dict,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot PSO convergence history.
    
    Args:
        pso_history: History dictionary from PSOVRPSolver
        save_path: Optional path to save figure
        show: Whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    iterations = pso_history['iterations']
    best_fitness = pso_history['best_fitness']
    avg_fitness = pso_history['avg_fitness']
    
    ax.plot(iterations, best_fitness, 'b-', linewidth=2, label='Best Fitness')
    ax.plot(iterations, avg_fitness, 'r--', linewidth=1.5, label='Average Fitness', alpha=0.7)
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Fitness (Total Distance)', fontsize=12)
    ax.set_title('PSO Convergence History', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Convergence plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_metrics_comparison(
    comparison_df,
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot bar charts comparing metrics across solvers.
    
    Args:
        comparison_df: DataFrame from evaluator.compare_solutions()
        save_path: Optional path to save figure
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    solvers = comparison_df['solver'].values
    
    # Distance comparison
    axes[0, 0].bar(solvers, comparison_df['total_distance'], color='steelblue')
    axes[0, 0].set_ylabel('Total Distance', fontsize=11)
    axes[0, 0].set_title('Total Distance Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Runtime comparison
    axes[0, 1].bar(solvers, comparison_df['runtime'], color='coral')
    axes[0, 1].set_ylabel('Runtime (seconds)', fontsize=11)
    axes[0, 1].set_title('Runtime Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Vehicles used
    axes[1, 0].bar(solvers, comparison_df['num_vehicles_used'], color='lightgreen')
    axes[1, 0].set_ylabel('Number of Vehicles', fontsize=11)
    axes[1, 0].set_title('Vehicles Used', fontsize=12, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Gap from baseline (if available)
    if 'gap_percent' in comparison_df and comparison_df['gap_percent'].notna().any():
        gap_data = comparison_df['gap_percent'].fillna(0)
        axes[1, 1].bar(solvers, gap_data, color='gold')
        axes[1, 1].set_ylabel('Gap from Baseline (%)', fontsize=11)
        axes[1, 1].set_title('Solution Gap', fontsize=12, fontweight='bold')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    else:
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()

