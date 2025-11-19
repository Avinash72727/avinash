# Delivery Route Optimization for E-Commerce Using Particle Swarm Optimization & Exact Baseline

A comprehensive implementation comparing Particle Swarm Optimization (PSO) against Google OR-Tools for solving the Vehicle Routing Problem (VRP).

## Project Overview

This project implements and compares two approaches to solving the Vehicle Routing Problem:
- **Baseline**: Google OR-Tools VRP solver (exact/heuristic hybrid)
- **Metaheuristic**: Particle Swarm Optimization (PSO) with priority vector encoding

## Features

- ✅ OR-Tools baseline solver with capacity constraints
- ✅ PSO solver with priority vector encoding and greedy route splitting
- ✅ 2-opt local search improvement for PSO routes
- ✅ Synthetic and clustered data generation
- ✅ Comprehensive evaluation metrics
- ✅ Route visualization and comparison plots
- ✅ Experiment suite for multiple problem sizes
- ✅ Stability analysis (multiple PSO runs)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "OTML AAT"
```

2. Create and activate virtual environment:

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note:** A virtual environment has already been created and dependencies installed. Simply activate it using the commands above.

## Quick Start

### Basic Usage

Run a single experiment with default parameters:
```bash
python main.py
```

Run with custom parameters:
```bash
python main.py --customers 30 --capacity 150 --vehicles 3 --seed 123
```

### Experiment Suite

Run experiments on multiple problem sizes:
```bash
python main.py --suite
```

### PSO Stability Analysis

Run PSO multiple times to analyze stability:
```bash
python main.py --customers 50 --pso-runs 10
```

### Generate Clustered Instances

Use clustered customer distribution (more realistic):
```bash
python main.py --clustered --customers 50
```

## Project Structure

```
.
├── main.py                 # Main execution script
├── config.py              # Configuration parameters
├── data_generator.py      # Synthetic data generation
├── ortools_solver.py      # OR-Tools baseline solver
├── pso_solver.py          # PSO solver implementation
├── evaluator.py           # Evaluation and comparison utilities
├── visualizer.py          # Route visualization
├── utils.py               # Utility functions and data structures
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Usage Examples

### Python API

```python
from data_generator import generate_synthetic_instance
from ortools_solver import solve_vrp_ortools
from pso_solver import PSOVRPSolver
from visualizer import plot_routes

# Generate problem instance
instance = generate_synthetic_instance(
    num_customers=50,
    vehicle_capacity=100,
    num_vehicles=5,
    seed=42
)

# Solve with OR-Tools
ortools_solution = solve_vrp_ortools(instance)

# Solve with PSO
pso_solver = PSOVRPSolver(instance)
pso_solution = pso_solver.solve()

# Visualize
plot_routes(instance, ortools_solution, title="OR-Tools Solution")
plot_routes(instance, pso_solution, title="PSO Solution")
```

## Configuration

Edit `config.py` to adjust:
- PSO parameters (swarm size, iterations, coefficients)
- OR-Tools solver settings
- Problem generation parameters
- Evaluation settings

## Output

Results are saved to the `results/` directory:
- `comparison_report.txt`: Text report with detailed metrics
- `comparison_results.csv`: CSV with comparison data
- `routes_*.png`: Route visualizations
- `routes_comparison.png`: Side-by-side comparison
- `metrics_comparison.png`: Bar charts of metrics
- `pso_convergence.png`: PSO convergence history

## Mathematical Formulation

The VRP is formulated as:

**Objective**: Minimize total travel distance
```
min Σ(k=1 to m) Σ(i∈N) Σ(j∈N) d_ij * x_ij^k
```

**Constraints**:
- Each customer visited exactly once
- Vehicle capacity limits
- Flow conservation
- Subtour elimination

## Algorithms

### OR-Tools
- Uses PATH_CHEAPEST_ARC first solution strategy
- Guided Local Search metaheuristic
- Handles capacity constraints
- Optional time window support

### PSO
- **Encoding**: Priority vector (real values → permutation via argsort)
- **Decoding**: Greedy route splitting respecting capacity
- **Local Search**: 2-opt improvement on routes
- **Parameters**: Configurable swarm size, inertia, cognitive/social coefficients

## Evaluation Metrics

- Total distance (primary metric)
- Number of vehicles used
- Runtime
- Constraint violations (capacity, unvisited customers)
- Solution gap from baseline
- Stability (mean/std across multiple runs)

## Results

Typical results show:
- **OR-Tools**: Near-optimal solutions quickly for small/medium instances
- **PSO**: Solutions within 5-15% of OR-Tools for medium instances
- **PSO + 2-opt**: Significantly improved over basic PSO

## Extensions

Potential extensions:
- Time windows (VRPTW)
- Real road distances via OpenStreetMap/OSRM
- Multi-depot VRP
- Multi-objective optimization
- Other metaheuristics (GA, ACO)

## Requirements

- Python 3.10+
- See `requirements.txt` for full list

## License

[Add your license here]

## Authors

[Add author information]

## References

- Google OR-Tools: https://developers.google.com/optimization
- Vehicle Routing Problem: Toth & Vigo (2014)
- Particle Swarm Optimization: Kennedy & Eberhart (1995)

