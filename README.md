# heat_solver – 1-D heat-equation solver (FTCS)

A tiny pure-Python program that solves

\[
\frac{\partial u}{\partial t} = \alpha \frac{\partial^{2}u}{\partial x^{2}}
\]

on a one-dimensional domain using the explicit forward-time central-space (FTCS) scheme.  
All parameters are read from a JSON file, the solution is written to CSV, and optional Matplotlib visualisations are provided.

---

## Getting started

### 1. Clone / download the repository

```bash
git clone https://github.com/your-org/heat_solver.git
cd heat_solver
```

### 2. Install dependencies

```bash
# runtime dependencies
pip3 install -r requirements.txt          # numpy, pandas, matplotlib

# development dependencies (tests, docs)
pip3 install -r dev-requirements.txt      # pytest, sphinx, …
```

### 3. Create a configuration file (config.json)
```json
{
  "L": 1.0,
  "T": 0.2,
  "nx": 51,
  "nt": 2000,
  "alpha": 1e-4,
  "bc_left": 0.0,
  "bc_right": 0.0,
  "initial": "sin",
  "initial_amp": 100.0,
  "output_interval": 200
}
```

### 4. Run the solver
```bash
python heat_solver.py config.json -o temperature.csv
```