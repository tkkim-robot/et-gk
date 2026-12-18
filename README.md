# Event-Triggered Gatekeeper

Safe urban VTOL flight under bounded wind disturbances.

This repository contains the reference implementation of an event-triggered  
gatekeeper (ET-GK) for a 21-state Babyshark lift-plus-cruise VTOL aircraft. It  
combines the full nonlinear aircraft dynamics, a nominal flight controller, a  
reduced-order backup NMPC, safety validation, asynchronous planning,  
urban obstacle fields, and bounded wind disturbances.

![Overview of the Event-Triggered Gatekeeper urban VTOL case study](docs/assets/et-gk-overview.svg)

The nominal controller tracks a direct flight reference. Gatekeeper checks a  
candidate trajectory made of a nominal segment followed by a backup maneuver and  
commits it only when the complete trajectory is safe. ET-GK avoids repeating the  
full switching-time search while the previously certified trajectory still has enough  
time remaining.

## Run the code

### Requirements

- Python 3.12 or newer
- uv

### 1. Install

Clone the repository and install the locked environment:

```bash
git clone https://github.com/admenon1/et-gk-vtol.git
cd et-gk-vtol
uv sync --python 3.12 --locked --extra examples
```

This creates `.venv` and installs the local `crazyflow` and `gatekeeper`
packages in editable mode. The first run includes JAX compilation and will take
longer than later runs.

To use pip instead of uv:

```bash
git clone https://github.com/admenon1/et-gk-vtol.git
cd et-gk-vtol
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
```

For CUDA 12 on Linux:

```bash
git clone https://github.com/admenon1/et-gk-vtol.git
cd et-gk-vtol
uv sync --python 3.12 --locked --extra examples --extra gpu
```

JAX is pinned to 0.11.1 and MuJoCo to 3.12.0. Import `crazyflow` before SciPy. If
another library imports SciPy first, start Python with `SCIPY_ARRAY_API=1` set.

### 2. Run the full ET-GK simulation

From the repository root:

```bash
uv run python -m examples.vtol_gk --duration 60 --plot
```

This runs the full Babyshark dynamics through the urban environment with:

- asynchronous event-triggered gatekeeper updates;
- a 12 m/s nominal cruise reference;
- four tall-building obstacles;
- bounded random wind;

The simulation prints the current event state, active policy, wind, aircraft  
position, remaining switching time, obstacle clearance, and search  
status. At the end it reports collision count, minimum clearance, loop and  
gatekeeper computation time, backup usage, and full-search frequency.

The default trajectory is written to `runs/vtol_gk.csv`. `--plot` saves a
plot beside the CSV. With `RECORD = True`, the script also records a MuJoCo MP4
at the path configured in [`examples/vtol_gk.py`](examples/vtol_gk.py).

The main configuration is kept near the top of that file:

| Setting           | Default           | Info                                          |
| ----------------- | ----------------- | --------------------------------------------- |
| `GATEKEEPER_MODE` | `"et"`            | `"nominal"`, `"tt"`, or `"et"`                |
| `EXECUTION_MODE`  | `"async"`         | synchronous or asynchronous gatekeeper search |
| `START`, `GOAL`   | Fixed urban route | Initial and target position                   |
| `TALL_BUILDINGS`  | Four buildings    | Obstacle geometry                             |
| `WIND_ENABLED`    | `True`            | Enable the bounded disturbance                |
| `DEVIATION_SLOPE` | `0.139494`        | Disturbance Deviation Bound                   |
| `RECORD`          | `True`            | Save a rendered MP4                           |

### 3. Reproduce the fixed comparison

Run the nominal controller, time-triggered gatekeeper, and event-triggered
gatekeeper on the same initial condition, buildings, and wind realization:

```bash
uv run python -m examples.benchmark_vtol_gk \
  --scenario-mode fixed \
  --n-trials 1 \
  --algorithms nominal tt_gk et_gk \
  --execution-mode async \
  --plot
```

The benchmark writes per-run CSV files, a summary CSV, scenario JSON, and plots
under `runs/vtol_benchmark/`. A single three-method run also produces trajectory
and gatekeeper-time SVGs. Scenarios without a valid initial gatekeeper plan are
discarded for every method so that the comparison remains paired.

For randomized trials:

```bash
uv run python -m examples.benchmark_vtol_gk \
  --n-trials 50 \
  --seed 42 \
  --algorithms nominal tt_gk et_gk \
  --execution-mode async \
  --plot \
  --output-dir runs/vtol_benchmark
```

Use `--no-wind` to remove the disturbance or `--execution-mode sync` to make
the switching-time searches blocking. Run the following for every available
option:

```bash
uv run python -m examples.benchmark_vtol_gk --help
```

## Simulation recordings

These animations use the same fixed urban scenario, camera view, and wind
realization.

### Nominal controller

![Nominal VTOL controller in the fixed urban scenario](docs/assets/mujoco-nominal.gif)

Direct reference tracking without a gatekeeper safety filter.

### Time-triggered gatekeeper

![Time-triggered gatekeeper in the fixed urban scenario](docs/assets/mujoco-tt-gk.gif)

TT-GK requests a switching-time search at every available gatekeeper sample.

### Event-triggered gatekeeper

![Event-triggered gatekeeper in the fixed urban scenario](docs/assets/mujoco-et-gk.gif)

ET-GK skips searches during event-inactive intervals and while a background
search is already running.

## Other runnable examples

```bash
uv run python -m examples.quadrotor_waypoints --plot
uv run python -m examples.vtol_waypoints --plot
uv run python -m examples.vtol_waypoints --maneuver waypoints --plot
uv run python -m examples.calibrate_vtol_wind_beta \
  --trials 50 \
  --seed 7 \
  --safety-factor 1.2
```

These flight examples open a MuJoCo viewer and save trajectory data. The last  
command here recalibrates the wind-deviation bound used by candidate validation.

## How the gatekeeper works

- `ReferenceNMPC` generates a 10 s backup maneuver followed by a 10 s terminal
hover reference.
- `TTGatekeeper` selects the latest nominal-to-backup switching time whose full
nonlinear rollout passes obstacle, actuator, and terminal-set validation.
- ET-GK reuses the committed plan until its remaining switching time approaches
the computation-time bound. `AsyncGatekeeper` searches in the background and
revalidates completed candidates before committing them.

The nominal and backup trackers run at 100 Hz with five 500 Hz dynamics steps
per control interval. Obstacles are inflated by the aircraft's 1.328 m enclosing
radius and a 0.5 m safety margin; wind deviation tightens clearance over the
prediction horizon.

## Dynamics reference

The Babyshark model uses SI units, a z-up world frame, a forward-left-up body
frame, and xyzw quaternions. Its 21-state vector contains position, attitude,
linear and angular velocity, four lift-rotor states, a pusher state, and three
control-surface states. The eight commands are
`[lift1, lift2, lift3, lift4, pusher, elevator, aileron, rudder]`.

The [VTOL controller](crazyflow/control/vtol.py) uses cascaded geometric PD
feedback with aerodynamic feedforward. The full model and RK4 step are in
[`crazyflow/dynamics/vtol/model.py`](crazyflow/dynamics/vtol/model.py). The
repository also retains Crazyflow's 17-state quadrotor models and Mellinger
controller for comparison examples.

## Write a controller

Create a VTOL simulator with `Sim(drone="babyshark", dynamics=Dynamics.vtol, control=Control.actuator)`, read the 21-state vector with
`crazyflow.dynamics.vtol.sim.state_vector`, and send an eight-value command with
`sim.actuator_control`. Standalone differentiable rollouts use `vtol.derivative`
or `vtol.step` and can be batched with `jax.vmap`.

## Repository layout

```text
crazyflow/    Aircraft dynamics, controllers, simulation, and models
gatekeeper/   Backup NMPC, safety validation, and GK implementations
examples/     Main urban simulation, benchmark, and flight examples
docs/         Static project website and recorded media
tests/        Dynamics, controller, and gatekeeper regression tests
```

## Acknowledgments

The simulator structure and quadrotor models are based on Martin Schuck's
[Crazyflow](https://github.com/learnsyslab/crazyflow). The original MIT license
is retained in [LICENSE](LICENSE).
