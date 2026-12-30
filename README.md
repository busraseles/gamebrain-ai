
# GameBrain AI

## Reinforcement Learning Based Autonomous Racing

GameBrain AI is a 2D autonomous racing simulation designed to explore reinforcement learning, virtual sensors, vehicle dynamics, reward engineering, and intelligent decision-making.

The project aims to train an autonomous racing agent using Proximal Policy Optimization (PPO) in a custom Gymnasium environment built with Python and Pygame.

## Project Status

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Pygame](https://img.shields.io/badge/Pygame-2.6.1-green)
![Gymnasium](https://img.shields.io/badge/Gymnasium-Integrated-orange)
![Tests](https://img.shields.io/badge/Tests-114%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-0.4.0-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Project Objectives

- Develop a custom autonomous racing simulation.
- Implement vehicle physics and collision detection.
- Simulate virtual LiDAR sensors using ray casting.
- Build a normalized observation pipeline.
- Develop a Gymnasium-compatible reinforcement learning environment.
- Design an effective reward function.
- Train an autonomous racing agent using PPO.
- Optimize simulation and training performance.
- Evaluate agent behavior using measurable performance metrics.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pygame | Simulation and visualization |
| NumPy | Numerical operations |
| Gymnasium | Reinforcement learning environment |
| Pytest | Automated testing |
| Git | Version control |
| GitHub | Source code management |

Planned technologies:

- Stable-Baselines3
- PyTorch
- TensorBoard
- Matplotlib

## Current Features

### Vehicle Physics

- Acceleration and braking
- Friction-based deceleration
- Speed-dependent steering
- Delta-time-based movement
- Maximum speed constraints
- Vehicle rotation
- Vehicle reset mechanism

### Racing Track

- Custom 2D racing track
- Pixel-mask-based collision detection
- Inner and outer track boundaries
- Direction-sensitive checkpoints
- Sequential checkpoint validation
- Lap completion tracking

### Virtual LiDAR

The vehicle uses nine virtual LiDAR rays to detect surrounding obstacles.

| Parameter | Value |
|---|---|
| Number of rays | 9 |
| Field of view | 180 degrees |
| Maximum range | 250 pixels |
| Ray step size | 2 pixels |
| Sensor origin | Vehicle center |

The LiDAR system uses ray casting to calculate obstacle distances from the track collision mask.

### Observation Space

The observation vector contains ten normalized numerical features:

- Nine LiDAR distance measurements
- One vehicle speed measurement

Observation structure:

```text
[
    lidar_0,
    lidar_1,
    lidar_2,
    lidar_3,
    lidar_4,
    lidar_5,
    lidar_6,
    lidar_7,
    lidar_8,
    normalized_speed
]
```

| Property | Value |
|---|---|
| Space type | Box |
| Shape | (10,) |
| Data type | float32 |
| Minimum value | 0.0 |
| Maximum value | 1.0 |

### Action Space

The environment uses seven discrete actions.

| Action ID | Description |
|---|---|
| 0 | Coast |
| 1 | Accelerate |
| 2 | Brake |
| 3 | Steer left |
| 4 | Steer right |
| 5 | Accelerate and steer left |
| 6 | Accelerate and steer right |

Action space:

```python
spaces.Discrete(7)
```

### Gymnasium Environment

The custom `RacingEnv` class integrates the simulation with the standard Gymnasium API.

Implemented methods:

- `reset()`
- `step()`
- `render()`
- `close()`

Additional capabilities:

- Episode management
- Seed-based reproducibility
- Observation validation
- Action decoding and validation
- Reward calculation
- Termination and truncation handling
- Environment compatibility validation

### Episode Lifecycle

An episode begins with the vehicle at its initial track position.

The episode terminates when:

- The vehicle collides with a track boundary.
- The vehicle completes a full lap.

The episode is truncated when:

- The maximum step limit is reached.
- The visualization window is closed during a step.

The default maximum episode length is 3,000 simulation steps.

### Baseline Reward System

The current reward function provides a baseline for future reward engineering.

| Event | Reward |
|---|---:|
| Normal simulation step | 0 |
| Checkpoint passed | +10 |
| Lap completion bonus | +50 |
| Collision | -20 |

Completing the final checkpoint and a full lap produces a combined reward of +60.

This reward system will be improved during Task 005.

### Rendering Modes

The environment supports three operating modes.

| Mode | Description |
|---|---|
| Human | Real-time Pygame visualization |
| Headless | Simulation without opening a window |
| RGB Array | Returns the rendered frame as a NumPy array |

RGB array properties:

```text
Shape: (700, 1000, 3)
Data type: uint8
```

Headless mode removes visualization overhead and allows the simulation to run faster during reinforcement learning training.

## System Architecture

```mermaid
flowchart TD
    A[Agent] --> B[Gymnasium Racing Environment]
    B --> C[Action Decoder]
    C --> D[Vehicle Physics]
    D --> E[Track and Collision Detection]
    D --> F[Virtual LiDAR]
    E --> G[Checkpoint Manager]
    E --> H[Reward Calculator]
    G --> H
    F --> I[Observation Builder]
    D --> I
    I --> J[Observation Vector]
    H --> K[Reward and Episode Status]
    J --> A
    K --> A
```

## Reinforcement Learning Pipeline

```mermaid
flowchart LR
    A[Observation] --> B[Agent]
    B --> C[Action]
    C --> D[Environment]
    D --> E[Reward]
    D --> F[Next Observation]
    E --> B
    F --> B
```

The current implementation supports random agents.

PPO-based policy training will be introduced in a future development stage.

## Project Structure

```text
gamebrain-ai/
|
|-- assets/
|
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- main.py
|   |
|   |-- simulation/
|   |   |-- __init__.py
|   |   |-- car.py
|   |   |-- track.py
|   |   |-- checkpoint.py
|   |   |-- lidar.py
|   |   |-- observation.py
|   |
|   |-- environment/
|       |-- __init__.py
|       |-- racing_env.py
|
|-- scripts/
|   |-- random_agent.py
|   |-- visual_agent.py
|   |-- benchmark_env.py
|
|-- tests/
|   |-- test_car.py
|   |-- test_track.py
|   |-- test_checkpoint.py
|   |-- test_lidar.py
|   |-- test_observation.py
|   |-- test_racing_env.py
|
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/busraseles/gamebrain-ai.git
cd gamebrain-ai
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

### Manual Driving Simulation

```bash
python -m src.main
```

Controls:

| Key | Action |
|---|---|
| W | Accelerate |
| S | Brake |
| A | Steer left |
| D | Steer right |
| L | Toggle LiDAR visualization |

### Random Agent

Run the environment using randomly selected actions:

```bash
python -m scripts.random_agent
```

### Visual Agent

Observe a random agent interacting with the racing environment:

```bash
python -m scripts.visual_agent
```

### Headless Benchmark

Measure simulation performance without rendering:

```bash
python -m scripts.benchmark_env
```

### Gymnasium Compatibility Check

```bash
python -c "from gymnasium.utils.env_checker import check_env; from src.environment import RacingEnv; check_env(RacingEnv(), skip_render_check=True)"
```

### Automated Tests

Run the complete test suite:

```bash
python -m pytest -v
```

Run only the environment tests:

```bash
python -m pytest tests/test_racing_env.py -v
```

## Environment Usage Example

```python
from src.environment import RacingEnv

env = RacingEnv(render_mode=None)

try:
    observation, info = env.reset(seed=42)

    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

    print("Episode completed.")
    print("Total reward:", info["total_reward"])

finally:
    env.close()
```

## Performance Benchmark

The following results were recorded during Task 004 using headless simulation and random actions.

| Metric | Result |
|---|---:|
| Total simulation steps | 10,000 |
| Completed episodes | 12 |
| Execution time | 4.23 seconds |
| Simulation throughput | 2,364.92 steps/second |
| Speed relative to 60 Hz | 39.42x |
| Estimated time for 1M steps | 7.05 minutes |

These results represent environment execution performance only.

Actual PPO training time will also include neural network inference, optimization, and other training-related computations.

Benchmark results may vary depending on hardware and system conditions.

## Automated Testing Results

| Test Module | Passed Tests |
|---|---:|
| Vehicle Physics | 19 |
| Racing Track | 10 |
| Checkpoint Management | 13 |
| Virtual LiDAR | 18 |
| Observation Pipeline | 12 |
| Gymnasium Environment | 42 |
| **Total** | **114** |

Current test success rate: **100%**

The environment has also passed the Gymnasium Environment Checker.

Human rendering and window closure have been manually verified.

## Development Roadmap

| Task | Description | Status |
|---|---|---|
| 001 | Project Setup and Initial Simulation | Completed |
| 002 | Racing Track and Vehicle Physics | Completed |
| 003 | Virtual LiDAR and Observation Pipeline | Completed |
| 004 | Gymnasium Reinforcement Learning Environment | Completed |
| 005 | Reward Engineering | Planned |
| 006 | PPO Agent Training | Planned |
| 007 | Performance Optimization | Planned |
| 008 | Agent Performance Analysis | Planned |
| 009 | User Interface and Visualization | Planned |
| 010 | Final Testing and Documentation | Planned |

## Current Limitations

- The environment currently uses a single racing track.
- Vehicle dynamics are simplified.
- LiDAR uses fixed-step ray casting.
- The reward function is currently sparse.
- The observation vector does not include checkpoint direction.
- PPO training has not yet been implemented.
- Autonomous racing performance has not yet been evaluated.

These limitations will be addressed where appropriate during future development stages.

## Author

Büşra Seleş

Computer Engineering

GitHub: https://github.com/busraseles

## Project Purpose

This project is developed as a practical learning and engineering portfolio project focused on reinforcement learning, autonomous systems, virtual sensing, simulation, and artificial intelligence.
