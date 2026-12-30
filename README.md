
# GameBrain AI

### Reinforcement Learning Based Autonomous Racing

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Pygame](https://img.shields.io/badge/Pygame-2.6.1-green)
![Gymnasium](https://img.shields.io/badge/Gymnasium-RL-orange)
![Tests](https://img.shields.io/badge/Tests-211%20Passed-brightgreen)
![Version](https://img.shields.io/badge/Version-0.5.0-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Overview

GameBrain AI is a reinforcement learning project focused
on developing an autonomous racing agent capable of
learning safe and efficient driving strategies within
a custom-built 2D simulation environment.

The project combines vehicle physics, virtual LiDAR,
geometric progress tracking, reward engineering,
and a Gymnasium-compatible reinforcement learning
environment.

The primary objective is to train an autonomous agent
using Proximal Policy Optimization (PPO) without
relying on predefined driving rules.

## Project Objectives

- Develop a custom autonomous racing simulator.
- Implement realistic basic vehicle dynamics.
- Simulate environmental perception using virtual LiDAR.
- Build a Gymnasium-compatible RL environment.
- Design a modular reward engineering architecture.
- Investigate and mitigate reward hacking.
- Train an autonomous racing agent using PPO.
- Evaluate driving safety and learning performance.
- Maintain a modular and testable codebase.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core development |
| Pygame | Simulation and visualization |
| NumPy | Numerical computation |
| Gymnasium | Reinforcement learning environment |
| Pytest | Automated testing |
| Git & GitHub | Version control |
| Stable-Baselines3 | Planned PPO training |
| PyTorch | Planned neural network training |

## System Architecture

```mermaid
flowchart TD
    A[Simulation Environment] --> B[Vehicle Physics]
    A --> C[Track and Checkpoints]
    A --> D[Virtual LiDAR]
    B --> E[Observation Builder]
    D --> E
    B --> F[Reward Engine]
    C --> F
    D --> F
    E --> G[Gymnasium Environment]
    F --> G
    G --> H[PPO Agent - Planned]
    H --> I[Action Selection]
    I --> A
```

## Core Features

### Vehicle Simulation

- Acceleration and braking
- Friction and speed limitations
- Speed-dependent steering
- Frame-independent movement
- Pixel-mask collision detection
- Direction-sensitive checkpoints
- Lap completion tracking

### Virtual LiDAR

The vehicle uses nine virtual LiDAR rays to perceive
its surroundings.

| Parameter | Value |
|---|---:|
| Number of rays | 9 |
| Field of view | 180 degrees |
| Maximum range | 250 pixels |
| Ray step size | 2 pixels |

LiDAR distances are normalized before being included
in the observation vector.

### Observation Space

The environment provides a continuous observation
vector containing ten normalized values.

- Nine virtual LiDAR distances
- One normalized vehicle speed

Observation shape: `(10,)`

Data type: `float32`

Value range: `[0, 1]`

### Action Space

The environment uses seven discrete actions.

| Action | Description |
|---:|---|
| 0 | Coast |
| 1 | Accelerate |
| 2 | Brake |
| 3 | Steer left |
| 4 | Steer right |
| 5 | Accelerate and steer left |
| 6 | Accelerate and steer right |

## Reward Engineering

The reward system combines dense and sparse rewards
to encourage safe forward movement, efficient driving,
checkpoint completion, and successful lap completion.

### Reward Architecture

```mermaid
flowchart TD
    A[Simulation State] --> B[Progress Tracker]
    A --> C[Driving Reward]
    A --> D[Penalty Reward]
    A --> E[Checkpoint Events]
    B --> F[Reward Calculator]
    C --> F
    D --> F
    E --> F
    G[Reward Configuration] --> F
    F --> H[Collision Override]
    H --> I[Final Reward]
    H --> J[Reward Breakdown]
```

### Reward Configuration

| Component | Weight or Value |
|---|---:|
| Progress reward | 0.20 |
| Speed reward | 0.05 |
| Checkpoint reward | +10.00 |
| Lap reward | +50.00 |
| Collision penalty | -30.00 |
| Wrong-direction weight | 0.30 |
| Safety penalty weight | 0.10 |
| Idle penalty | -0.05 |
| Time penalty | -0.005 |

Additional configuration:

- Idle grace period: 60 steps
- Idle speed threshold: 5 pixels/second
- Critical clearance: 30 pixels
- Safe clearance: 80 pixels

### Geometric Progress Tracking

Track progress is calculated by projecting the vehicle
position onto a closed reference path.

The progress tracker supports:

- Forward progress detection
- Wrong-direction detection
- Finish-line wraparound
- Normalized track progress
- Segment projection
- Physical displacement clipping

Progress clipping limits the reward contribution
to physically plausible movement distances.

### Driving Reward

Speed rewards depend on forward progress and
environmental clearance.

This design discourages agents from collecting speed
rewards without making meaningful forward progress.

### Penalty Engineering

The penalty module includes:

- Collision penalties
- Wrong-direction penalties
- Idle penalties
- Time penalties

A decaying idle counter reduces the advantage of
brief movements used to avoid inactivity penalties.

### Collision Override

When a collision occurs, other reward components
are overridden and the final step reward is set
to the configured collision penalty.

## Reward Validation

The reward engine was evaluated using controlled
behavior scenarios.

| Scenario | Sparse Baseline | Reward V1 | Reward V2 |
|---|---:|---:|---:|
| Idle vehicle | 0.00 | -2.55 | -2.55 |
| Forward movement | 0.00 | 11.2917 | 11.2917 |
| Wrong direction | 0.00 | -10.60 | -15.65 |
| Collision | -20.00 | -20.00 | -30.00 |
| Checkpoint passed | 10.00 | 10.1356 | 10.1356 |
| Lap completed | 60.00 | 60.1356 | 60.1356 |

Idle, forward, and wrong-direction scenarios use
100 simulation steps. Event-based scenarios use
a single controlled step.

## Reward Hacking Analysis

Several synthetic scenarios were evaluated to identify
unintended reward incentives.

| Experiment | Reward V1 | Reward V2 |
|---|---:|---:|
| Oscillation return | +4.0000 | -6.0000 |
| Idle exploitation advantage | 27.0902 | 0.1402 |
| Collision trade-off return | +9.4000 | -0.6000 |

### Results

- Tested oscillation behavior no longer produces
  a positive total reward.
- Idle exploitation advantage was reduced by
  approximately 99.48%.
- The tested collision trade-off produces a
  negative total return.
- Projection clipping reduced a sampled raw
  progress jump of 119.4975 pixels to 1 pixel.

These experiments validate specific controlled
scenarios and do not guarantee the elimination
of all possible reward hacking strategies.

## Random Agent Baseline

A random agent was evaluated across 20 episodes
using reproducible action-space seeds.

Base seed: 42

Maximum episode length: 3000 steps

| Metric | Reward V1 | Reward V2 |
|---|---:|---:|
| Mean reward | -9.0313 | -19.1038 |
| Reward standard deviation | 1.7691 | 1.7391 |
| Mean episode length | 776.65 | 776.65 |
| Mean speed | 35.4444 | 35.4444 |
| Collision rate | 100% | 100% |
| Lap completion rate | 0% | 0% |
| Mean checkpoints | 0 | 0 |

The reward difference reflects changes in reward
configuration rather than improved or degraded
physical driving behavior.

Reward V2 will serve as the initial evaluation
baseline for future PPO experiments.

### Evaluation Reports

- `reports/random_agent_v1.json`
- `reports/random_agent_baseline.json`

## Environment Rendering

Three rendering configurations are supported.

| Mode | Description |
|---|---|
| None | Headless simulation |
| human | Real-time Pygame visualization |
| rgb_array | RGB image output |

Headless simulation allows training without
real-time rendering delays.

## Performance Benchmark

Benchmark configuration: 10,000 environment steps.

| Metric | Version 0.4.0 | Version 0.5.0 |
|---|---:|---:|
| Total steps | 10,000 | 10,000 |
| Execution time | 4.23 s | 7.35 s |
| Steps per second | 2364.92 | 1360.50 |
| Real-time speed ratio | 39.42x | 22.67x |
| Estimated 1M steps | 7.05 min | 12.25 min |

The additional reward calculations introduce
computational overhead.

Performance optimization is planned for a future
development stage.

These measurements represent environment throughput,
not complete PPO training performance.

## Automated Testing

The project currently contains 211 passing tests.

| Test Module | Tests |
|---|---:|
| Vehicle physics | 19 |
| Track | 10 |
| Checkpoints | 13 |
| Virtual LiDAR | 18 |
| Observation pipeline | 12 |
| Gymnasium environment | 42 |
| Progress tracker | 18 |
| Driving reward | 22 |
| Penalty reward | 20 |
| Reward calculator | 33 |
| Reward hacking regression | 4 |
| Total | 211 |

Latest test execution:

```text
211 passed in 2.15s
```

The environment also successfully passes the
Gymnasium environment checker with render checking
disabled for the headless validation.

## Project Structure

```text
gamebrain-ai/
├── assets/
├── reports/
│   ├── random_agent_v1.json
│   └── random_agent_baseline.json
├── scripts/
│   ├── random_agent.py
│   ├── visual_agent.py
│   ├── benchmark_env.py
│   ├── analyze_baseline_reward.py
│   ├── analyze_progress.py
│   ├── analyze_driving_reward.py
│   ├── analyze_penalty_reward.py
│   ├── analyze_integrated_reward.py
│   ├── analyze_reward_hacking.py
│   ├── compare_reward_configs.py
│   └── evaluate_random_agent.py
├── src/
│   ├── environment/
│   │   ├── __init__.py
│   │   └── racing_env.py
│   ├── rewards/
│   │   ├── __init__.py
│   │   ├── reward_config.py
│   │   ├── driving_reward.py
│   │   ├── penalty_reward.py
│   │   └── reward_calculator.py
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── car.py
│   │   ├── track.py
│   │   ├── checkpoint.py
│   │   ├── lidar.py
│   │   ├── observation.py
│   │   └── progress.py
│   ├── config.py
│   └── main.py
├── tests/
├── .gitignore
├── requirements.txt
└── README.md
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

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the manual driving simulation:

```bash
python -m src.main
```

Controls:

- W: Accelerate
- S: Brake
- A: Steer left
- D: Steer right
- L: Toggle LiDAR visualization

Run the random agent:

```bash
python -m scripts.random_agent
```

Run visual agent simulation:

```bash
python -m scripts.visual_agent
```

Run the performance benchmark:

```bash
python -m scripts.benchmark_env
```

Analyze the integrated reward system:

```bash
python -m scripts.analyze_integrated_reward
```

Evaluate reward hacking scenarios:

```bash
python -m scripts.analyze_reward_hacking
```

Generate a random agent evaluation report:

```bash
python -m scripts.evaluate_random_agent
```

Run automated tests:

```bash
python -m pytest -q
```

## Development Roadmap

- [x] Task 001 - Project Setup and First Simulation
- [x] Task 002 - Racing Track and Vehicle Physics
- [x] Task 003 - Virtual LiDAR and Observation Pipeline
- [x] Task 004 - Gymnasium Reinforcement Learning Environment
- [x] Task 005 - Reward Engineering
- [ ] Task 006 - PPO Training
- [ ] Task 007 - Performance and Training Optimization
- [ ] Task 008 - Model Evaluation and Performance Analysis
- [ ] Task 009 - User Interface and Visualization
- [ ] Task 010 - Final Testing and Documentation

## Current Limitations

- Training has not yet started.
- The simulation currently uses a fixed racing track.
- The observation vector contains LiDAR and speed
  but does not explicitly include heading or checkpoint
  direction.
- Reward coefficients require validation during training.
- The idle exploitation advantage has been reduced
  but not completely eliminated.
- Reward regression tests cover specific scenarios.
- Environment throughput requires further optimization.
- Generalization to unseen tracks has not been evaluated.

## Author

**Büşra Seleş**

Computer Engineering

Interests: Artificial Intelligence, Machine Learning,
Reinforcement Learning, Robotics, Autonomous Systems
and Software Engineering.

GitHub: https://github.com/busraseles
