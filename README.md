# GameBrain AI

Reinforcement Learning Based Autonomous Racing Simulation.

GameBrain AI is a Python-based autonomous racing
simulation designed to train intelligent agents
using reinforcement learning.

## Project Objectives

- Build a modular 2D racing environment.
- Implement vehicle physics.
- Develop virtual LiDAR sensors.
- Design a Gymnasium-compatible RL environment.
- Train autonomous racing agents using PPO.
- Evaluate and visualize agent performance.

## Technologies

- Python 3.11
- Pygame
- NumPy
- Pytest
- Git and GitHub

## Current Features

- 2D racing track
- Keyboard-based vehicle control
- Acceleration and braking
- Friction simulation
- Speed-dependent steering
- Delta time-based movement
- Pixel mask collision detection
- Automatic vehicle reset
- Directional checkpoint detection
- Lap counting
- Real-time HUD

## Project Structure

    gamebrain-ai/
    ├── assets/
    ├── src/
    │   ├── config.py
    │   ├── main.py
    │   └── simulation/
    │       ├── car.py
    │       ├── track.py
    │       └── checkpoint.py
    ├── tests/
    │   ├── test_car.py
    │   ├── test_track.py
    │   └── test_checkpoint.py
    ├── requirements.txt
    └── README.md

## Installation

    git clone https://github.com/busraseles/gamebrain-ai.git
    cd gamebrain-ai
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Run Simulation

    python -m src.main

## Controls

| Key | Action |
| --- | --- |
| W | Accelerate |
| S | Brake |
| A | Steer left |
| D | Steer right |

## Testing

    python -m pytest -v

Test suite:

- Vehicle physics: 19 tests
- Track and collision detection: 10 tests
- Checkpoint and lap management: 13 tests

Total: 42 tests.

## Development Roadmap

- [x] Task 001 - Project Initialization
- [x] Task 002 - Racing Track and Vehicle Physics
- [ ] Task 003 - Virtual LiDAR and Ray Casting
- [ ] Task 004 - Gymnasium RL Environment
- [ ] Task 005 - Reward Engineering
- [ ] Task 006 - PPO Agent Training
- [ ] Task 007 - Model Optimization
- [ ] Task 008 - Performance Analysis
- [ ] Task 009 - User Interface
- [ ] Task 010 - Final Testing and Documentation

## Author

Busra Seles
