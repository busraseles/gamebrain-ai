# GameBrain AI

Reinforcement Learning Based Autonomous Racing Simulation

GameBrain AI is a Python-based autonomous racing
simulation designed to develop an intelligent agent
capable of learning how to navigate a racing track
using reinforcement learning.

## Project Objectives

- Develop a 2D racing simulation from scratch.
- Implement vehicle physics and collision detection.
- Simulate environmental perception using virtual LiDAR.
- Build a standardized observation pipeline.
- Train an autonomous racing agent using PPO.
- Evaluate and optimize agent performance.

## Current Features

### Racing Simulation

- 2D racing track
- Vehicle acceleration and braking
- Speed-dependent steering
- Frame-rate-independent movement
- Pixel-mask collision detection
- Checkpoint and lap tracking

### Virtual LiDAR

- Nine configurable sensor rays
- 180-degree field of view
- 250-pixel maximum detection range
- Ray casting using collision masks
- Real-time distance measurements
- Obstacle hit detection
- Live sensor visualization
- Interactive sensor HUD
- Toggle visualization using the L key

### Observation Pipeline

- Dedicated ObservationBuilder component
- Nine normalized LiDAR distances
- Normalized vehicle speed
- Ten-dimensional observation vector
- Float32 NumPy representation
- Bounded values between 0 and 1

## System Architecture

    Vehicle Physics
          |
          v
    Track and Collision System
          |
          v
    Virtual LiDAR
          |
          v
    Observation Builder
          |
          v
    RL Environment (Planned)
          |
          v
    PPO Agent (Planned)

## Technology Stack

- Python 3.11
- Pygame
- NumPy
- Pytest
- Git and GitHub

Planned technologies:

- Gymnasium
- Stable-Baselines3
- PyTorch

## Project Structure

    gamebrain-ai/
    |-- assets/
    |-- src/
    |   |-- __init__.py
    |   |-- config.py
    |   |-- main.py
    |   |-- simulation/
    |       |-- __init__.py
    |       |-- car.py
    |       |-- track.py
    |       |-- checkpoint.py
    |       |-- lidar.py
    |       |-- observation.py
    |-- tests/
    |   |-- test_car.py
    |   |-- test_track.py
    |   |-- test_checkpoint.py
    |   |-- test_lidar.py
    |   |-- test_observation.py
    |-- requirements.txt
    |-- .gitignore
    |-- README.md

## Installation

    git clone https://github.com/busraseles/gamebrain-ai.git

    cd gamebrain-ai

    python -m venv .venv

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

## Run the Simulation

    python -m src.main

## Controls

| Key | Action |
| --- | --- |
| W | Accelerate |
| S | Brake |
| A | Steer left |
| D | Steer right |
| L | Toggle LiDAR visualization |

## Observation Space

The observation vector contains ten features:

- Index 0-8: Normalized LiDAR distances
- Index 9: Normalized vehicle speed

Properties:

- Shape: (10,)
- Data type: float32
- Value range: [0, 1]

## Automated Testing

| Component | Tests |
| --- | ---: |
| Vehicle Physics | 19 |
| Track and Collision | 10 |
| Checkpoint System | 13 |
| LiDAR Sensor | 18 |
| Observation Builder | 12 |
| Total | 72 |

Run all tests:

    python -m pytest -v

## Development Roadmap

- [x] Task 001 - Project Setup
- [x] Task 002 - Racing Track and Vehicle Physics
- [x] Task 003 - Virtual LiDAR and Observation Pipeline
- [ ] Task 004 - Gymnasium RL Environment
- [ ] Task 005 - Reward Engineering
- [ ] Task 006 - PPO Training
- [ ] Task 007 - Model Optimization
- [ ] Task 008 - Performance Analysis
- [ ] Task 009 - User Interface
- [ ] Task 010 - Final Testing and Documentation

## Project Status

Under active development.

The simulation and perception systems are implemented.
The reinforcement learning environment and autonomous
agent training are planned for the next development stages.
