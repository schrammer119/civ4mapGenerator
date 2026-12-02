# PlanetSim - Civilization IV Map Generator

A sophisticated map generator for Civilization IV that uses plate tectonics and climate models to create natural, organic, earth-like maps.

## Overview

PlanetSim generates realistic world maps by simulating geological and climatic processes:

- **Plate Tectonics**: Realistic continental drift and mountain formation
- **Climate Modeling**: Multi-scale atmospheric circulation and ocean currents
- **Natural River Systems**: D4 flow networks with realistic drainage patterns
- **Realistic Biomes**: 13 climate-driven biomes with appropriate terrain and vegetation
- **Resource Placement**: Distributed according to XML constraints and terrain types
- **Civilization-Aware Starts**: Start plots scored by river, coast, resource access, and civilization preferences

## Installation

1. Copy `PlanetSim.py` to your Civilization IV map scripts directory:
   - Windows: `Documents/My Games/Beyond the Sword/PublicMaps/`
   - Or your mod's `Assets/Python/EntryPoints/` folder if you are using a modded setup

2. Launch Civilization IV and select "PlanetSim" from the map script dropdown when creating a new game

## Documentation

- [User guide](docs/user_guide.md): game options, tuning parameters, and modding notes
- [Vanilla deviations](docs/vanilla_deviations.md): where generation differs from the engine's resource placement

## Status

Version 1.0.0, the first release. The script targets Python 2.4 (Civilization IV's runtime). Python 2.7 is the only runtime tested; 2.4 compatibility is checked statically.

## Features

### Generation Systems

- **Plate Tectonics Simulation** - 15 organic tectonic plates with realistic interactions
  - Continental growth, subduction zones, transform faults
  - Hotspot volcanism with plate motion effects
- **Climate Modeling** - Multi-scale atmospheric and oceanic systems
  - Solar radiation-based temperature calculation
  - Ocean current simulation with thermal transport
  - Quasi-geostrophic atmospheric circulation
  - Multi-component precipitation (convective, orographic, frontal)
- **Hydrology** - Realistic river and lake systems
  - D4 flow networks from elevation data
  - Strategic river allocation by drainage category
  - Climate-driven lake formation
- **Terrain Generation** - Climate-appropriate biome assignment
  - 13 terrestrial biomes (polar desert, taiga, tundra, etc.)
  - Biome-appropriate terrain and features
  - Resource distribution rules

- **Resource System** - Bonus resources loaded from the game XML, with script-side placement definitions for 32 types
  - Strategic resources (iron, copper, horse)
  - Food resources (wheat, corn, fish, etc.)
  - Luxury resources (gold, gems, spices, etc.)
  - Constraint-based placement respecting compatibility rules

## Performance

- **Generation Time**: Varies with map size and settings; not benchmarked for this release
- **Memory Efficient**: Flat array storage with coordinate conversion utilities
- **Optimized Algorithms**: Caching, pre-calculated utilities, efficient solvers

## Development

### Requirements

- Pixi

### Setup

Install the default development environment:

```bash
pixi install --frozen --all
```

Pixi manages the Python environments, dependencies, and project tasks. The optional `runtime` environment provides Python 2.7, the only runtime the script is tested against.

### Tasks

Run `pixi run preflight` before committing. Task definitions are in [pixi.toml](pixi.toml). The check procedure is in the [verify-source-changes skill](.agents/skills/verify-source-changes/SKILL.md).

### Branch names and commit messages

The branch naming rules and commit message templates are defined in the [commit skill](.agents/skills/commit/SKILL.md). That file is the single source for them.
