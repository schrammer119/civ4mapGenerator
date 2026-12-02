# PlanetSim User Guide

PlanetSim generates Civilization IV maps from simulated plate tectonics, climate, rivers, and biomes. Ship only `PlanetSim.py`.

## Game Options

| Option | Choices | Effect |
| --- | --- | --- |
| Pangaea breaker | Off, On | Splits an oversized single continent into separate landmasses. |
| Resource abundance | Sparse, Standard, Abundant | Scales resource quantity by 0.5x, 1.0x, or 1.5x. |
| Starting locations | Standard, Civilization-aware | Chooses starts by civ preferences (latitude, terrain, bonuses). |
| World wrap | Flat, Cylinder, Toroid | Sets which map edges wrap. |
| Starting world | Anywhere, Old world only | Keeps civilizations out of the new world when two landmasses exist. |

The game's Climate and Sea Level settings also shape the output. Climate sets temperature and rainfall gamma values (`CLIMATE_GAMMAS`), and Sea Level shifts the land target.

## Tuning Parameters

Parameters are plain attributes set in `MapConfig` `_initialize_*_parameters()` methods in `PlanetSim.py`. Edit a value, then regenerate a map to see the effect. Keep changes small and note any balance changes in the commit message, per the standing directives.

| Parameter | Default | Effect |
| --- | --- | --- |
| `plate_count` | 15 | More plates give more, smaller continents. |
| `land_percent` | 0.38 | Target land fraction before the sea level adjustment. |
| `hotspot_count` | 15 | Number of volcanic hotspots (island chains). |
| `boundary_factor` | 3.5 | Mountain and trench height at plate boundaries. |
| `max_elev` | 4500.0 | Maximum elevation in metres. |
| `perlin_noise_factor` | 0.2 | Small-scale elevation variety. |
| `minimum_temp` / `maximum_temp` | -32.0 / 35.0 | Base temperature at the poles and equator (Celsius). |
| `temp_lapse` | 0.0065 | Temperature drop per metre of elevation. |
| `pangaea_minimum_share_percent` | 31 | Smallest piece a Pangaea split may leave, as a percent of the largest continent. |
| `pangaea_rift_chance` | 0.6 | Probability that the rift step runs when breaking a Pangaea. |
| `resource_decay_radius` / `resource_decay_strength` | 20 / 1.0 | How strongly nearby resources suppress new placements. |
| `resource_abundance_multipliers` | (0.5, 1.0, 1.5) | Quantity scale for each abundance option. |
| `starting_min_distance` | 10.0 | Minimum distance between starting plots. |
| `starting_civilization_biases` | per civ | Latitude, terrain, bonus, and coast preferences for each civilization. |

## Modding Notes

- Use `CLIMATE_GAMMAS` and `CUSTOM_MAP_OPTIONS` at the top of `PlanetSim.py` for mod-level changes.
- Civ IV callbacks (`generatePlotTypes()`, `generateTerrainTypes()`, `addRivers()`, `addFeatures()`, `addBonuses()`, `assignStartingPlots()`) must keep their names and signatures.
- Resource rules come from the XML constraint files. Compare against [examples](../examples/) for the expected format.
- The shipped script targets Python 2.4 syntax. Keep edits compatible with it.
- Run `pixi run preflight` before sharing a modified script.

## Further Reading

- [Vanilla deviations](vanilla_deviations.md): where PlanetSim differs from the engine's resource placement.
- [Finish line TODO](FINISH_LINE_TODO.md): open work and manual in-game tests.
