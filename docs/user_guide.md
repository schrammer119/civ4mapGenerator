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

Parameters are plain attributes on `MapConfig`, set in `__init__` and the `_initialize_*_parameters()` methods in `PlanetSim.py`. Edit a value, then generate a map to see the effect. Keep changes small and note balance changes in the commit message, per the standing directives. One map does not show resource balance.

### Plate tectonics and elevation

Set in `_initialize_elevation_parameters()`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `plate_count` | 15 | More plates give more, smaller continents. |
| `min_plate_density` | 0.8 | Minimum plate density (0 to 1). Denser plates become ocean floor. |
| `land_percent` | 0.38 | Target land fraction before the sea level adjustment. |
| `coast_percent` | 0.01 | Shallow water (coast) as a share of total water. |
| `growth_factor_min` / `growth_factor_range` | 0.3 / 0.4 | Chance a tile joins a growing continent: base value plus random range. |
| `roughness_min` / `roughness_range` | 0.1 / 0.3 | Edge roughness of continents. |
| `anisotropy_min` | 0.5 | Directional growth preference, which creates elongated shapes. |
| `boundary_factor` | 3.5 | Mountain and trench height at plate boundaries. |
| `boundary_age_factor` | 0.5 | How much plate boundaries erode over time. Higher means more erosion. |
| `hotspot_count` | 15 | Number of volcanic hotspots (island chains). |
| `hotspot_period` | 5 | Distance between volcanic islands in a hotspot chain. |
| `hotspot_factor` | 0.3 | Height and intensity of hotspot eruptions. |
| `perlin_noise_factor` | 0.2 | Small-scale elevation variety. |
| `max_elev` | 4500.0 | Maximum elevation in metres. |

### Climate and ocean

Set in `_initialize_climate_parameters()`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `minimum_temp` / `maximum_temp` | -32.0 / 35.0 | Base temperature at the poles and equator (Celsius). |
| `temp_lapse` | 0.0065 | Temperature drop per metre of elevation. |
| `climate_smoothing` | 3 | Smoothing radius for temperature and moisture maps. |
| `thermal_gradient_factor` | 1.4 | Strength of ocean currents driven by temperature differences. |
| `coriolis_strength` | 150 | Strength of the Coriolis effect, which forms ocean gyres. |
| `max_plume_distance` | 30 | How far a warm or cold water plume travels from its source. |
| `maritime_strength` | 0.9 | Ocean temperature influence on coastal land (0 to 1). |
| `maritime_influence_distance` | 5 | Tiles inland that ocean temperatures reach. |
| `distance_decay` | 0.6 | Maritime effect multiplier per tile inland beyond the coast (coastal land gets the full effect). |
| `qg_hadley_strength` | 2e11 | Tropical heating strength in the wind model. |

### Rainfall

Set in `_initialize_climate_parameters()`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `rainfall_convective_base_percentile` / `rainfall_convective_max_percentile` | 0.05 / 0.2 | Temperature percentiles where convective rain starts and peaks. |
| `rainfall_orographic_factor` | 0.0001 | Rain multiplier for rising terrain (mountains). |
| `rain_peak_orographic_factor` / `rain_hill_orographic_factor` | 2.0 / 1.3 | Extra orographic rain on peaks and hills. |
| `rainfall_frontal_factor` | 0.2 | Frontal (cyclonic) rain multiplier. |
| `rainfall_max_transport_distance` | 1000 | Maximum moisture transport distance, in tiles. |

### Rivers and lakes

Set in `_initialize_climate_parameters()`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `river_target_count_standard` | 30 | Target number of major rivers on a standard map. |
| `river_min_basin_size` | 8 | Smallest basin that can produce a river. |
| `river_glacial_category_weight` | 0.3 | Fraction of rivers given to glacial-fed systems, allocated first. |
| `river_glacial_temperature_percentile` | 0.3 | Land colder than this temperature percentile counts toward a glacial-fed basin. |
| `river_flow_perturbation` | 50.0 | Penalty for straight-line flow. Higher values give more winding rivers. |
| `lake_target_count` | 9 | Target number of lakes on a standard map. |
| `lake_max_growth_size` | 9 | Maximum tiles per lake (game constraint). |

### Pangaea breaker

Set in `MapConfig.__init__`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `pangaea_minimum_share_percent` | 31 | Smallest piece a Pangaea split may leave, as a percent of the largest continent. |
| `pangaea_rift_chance` | 0.6 | Probability that the rift step runs when breaking a Pangaea. |

### Resources and custom options

| Parameter | Default | Effect |
| --- | --- | --- |
| `resource_decay_radius` / `resource_decay_strength` | 20 / 1.0 | How strongly nearby resources suppress new placements. |
| `resource_abundance_multipliers` | (0.5, 1.0, 1.5) | Quantity scale for each abundance option. Set in `_initialize_custom_options()`. |

### Starting plots

Set in `_initialize_starting_parameters()`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `starting_min_distance` | 10.0 | Minimum distance between starting plots. |
| `starting_river_weight` | 8.0 | Score for a river on the start plot. |
| `starting_coast_weight` | 5.0 | Score for a coastal start. |
| `starting_hill_weight` | 4.0 | Score for a hill start. |
| `starting_freshwater_weight` | 3.0 | Score for a fresh-water start plot. |
| `starting_strategic_bonus_weights` | dict | Score for strategic resources in the start area (horse, metals, and so on). |
| `starting_civilization_biases` | per civ | Latitude, terrain, bonus, coast, peak, and island preferences for each civilization. Applied only with civilization-aware starts. |

## Modding Notes

Most content is defined as data in dictionaries with a documented schema, so you can add entries without changing generation code. Each schema is written as a docstring in the method that owns it.

| To add or change | Where in `PlanetSim.py` | Schema location |
| --- | --- | --- |
| Biome (climate zone, base terrain, primary feature) | `TerrainMap._generate_biome_definitions()`, `self.biome_definitions` | Docstring in that method |
| Primary feature rules per biome | `biome_definitions[...]["feature"]` | Same docstring |
| Secondary features (flood plains, oasis, etc.) | `FeatureMap._generate_secondary_features()`, `self.secondary_features` | Docstring in that method |
| Bonus resource placement | `ResourceMap._generate_resource_definitions()`, `self.resource_definitions` | Docstring in that method |
| Game options | `CUSTOM_MAP_OPTIONS` at the top of the file | Read in `MapConfig._initialize_custom_options()` |
| Climate gamma values | `CLIMATE_GAMMAS` at the top of the file | Read in `MapConfig._initialize_climate_parameters()` |

### Adding a biome

1. Add an entry to `biome_definitions` with `terrain`, `feature`, `temp_range`, `precip_range`, `base_weight`, and `scoring_factors`.
2. Use `temp_range` and `precip_range` as percentile ranges (0.0 to 1.0). Biomes are picked from these ranges, weighted by `base_weight` and adjusted by `scoring_factors`.
3. Check the biome in a generated map before tuning weights.

### Adding a terrain or feature

- The terrain and feature must already exist in the game XML (`TerrainInfos`, `FeatureInfos`). The script loads them through `MapConfig._load_terrain_constraints()` and `_load_feature_constraints()`, and [examples](../examples/) shows the expected entries.
- Reference the type by its XML name, such as `"TERRAIN_TUNDRA"` or `"FEATURE_FLOOD_PLAINS"`.
- Engine rules such as no coast or no river are read from XML automatically. Only procedural rules belong in the script.

### Adding a bonus resource

- Put overrides under `xml_overrides` to change XML values (for example `iMinLatitude`), and use `placement_rules` for script-side preferences such as `biome_filter` or `riverside`.
- Bonus resources are read from `BonusInfos` XML. Only add a bonus to `resource_definitions` if you want the script to handle it.

### Rules for editing the script

- Keep the Civ IV callbacks (`generatePlotTypes()`, `generateTerrainTypes()`, `addRivers()`, `addFeatures()`, `addBonuses()`, `assignStartingPlots()`) with their names and signatures.
- The shipped script must parse as Python 2.4. Avoid conditional expressions (`a if c else b`) and `with` blocks.
- Run `pixi run preflight` before sharing a modified script. It includes the Python 2.4 syntax check.

## Further Reading

- [Vanilla deviations](vanilla_deviations.md): where PlanetSim differs from the engine's resource placement.
