# pylint: disable=invalid-name  # fake Civ IV engine API mirrors game core names
import argparse
import math
import os
import sys
import numpy as np
from math import copysign

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

if "--headless" in sys.argv or (
    "--show" not in sys.argv and not os.environ.get("DISPLAY")
):
    mpl.use("Agg")
else:
    mpl.use("TkAgg")

if sys.version_info[0] >= 3:
    # Python 3: xrange doesn't exist, so we alias it to range
    xrange = range

# PlanetSim.py and the CvPythonExtensions/CvUtil mocks live at repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO_ROOT)

from PlanetSim import *
import CvPythonExtensions
import PlanetSim

# Game settings to test. Edit these and rerun. Choices must match PlanetSim.CUSTOM_MAP_OPTIONS.
CLIMATE = "CLIMATE_TEMPERATE"
CLIMATE_NAMES = (
    "CLIMATE_TEMPERATE",
    "CLIMATE_TROPICAL",
    "CLIMATE_ARID",
    "CLIMATE_ROCKY",
    "CLIMATE_COLD",
)
CUSTOM_OPTION_SELECTIONS = {
    "Pangaea breaker:": "On",
    "Resource abundance:": "Standard",
    "Starting locations:": "Civilization-aware",
    "World wrap:": "Cylinder",
    "Starting world:": "Anywhere",
}

# Grid sizes and sea level changes are unverified; check against the game XML.
MAP_SIZE = "Huge"
MAP_SIZES = {
    "Duel": (40, 24),
    "Tiny": (60, 36),
    "Small": (80, 52),
    "Standard": (100, 64),
    "Large": (128, 80),
    "Huge": (160, 100),
}
SEA_LEVEL = "Medium"
SEA_LEVELS = (
    ("Low", -8),
    ("Medium", 0),
    ("High", 6),
)

if CLIMATE not in CLIMATE_NAMES:
    raise ValueError("Unknown climate setting: %s" % CLIMATE)
if MAP_SIZE not in MAP_SIZES:
    raise ValueError("Unknown map size: %s" % MAP_SIZE)
SEA_LEVEL_NAMES = [name for name, _change in SEA_LEVELS]
if SEA_LEVEL not in SEA_LEVEL_NAMES:
    raise ValueError("Unknown sea level: %s" % SEA_LEVEL)

CyMap.custom_map_options = tuple(
    choices.index(CUSTOM_OPTION_SELECTIONS[label])
    for label, choices, _default in PlanetSim.CUSTOM_MAP_OPTIONS
)

_mock_get_info_type_for_string = CyGlobalContext.getInfoTypeForString


def _get_info_type_for_string(self, info_string):
    if info_string in CLIMATE_NAMES:
        return CLIMATE_NAMES.index(info_string)
    return _mock_get_info_type_for_string(self, info_string)


def _get_climate(self):
    return CLIMATE_NAMES.index(CLIMATE)


def _get_grid_width(self):
    return MAP_SIZES[MAP_SIZE][0]


def _get_grid_height(self):
    return MAP_SIZES[MAP_SIZE][1]


def _get_sea_level(self):
    return SEA_LEVEL_NAMES.index(SEA_LEVEL)


class _SeaLevelInfo(object):
    def __init__(self, change):
        self.change = change

    def getSeaLevelChange(self):
        return self.change


def _get_sea_level_info(self, sea_level):
    return _SeaLevelInfo(SEA_LEVELS[sea_level][1])


def _is_wrap_x(self):
    return PlanetSim.getWrapX()


def _is_wrap_y(self):
    return PlanetSim.getWrapY()


CyGlobalContext.getInfoTypeForString = _get_info_type_for_string
CyMap.getClimate = _get_climate
CyMap.getGridWidth = _get_grid_width
CyMap.getGridHeight = _get_grid_height
CyMap.getSeaLevel = _get_sea_level
CyGlobalContext.getSeaLevelInfo = _get_sea_level_info
CyMap.isWrapX = _is_wrap_x
CyMap.isWrapY = _is_wrap_y

parser = argparse.ArgumentParser(
    description="Run the PlanetSim pipeline and optionally display matplotlib diagnostics."
)
parser.add_argument(
    "--show",
    action="store_true",
    help="Open the visualization windows for interactive debugging.",
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Run generation checks without creating or displaying plots.",
)
parser.add_argument(
    "--mod",
    choices=("comt", "vanilla"),
    default="comt",
    help="XML set to load: comt (examples/comt, has marsh and islands) or vanilla.",
)
ARGS = parser.parse_args()
CvPythonExtensions.XML_SUBDIR = "comt" if ARGS.mod == "comt" else ""


def run_starting_plot_smoke_check(game_context, map_config, elevation_map, terrain_map):
    class SmokeArea(object):
        def __init__(self, size):
            self.size = size

        def getNumTiles(self):
            return self.size

    class SmokePlot(object):
        def __init__(self, tile_index, area):
            self.tile_index = tile_index
            self.plot_type = elevation_map.plot_types[tile_index]
            self.terrain_id = terrain_map.terrain_map[tile_index]
            self.feature_id = terrain_map.features.feature_map[tile_index]
            self.bonus_id = terrain_map.resources.resource_map[tile_index]
            self._area = area
            self.yields = []
            terrain_info = game_context.getTerrainInfo(self.terrain_id)
            feature_info = (
                game_context.getFeatureInfo(self.feature_id)
                if self.feature_id >= 0
                else None
            )
            bonus_info = (
                game_context.getBonusInfo(self.bonus_id) if self.bonus_id >= 0 else None
            )
            for yield_type in range(3):
                value = terrain_info.getYield(yield_type)
                if feature_info is not None:
                    value += feature_info.getYieldChange(yield_type)
                if bonus_info is not None:
                    value += bonus_info.getYieldChange(yield_type)
                self.yields.append(value)

        def getPlotType(self):
            return self.plot_type

        def isWater(self):
            return self.plot_type == PlotTypes.PLOT_OCEAN

        def isPeak(self):
            return self.plot_type == PlotTypes.PLOT_PEAK

        def isHills(self):
            return self.plot_type == PlotTypes.PLOT_HILLS

        def isRiver(self):
            return map_config.is_adjacent_to_river(self.tile_index)

        def isFreshWater(self):
            return self.isRiver()

        def isRiverSide(self):
            return self.isRiver()

        def isLake(self):
            return False

        def getBonusType(self, team_id=-1):
            return self.bonus_id

        def calculateBestNatureYield(self, yield_type, team_id=-1):
            return self.yields[yield_type]

        def area(self):
            return self._area

    class SmokeMap(object):
        def __init__(self, plots):
            self.plots = plots

        def plotByIndex(self, tile_index):
            return self.plots[tile_index]

    class SmokeTeam(object):
        def isHasTech(self, tech_id):
            return False

    class SmokePlayer(object):
        def __init__(self, player_id):
            self.player_id = player_id
            self.starting_plot = None

        def isAlive(self):
            return True

        def isHuman(self):
            return self.player_id == 0

        def getCivilizationType(self):
            return -1

        def getTeam(self):
            return self.player_id

        def setStartingPlot(self, plot, _update_starting_plot):
            self.starting_plot = plot
            assignment_order.append(self.player_id)

    class SmokeContext(object):
        def __init__(self, base_gc, players):
            self.base_gc = base_gc
            self.players = players

        def __getattr__(self, name):
            return getattr(self.base_gc, name)

        def getMAX_CIV_PLAYERS(self):
            return len(self.players)

        def getPlayer(self, player_id):
            return self.players[player_id]

        def getTeam(self, team_id):
            return SmokeTeam()

    land_area = SmokeArea(
        sum(
            1
            for plot_type in elevation_map.plot_types
            if plot_type != PlotTypes.PLOT_OCEAN
        )
    )
    plots = [SmokePlot(i, land_area) for i in range(map_config.num_plots)]
    smoke_map = SmokeMap(plots)
    players = [SmokePlayer(i) for i in range(4)]
    assignment_order = []
    context = SmokeContext(game_context, players)
    previous_globals = (
        PlanetSim.game_context,
        PlanetSim.map_ctx,
        PlanetSim.map_config,
        PlanetSim.elevation_map,
        PlanetSim.terrain_map,
    )
    try:
        PlanetSim.game_context = context
        PlanetSim.map_ctx = smoke_map
        PlanetSim.map_config = map_config
        PlanetSim.elevation_map = elevation_map
        PlanetSim.terrain_map = terrain_map
        PlanetSim.assignStartingPlots()
    finally:
        (
            PlanetSim.game_context,
            PlanetSim.map_ctx,
            PlanetSim.map_config,
            PlanetSim.elevation_map,
            PlanetSim.terrain_map,
        ) = previous_globals

    starts = [player.starting_plot for player in players]
    if any(plot is None or plot.isWater() or plot.isPeak() for plot in starts):
        return False, "all players receive a land start"
    if len(set(id(plot) for plot in starts)) != len(starts):
        return False, "starting plots are unique"
    start_indices = [plots.index(plot) for plot in starts]
    distances = []
    for index, first in enumerate(start_indices):
        for second in start_indices[index + 1 :]:
            first_x, first_y = map_config.get_coords_from_index(first)
            second_x, second_y = map_config.get_coords_from_index(second)
            dx, dy = map_config.get_wrapped_distance(
                first_x, first_y, second_x, second_y
            )
            distances.append(math.sqrt(dx * dx + dy * dy))
    if distances and min(distances) < 10.0:
        return False, "starting plots meet the minimum separation"
    if not assignment_order or assignment_order[0] != 0:
        return False, "human player is assigned first"
    return True, "start plots assigned with unique, separated land starts"


# seed = 5682890687421585954
seed = random.randrange(sys.maxsize)
random.seed(seed)
print(f"Using random seed {seed}")
print(
    f"Game settings: climate={CLIMATE}, sea level={SEA_LEVEL}, map size={MAP_SIZE}, "
    f"options={CyMap.custom_map_options}"
)

# dark plots
plt.style.use("dark_background")  # This sets up a good dark theme baseline
mpl.rcParams["text.color"] = "white"
mpl.rcParams["axes.labelcolor"] = "white"
mpl.rcParams["xtick.color"] = "white"
mpl.rcParams["ytick.color"] = "white"
mpl.rcParams["axes.edgecolor"] = "white"
mpl.rcParams["figure.facecolor"] = "#2E2E2E"
mpl.rcParams["axes.facecolor"] = "#2E2E2E"

game_context = CyGlobalContext()
map_ctx = game_context.getMap()

# Initialize shared MapConfig instance
map_config = MapConfig(game_context, map_ctx)

# Initialize the elevation map with shared constants
elevation_map = ElevationMap(map_config)
elevation_map.generate_elevation_map()

# Initialize climate map with shared constants and elevation data
climate_map = ClimateMap(map_config, elevation_map)
climate_map.generate_climate_map()

terrain_map = TerrainMap(game_context, map_config, elevation_map, climate_map)
terrain_map.generate_terrain()
terrain_map.resources.place_resources()

print("Map generation completed successfully!")
print("Map size: %d x %d" % (map_config.num_plots_x, map_config.num_plots_y))
print("Total plots: %d" % map_config.num_plots)
print("Number of plates: %d" % elevation_map.map_config.plate_count)
print("Sea level threshold: %.3f" % elevation_map.sea_level_threshold)
print("Hill height threshold: %.3f" % elevation_map.hill_height)
print("Peak height threshold: %.3f" % elevation_map.peak_height)

# Count plot types
ocean_count = sum(1 for p in elevation_map.plot_types if p == PlotTypes.PLOT_OCEAN)
land_count = sum(1 for p in elevation_map.plot_types if p == PlotTypes.PLOT_LAND)
hills_count = sum(1 for p in elevation_map.plot_types if p == PlotTypes.PLOT_HILLS)
peaks_count = sum(1 for p in elevation_map.plot_types if p == PlotTypes.PLOT_PEAK)

generation_checks = [
    (
        "map dimensions are positive",
        map_config.num_plots_x > 0 and map_config.num_plots_y > 0,
    ),
    (
        "dimensions match total plots",
        map_config.num_plots_x * map_config.num_plots_y == map_config.num_plots,
    ),
    (
        "plot types cover every map tile",
        len(elevation_map.plot_types) == map_config.num_plots,
    ),
    (
        "recognized plot types cover the map",
        ocean_count + land_count + hills_count + peaks_count == map_config.num_plots,
    ),
    (
        "land and ocean are both present",
        ocean_count > 0 and land_count + hills_count + peaks_count > 0,
    ),
    (
        "terrain covers every map tile",
        len(terrain_map.terrain_map) == map_config.num_plots,
    ),
    (
        "features cover every map tile",
        len(terrain_map.features.feature_map) == map_config.num_plots,
    ),
    (
        "resources cover every map tile",
        len(terrain_map.resources.resource_map) == map_config.num_plots,
    ),
]

failed_checks = []
starting_plot_passed, starting_plot_message = run_starting_plot_smoke_check(
    game_context, map_config, elevation_map, terrain_map
)
generation_checks.append((starting_plot_message, starting_plot_passed))
print("\nGeneration checks:")
for check_name, passed in generation_checks:
    print("%s %s" % ("PASS" if passed else "FAIL", check_name))
    if not passed:
        failed_checks.append(check_name)

if failed_checks:
    raise SystemExit("Generation checks failed: %s" % ", ".join(failed_checks))

print("\nPlot type distribution:")
print(
    "Ocean: %d (%.1f%%)"
    % (ocean_count, ocean_count / float(map_config.num_plots) * 100)
)
print(
    "Land: %d (%.1f%%)" % (land_count, land_count / float(map_config.num_plots) * 100)
)
print(
    "Hills: %d (%.1f%%)"
    % (hills_count, hills_count / float(map_config.num_plots) * 100)
)
print(
    "Peaks: %d (%.1f%%)"
    % (peaks_count, peaks_count / float(map_config.num_plots) * 100)
)


# === RESOURCE PLACEMENT STATISTICS ===
print("\n=== RESOURCE PLACEMENT STATISTICS ===")

# Count resources by type if resource_map exists
if hasattr(terrain_map, "resources") and terrain_map.resources.resource_map is not None:
    resource_counts = {}
    for resource_id in terrain_map.resources.resource_map:
        if resource_id and resource_id > 0:  # Skip NO_BONUS (0)
            resource_counts[resource_id] = resource_counts.get(resource_id, 0) + 1

    if resource_counts:
        bonus_name_by_id = dict(game_context.bonus_types.items())

        total_resources = sum(resource_counts.values())
        total_violations = 0
        print("Total resources placed: %d" % total_resources)
        print("\nResource distribution by type:")
        print(
            "ID    Name                       Target  Actual  %s of Total  Violations"
            % "%"
        )
        print("-" * 76)

        for res_id in sorted(resource_counts.keys()):
            count = resource_counts[res_id]
            pct = (100.0 * count) / total_resources
            bonus_name = bonus_name_by_id.get(res_id, "UNKNOWN_%d" % res_id)
            target = getattr(terrain_map.resources, "resource_targets", {}).get(
                bonus_name, 0
            )
            bonus_def = dict(terrain_map.resource_definitions.get(bonus_name, {}))
            bonus_def.setdefault("base_resource", bonus_name)
            bonus_def.setdefault(
                "xml_constraints", terrain_map.bonus_constraints.get(res_id, {})
            )
            failures = 0
            for tile_index, placed_id in enumerate(terrain_map.resources.resource_map):
                if placed_id == res_id:
                    if not terrain_map.resources._can_have_bonus(tile_index, bonus_def):
                        failures += 1
            total_violations += failures
            print(
                "%-3d   %-25s   %5d   %5d   %9.1f%%   %10d"
                % (res_id, bonus_name, target, count, pct, failures)
            )
        print("Total resource violations: %d" % total_violations)
    else:
        print("No resources placed on map")
else:
    print("Resource map not available - resource placement may not have run")


# Print summary statistics with target analysis
print("\n=== BIOME TARGET ANALYSIS ===")
print(
    "Using TerrainMap's %dx%d biome grid (%.1f%% resolution)"
    % (
        terrain_map.biome_grid_size,
        terrain_map.biome_grid_size,
        100.0 / (terrain_map.biome_grid_size - 1),
    )
)
print("Biome Name               Actual    Target    Status")
print("-" * 55)

# RFC 8-category land shares split across biomes (category totals match RFC)
biome_targets = {
    "hot_desert": 6.0,  # RFC desert 18.0 split evenly three ways
    "dry_desert": 6.0,  # RFC desert split
    "desert_scrub": 6.0,  # RFC desert split
    "tropical_jungle": 8.6,  # RFC grassland_forest
    "temperate_forest": 7.7,  # RFC grassland_forest
    "taiga": 4.6,  # RFC tundra_forest
    "tundra": 5.6,  # RFC tundra
    "savanna": 12.2,  # RFC plains
    "steppe": 7.1,  # RFC plains
    "temperate_grassland": 12.1,  # RFC grassland 15.5 minus marsh
    "marsh": 3.4,  # RFC marsh (lumped into grassland by RFC)
    "mediterranean": 1.5,  # RFC plains_forest
    "coastal_rainforest": 4.5,  # RFC grassland_forest
    "woodland_savanna": 2.2,  # RFC plains_forest
    "dry_conifer_forest": 3.7,  # RFC plains_forest
    "polar_desert": 8.8,  # RFC snow
}
# Total: 100.0%

# Get land tiles only (not ocean)
land_indices = [
    i
    for i in range(map_config.num_plots)
    if elevation_map.plot_types[i] != PlotTypes.PLOT_OCEAN
]

# Get temperature and rainfall percentiles for land tiles (already calculated in ClimateMap)
land_temp_percentiles = [
    climate_map.temperature_percentiles[i] * 100 for i in land_indices
]  # Convert to 0-100
land_rain_percentiles = [
    climate_map.rainfall_percentiles[i] * 100 for i in land_indices
]  # Convert to 0-100

# Get biome assignments for land tiles
land_biomes = [terrain_map.biome_assignments[i] for i in land_indices]

# Calculate actual percentages and create enhanced legend
biome_counts = {}
for biome in land_biomes:
    biome_counts[biome] = biome_counts.get(biome, 0) + 1
total_land = len(land_indices)

for biome_name in sorted(biome_targets.keys()):
    actual_count = biome_counts.get(biome_name, 0)
    actual_pct = (100.0 * actual_count) / total_land
    target_pct = biome_targets[biome_name]

    if abs(actual_pct - target_pct) <= 1.5:
        status = "ON TARGET"
    elif actual_pct > target_pct:
        status = "OVER (+%.1f%%)" % (actual_pct - target_pct)
    else:
        status = "UNDER (-%.1f%%)" % (target_pct - actual_pct)

    print("%-24s %6.1f%%   %6.1f%%   %s" % (biome_name, actual_pct, target_pct, status))

# Print feature statistics

# Add terrain features overlay
# Get feature locations (check if feature_map exists)
ice = []
jungle = []
oasis = []
flood_plains = []
forest = []

if hasattr(terrain_map, "features") and terrain_map.features is not None:
    ice = [
        i
        for i, x in enumerate(terrain_map.features.feature_map)
        if x == FeatureTypes.FEATURE_ICE
    ]
    jungle = [
        i
        for i, x in enumerate(terrain_map.features.feature_map)
        if x == FeatureTypes.FEATURE_JUNGLE
    ]
    oasis = [
        i
        for i, x in enumerate(terrain_map.features.feature_map)
        if x == FeatureTypes.FEATURE_OASIS
    ]
    flood_plains = [
        i
        for i, x in enumerate(terrain_map.features.feature_map)
        if x == FeatureTypes.FEATURE_FLOOD_PLAINS
    ]
    forest = [
        i
        for i, x in enumerate(terrain_map.features.feature_map)
        if x == FeatureTypes.FEATURE_FOREST
    ]

PLOTTED_FEATURES = (
    ("FEATURE_SWAMP", "Swamp", "d", "#6B8E23"),
    ("FEATURE_SCRUB", "Scrub", "*", "#BDB76B"),
    ("FEATURE_SAVANNA", "Savanna", "_", "#D2691E"),
    ("FEATURE_HOTSPRINGS", "Hot Springs", "P", "#FF4500"),
    ("FEATURE_ISLAND", "Island", "D", "#000080"),
    ("FEATURE_ISLAND_NORTH", "North Island", "D", "#4682B4"),
)
extra_feature_tiles = {}

if hasattr(terrain_map, "features") and terrain_map.features is not None:
    for feature_name, label, _marker, _color in PLOTTED_FEATURES:
        feature_id = game_context.getInfoTypeForString(feature_name)
        extra_feature_tiles[label] = [
            i
            for i, x in enumerate(terrain_map.features.feature_map)
            if feature_id != -1 and x == feature_id
        ]

if hasattr(terrain_map, "features") and terrain_map.features is not None:
    feature_counts = {
        "Ice": len(ice),
        "Jungle": len(jungle),
        "Oasis": len(oasis),
        "Flood Plains": len(flood_plains),
        "Forest": len(forest),
    }
    feature_counts.update(
        {label: len(tiles) for label, tiles in extra_feature_tiles.items()}
    )
    print("\nFeature distribution:")
    total_land_tiles = sum(
        1 for p in elevation_map.plot_types if p != PlotTypes.PLOT_OCEAN
    )
    for feature_name, count in feature_counts.items():
        if count > 0:
            percentage = (
                (count / float(total_land_tiles)) * 100 if total_land_tiles > 0 else 0
            )
            print("%s: %d tiles (%.1f%% of land)" % (feature_name, count, percentage))
else:
    print("\nFeature map not available - TerrainMap may not be fully initialized")


if ARGS.show:

    ## Plots

    # Create visualizations
    z = np.array(elevation_map.plate_id).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    U = np.array(elevation_map.continent_u).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    V = np.array(elevation_map.continent_v).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )

    fig, ax = plt.subplots()
    p = ax.imshow(z, origin="lower", cmap=mpl.colormaps["tab20"])
    ax.quiver(U, V)
    ax.plot(
        [x["x_centroid"] for x in elevation_map.seed_list],
        [x["y_centroid"] for x in elevation_map.seed_list],
        "bo",
    )
    ax.plot(
        [x["x"] for x in elevation_map.plume_list],
        [x["y"] for x in elevation_map.plume_list],
        "rx",
    )
    ax.set_title("Continent ID with Plate Velocities")
    fig.colorbar(p)

    # Create a 2x2 subplot for elevation components
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    # Base Elevation (Plate Density)
    Z1 = np.array(elevation_map.elevation_base_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p1 = axs[0, 0].imshow(Z1, origin="lower", cmap=mpl.colormaps["terrain"])
    axs[0, 0].set_title("Base Elevation (Plate Density)")
    fig.colorbar(p1, ax=axs[0, 0])

    # Velocity Elevation
    Z2 = np.array(elevation_map.elevation_vel_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p2 = axs[0, 1].imshow(Z2, origin="lower", cmap=mpl.colormaps["terrain"])
    axs[0, 1].set_title("Velocity Elevation")
    fig.colorbar(p2, ax=axs[0, 1])

    # Buoyancy Elevation
    Z3 = np.array(elevation_map.elevation_buoy_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p3 = axs[1, 0].imshow(Z3, origin="lower", cmap=mpl.colormaps["terrain"])
    axs[1, 0].set_title("Buoyancy Elevation")
    fig.colorbar(p3, ax=axs[1, 0])

    # Preliminary Elevation
    z4 = np.array(elevation_map.elevation_prel_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p4 = axs[1, 1].imshow(z4, origin="lower", cmap=mpl.colormaps["terrain"])
    axs[1, 1].set_title("Preliminary Elevation")
    fig.colorbar(p4, ax=axs[1, 1])

    plt.tight_layout()

    # Create a 2x2 subplot for the next set of elevation maps
    fig2, axs2 = plt.subplots(2, 2, figsize=(12, 10))

    # Preliminary Elevation
    z4 = np.array(elevation_map.elevation_prel_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p4 = axs2[0, 0].imshow(z4, origin="lower", cmap=mpl.colormaps["terrain"])
    axs2[0, 0].set_title("Preliminary Elevation")
    fig2.colorbar(p4, ax=axs2[0, 0])

    # Boundary Elevation
    Z5 = np.array(elevation_map.elevation_boundary_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p5 = axs2[0, 1].imshow(Z5, origin="lower", cmap=mpl.colormaps["terrain"])
    axs2[0, 1].set_title("Boundary Elevation")
    fig2.colorbar(p5, ax=axs2[0, 1])

    # Prominence Map
    Z6 = np.array(elevation_map.prominence_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p6 = axs2[1, 0].imshow(Z6, origin="lower", cmap=mpl.colormaps["terrain"])
    axs2[1, 0].set_title("Prominence Map")
    fig2.colorbar(p6, ax=axs2[1, 0])

    # Final Elevation
    Z7 = np.array(elevation_map.elevation_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    p7 = axs2[1, 1].imshow(Z7, origin="lower", cmap=mpl.colormaps["terrain"])
    axs2[1, 1].set_title("Final Elevation")
    fig2.colorbar(p7, ax=axs2[1, 1])

    plt.tight_layout()

    # Create elevation background data
    elevation_background = np.array(elevation_map.elevation_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )

    # Create land/ocean mask (True for land, False for ocean)
    land_mask = elevation_background > elevation_map.sea_level_threshold

    # Create landform colors
    landform_colors = np.where(
        land_mask, 0.8, 0.3
    )  # Light gray for land, dark gray for ocean

    # Prepare data arrays
    u_ocean = np.array(climate_map.ocean_current_u).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    v_ocean = np.array(climate_map.ocean_current_v).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    z_temp = np.array(climate_map.temperature_map).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    u_wind = np.array(climate_map.wind_u).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    v_wind = np.array(climate_map.wind_v).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )
    z_rain = np.array(climate_map.rainfall_percentiles).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )

    # Add plot type overlays for peaks and hills
    iPeaks = [
        i for i, x in enumerate(elevation_map.plot_types) if x == PlotTypes.PLOT_PEAK
    ]
    iHills = [
        i for i, x in enumerate(elevation_map.plot_types) if x == PlotTypes.PLOT_HILLS
    ]

    # Create meshgrid for vector plots
    X, Y = np.meshgrid(range(map_config.num_plots_x), range(map_config.num_plots_y))

    # Create 2x2 subplot grid
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Plot 1: Ocean Currents with Landforms (top-left)
    ax1.imshow(landform_colors, origin="lower", cmap="gray", alpha=0.6, vmin=0, vmax=1)

    # Mask ocean currents to only show over ocean areas
    u_masked = np.where(~land_mask, u_ocean, 0)
    v_masked = np.where(~land_mask, v_ocean, 0)

    # Plot ocean currents with color based on magnitude
    current_magnitude = np.sqrt(u_masked**2 + v_masked**2)
    q1 = ax1.quiver(
        X,
        Y,
        u_masked,
        v_masked,
        current_magnitude,
        alpha=0.8,
        cmap="Blues",
        width=0.003,
    )

    ax1.set_title("Ocean Currents with Landforms")
    ax1.set_xlim(0, map_config.num_plots_x)
    ax1.set_ylim(0, map_config.num_plots_y)
    fig.colorbar(q1, ax=ax1, label="Current Magnitude")

    # Plot 2: Temperature Map with Landforms (top-right)
    ax2.imshow(landform_colors, origin="lower", cmap="gray", alpha=0.4, vmin=0, vmax=1)

    # Overlay temperature data with transparency
    p2 = ax2.imshow(z_temp, origin="lower", cmap=mpl.colormaps["coolwarm"], alpha=0.8)

    # Add contour lines to show land boundaries
    ax2.contour(
        elevation_background,
        levels=[elevation_map.sea_level_threshold],
        colors="black",
        linewidths=1,
        alpha=0.6,
    )

    ax2.set_title("Temperature Map with Landforms")
    fig.colorbar(p2, ax=ax2, label="Temperature")

    # Plot 3: Wind Patterns with Topography (bottom-left)
    # Add contour lines to show major elevation features
    ax3.contour(
        elevation_background,
        levels=[elevation_map.sea_level_threshold],
        colors=["cyan"],
        linewidths=[1],
        alpha=0.7,
    )  # Changed to cyan
    ax3.plot(
        [i % map_config.num_plots_x for i in iPeaks],
        [i // map_config.num_plots_x for i in iPeaks],
        "^",
        mec="0.7",
        mfc="none",
        ms=8,
    )

    # Plot wind patterns with color based on magnitude
    wind_magnitude = np.sqrt(u_wind**2 + v_wind**2)
    # q3 = ax3.quiver(X, Y, U_wind, V_wind, wind_magnitude,
    #                 alpha=0.8, cmap='plasma')

    q3 = ax3.streamplot(
        X,
        Y,
        u_wind,
        v_wind,
        color=wind_magnitude,  # Color by speed
        cmap="Spectral",  # Colormap
        density=4,  # Density of streamlines
        linewidth=0.5,  # Line thickness
        arrowstyle="->",
    )  # Arrow style

    ax3.set_title("Wind Patterns with Topography")
    ax3.set_xlim(0, map_config.num_plots_x)
    ax3.set_ylim(0, map_config.num_plots_y)
    fig.colorbar(q3.lines, ax=ax3, label="Wind Magnitude")

    # Plot 4: Rainfall Map with Landforms (bottom-right)
    # Overlay rainfall data with transparency
    p4 = ax4.imshow(
        z_rain, origin="lower", cmap=mpl.colormaps["Blues"], alpha=0.8, clim=(0.0, 1.0)
    )

    # Add contour lines to show land boundaries
    ax4.contour(
        elevation_background,
        levels=[elevation_map.sea_level_threshold],
        colors="black",
        linewidths=1,
        alpha=0.6,
    )
    ax4.plot(
        [i % map_config.num_plots_x for i in iPeaks],
        [i // map_config.num_plots_x for i in iPeaks],
        "^",
        mec="0.7",
        mfc="none",
        ms=8,
    )

    ax4.set_title("Rainfall Percentile Map with Landforms")
    fig.colorbar(p4, ax=ax4, label="Rainfall Percentile")

    plt.tight_layout()

    tile_ids = []
    for id in climate_map.tile_watershed_ids:
        if id == -1 or climate_map.watershed_database[id]["selected"]:
            tile_ids.append(id)
        else:
            tile_ids.append(map_config.num_plots + 2000)

    # watershed_ids with flow direction vectors
    z = np.array(tile_ids).reshape(map_config.num_plots_y, map_config.num_plots_x)

    # Calculate flow direction vectors at node coordinates
    flow_u = np.zeros((map_config.num_plots_y, map_config.num_plots_x))
    flow_v = np.zeros((map_config.num_plots_y, map_config.num_plots_x))

    for node_i in range(map_config.num_plots):
        downstream_node = climate_map.flow_directions[node_i]
        if downstream_node >= 0 and downstream_node < map_config.num_plots:
            # Get node coordinates
            x_i, y_i = map_config.get_coords_from_index(node_i)
            x_j, y_j = map_config.get_coords_from_index(downstream_node)

            # Calculate direction vector from node_i to downstream_node with wrapping
            dx, dy = map_config.get_wrapped_distance(x_j, y_j, x_i, y_i)

            flow_u[y_i, x_i] = dx
            flow_v[y_i, x_i] = dy

    # Create node coordinate meshgrid
    X_nodes, Y_nodes = np.meshgrid(
        np.arange(map_config.num_plots_x) + 0.5, np.arange(map_config.num_plots_y) - 0.5
    )

    fig, ax = plt.subplots()
    p = ax.imshow(z, origin="lower", cmap=mpl.colormaps["gist_ncar"])

    # Create color array for arrows based on watershed IDs
    arrow_colors = np.full(
        (map_config.num_plots_y, map_config.num_plots_x), map_config.num_plots + 1
    )
    for node_i in range(map_config.num_plots):
        if climate_map.flow_directions[node_i] >= 0:  # Only for nodes with valid flow
            x_i, y_i = map_config.get_coords_from_index(node_i)
            watershed_id = climate_map.watershed_ids[node_i]
            if watershed_id == -1 or (
                watershed_id in climate_map.watershed_database
                and climate_map.watershed_database[watershed_id]["selected"]
            ):
                arrow_colors[y_i, x_i] = watershed_id
            else:
                arrow_colors[y_i, x_i] = map_config.num_plots + 2000

    # Add flow direction quiver plot
    # Scale=1 with scale_units='xy' makes arrow length equal to 1 tile width
    # Color arrows by watershed ID, darker than background
    q = ax.quiver(
        X_nodes,
        Y_nodes,
        flow_u,
        flow_v,
        arrow_colors,
        cmap=mpl.colormaps["gist_ncar"],
        scale_units="xy",
        scale=1,
        width=0.002,
        headwidth=6,
        headlength=7,
        headaxislength=5,
        alpha=0.9,
    )
    # Make arrows darker by adjusting the color limits to compress the color range
    q.set_clim(
        vmin=np.min(arrow_colors) - (np.max(arrow_colors) - np.min(arrow_colors)) * 0.3,
        vmax=np.max(arrow_colors),
    )

    # Add outlet nodes for selected basins as black dots
    outlet_x = []
    outlet_y = []
    for watershed_id, data in climate_map.watershed_database.items():
        if data["selected"]:
            outlet_node = data["outlet_node"]
            x_outlet, y_outlet = map_config.get_coords_from_index(outlet_node)
            outlet_x.append(x_outlet + 0.5)  # Apply same offset as flow vectors
            outlet_y.append(y_outlet - 0.5)

    if outlet_x:  # Only plot if we have outlets
        ax.scatter(
            outlet_x,
            outlet_y,
            c="black",
            s=30,
            marker="o",
            zorder=10,
            edgecolor="white",
            linewidth=1,
        )

    ax.set_title("Watershed IDs with Flow Directions")
    fig.colorbar(p)

    # Color scheme for target status (light colors for dark background)
    def get_target_color(actual_pct, target_pct):
        """Return color based on how close actual is to target"""
        tolerance = 2.0  # Within 2.0% is considered on-target

        if abs(actual_pct - target_pct) <= tolerance:
            return "#90EE90"  # Light green - on target
        elif actual_pct > target_pct:
            return "#FFB6C1"  # Light pink - over target
        else:
            return "#87CEEB"  # Light sky blue - under target

    # Create biome background grid using actual biome selection logic
    grid_resolution = 200  # Higher resolution for smoother boundaries
    temp_grid = np.linspace(
        0, 1, grid_resolution
    )  # Keep 0-1 for biome range comparisons
    rain_grid = np.linspace(0, 1, grid_resolution)
    Rain_grid, _ = np.meshgrid(rain_grid, temp_grid)

    # Create biome classification grid using TerrainMap's actual logic
    biome_color_grid = np.zeros_like(Rain_grid, dtype=int)

    # Define colors for each biome type - matching your exact biome definitions
    biome_color_map = {
        "no_biome": "#1a1a1a",
        # Water biomes
        "tropical_ocean": "#191970",  # Midnight Blue
        "temperate_ocean": "#4682B4",  # Steel Blue
        "polar_ocean": "#708090",  # Slate Gray
        "tropical_coast": "#87CEEB",  # Sky Blue
        "temperate_coast": "#87CEFA",  # Light Sky Blue
        "polar_coast": "#B0C4DE",  # Light Steel Blue
        # Desert biomes
        "hot_desert": "#F4A460",  # Sandy Brown
        "dry_desert": "#E9B872",  # Light Ochre
        "desert_scrub": "#C8A46E",  # Tan
        # Plains biomes
        "steppe": "#DAA520",  # Goldenrod
        "savanna": "#D2691E",  # Chocolate
        "mediterranean": "#CD853F",  # Peru
        "dry_conifer_forest": "#8FBC8F",  # Dark Sea Green
        "woodland_savanna": "#DEB887",  # Burlywood
        # Grassland biomes
        "temperate_grassland": "#228B22",  # Forest Green
        "marsh": "#3A7D6B",  # Teal Green
        "temperate_forest": "#006400",  # Dark Green
        "coastal_rainforest": "#2E8B57",  # Sea Green
        "tropical_jungle": "#32CD32",  # Lime Green
        # Tundra biomes
        "tundra": "#708090",  # Slate Gray
        "taiga": "#556B2F",  # Dark Olive Green
        # Snow biomes
        "polar_desert": "#FFFAFA",  # Snow
    }

    # Create ordered list of biomes and assign IDs (no_biome gets ID 0)
    biome_names = ["no_biome"] + sorted(
        [
            name
            for name in terrain_map.biome_definitions.keys()
            if terrain_map.biome_definitions[name]["terrain"]
            not in ["TERRAIN_OCEAN", "TERRAIN_COAST"]
        ]
    )
    biome_to_id = {biome: i for i, biome in enumerate(biome_names)}

    # Fill the grid based on actual TerrainMap biome selection logic
    for i in range(grid_resolution):
        for j in range(grid_resolution):
            temp_pct = temp_grid[i]  # 0-1 scale
            rain_pct = rain_grid[j]  # 0-1 scale

            # Use TerrainMap's exact percentile-to-grid conversion
            temp_idx = min(
                int(temp_pct * (terrain_map.biome_grid_size - 1)),
                terrain_map.biome_grid_size - 1,
            )
            precip_idx = min(
                int(rain_pct * (terrain_map.biome_grid_size - 1)),
                terrain_map.biome_grid_size - 1,
            )
            grid_candidates = terrain_map.get_biome_candidates(temp_idx, precip_idx)

            # Filter to land biomes only
            land_candidates = []
            for biome_name, climate_weight in grid_candidates:
                terrain = terrain_map.biome_definitions[biome_name]["terrain"]
                if terrain not in ["TERRAIN_OCEAN", "TERRAIN_COAST"]:
                    land_candidates.append((biome_name, climate_weight))

            # Select highest scoring biome
            if land_candidates:
                land_candidates.sort(key=lambda x: x[1], reverse=True)
                selected_biome = land_candidates[0][0]
                # Ensure the selected biome is in our ID mapping
                if selected_biome in biome_to_id:
                    biome_color_grid[i, j] = biome_to_id[selected_biome]
                else:
                    # Fallback to no_biome if biome not found
                    biome_color_grid[i, j] = 0
            else:
                # No suitable biome - assign no_biome (ID 0)
                biome_color_grid[i, j] = 0

    # Create the plot
    fig, ax = plt.subplots(figsize=(16, 12))

    # Create colormap for background - ensure exact alignment with biome_names order
    colors_list = []
    for biome_name in biome_names:  # This ensures perfect ID-to-color alignment
        colors_list.append(biome_color_map.get(biome_name, "#808080"))
    background_cmap = mcolors.ListedColormap(colors_list)

    # Plot biome regions as background
    ax.imshow(
        biome_color_grid,
        extent=[0, 100, 0, 100],
        origin="lower",
        cmap=background_cmap,
        alpha=0.4,
        aspect="auto",
        vmin=0,
        vmax=len(biome_names) - 1,
    )

    # Scatter plot of actual tiles colored by their assigned biome
    scatter_colors = [biome_color_map.get(biome, "#000000") for biome in land_biomes]

    scatter = ax.scatter(
        land_rain_percentiles,
        land_temp_percentiles,
        c=scatter_colors,
        s=12,
        alpha=0.8,
        edgecolors="black",
        linewidth=0.3,
    )

    # Labels and formatting
    ax.set_xlabel("Rainfall Percentile (%)", fontsize=12)
    ax.set_ylabel("Temperature Percentile (%)", fontsize=12)
    ax.set_title(
        "Biome Assignment Analysis with Target Comparison\n(Background: TerrainMap's %dx%d Grid, Points: Actual Assignments)"
        % (terrain_map.biome_grid_size, terrain_map.biome_grid_size),
        fontsize=14,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # Add grid
    ax.grid(True, alpha=0.3)

    total_land = len(land_indices)
    legend_patches = []

    # Add "no biome" entry first
    no_biome_cells = np.sum(biome_color_grid == 0)
    total_grid_cells = grid_resolution * grid_resolution
    no_biome_pct = 100.0 * no_biome_cells / total_grid_cells

    no_biome_patch = mpatches.Patch(
        color=biome_color_map["no_biome"],
        label="No Biome (Grid Gaps): %.1f%% of grid" % no_biome_pct,
    )
    legend_patches.append((no_biome_patch, "#FFFFFF"))  # White text for no biome

    # Include all land biomes from definitions, even if not present
    for biome_name in sorted(
        [
            name
            for name in terrain_map.biome_definitions.keys()
            if terrain_map.biome_definitions[name]["terrain"]
            not in ["TERRAIN_OCEAN", "TERRAIN_COAST"]
        ]
    ):
        actual_count = biome_counts.get(biome_name, 0)
        actual_pct = (100.0 * actual_count) / total_land
        target_pct = biome_targets.get(biome_name, 0.0)

        # Get target status color
        text_color = get_target_color(actual_pct, target_pct)
        biome_color = biome_color_map.get(biome_name, "#808080")

        # Format label with target info
        label = "%s: %.1f%% (target %.1f%%)" % (biome_name, actual_pct, target_pct)
        patch = mpatches.Patch(color=biome_color, label=label)
        legend_patches.append((patch, text_color))

    # Create legend with colored text
    legend = ax.legend(
        [patch for patch, _ in legend_patches],
        [patch.get_label() for patch, _ in legend_patches],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=10,
    )

    # Color the legend text based on target status
    for i, (_, text_color) in enumerate(legend_patches):
        legend.get_texts()[i].set_color(text_color)

    # Add target color legend
    target_legend_elements = [
        mpatches.Patch(color="#90EE90", label="On Target (+/-2.0%)"),
        mpatches.Patch(color="#FFB6C1", label="Over Target"),
        mpatches.Patch(color="#87CEEB", label="Under Target"),
    ]

    ax.add_artist(legend)  # Keep the main legend
    ax.legend(
        handles=target_legend_elements,
        loc="lower right",
        fontsize=9,
        title="Target Status",
    )

    # Add statistics text
    n_tiles = len(land_indices)
    n_biomes = len(biome_counts)

    ax.text(
        0.02,
        0.98,
        "Total Land Tiles: %d\nUnique Biomes: %d\nGrid Gaps: %d/%d cells (%.1f%%)"
        % (n_tiles, n_biomes, no_biome_cells, total_grid_cells, no_biome_pct),
        transform=ax.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="#2F2F2F", alpha=0.8),
    )

    plt.tight_layout()

    # Adjust layout to accommodate external legend
    plt.subplots_adjust(right=0.75)

    # === PLOT 2: BIOME RANGE DEBUG VISUALIZATION ===
    # Create biome range visualization
    fig, ax = plt.subplots(figsize=(16, 12))

    # Plot rectangles for each land biome
    land_biomes_plotted = []
    for biome_name, biome_def in terrain_map.biome_definitions.items():
        # Skip water biomes
        terrain = biome_def["terrain"]
        if terrain in ["TERRAIN_OCEAN", "TERRAIN_COAST"]:
            continue

        temp_min, temp_max = biome_def["temp_range"]
        precip_min, precip_max = biome_def["precip_range"]

        # Convert to 0-100 scale for display
        temp_min *= 100
        temp_max *= 100
        precip_min *= 100
        precip_max *= 100

        # Get color for this biome
        color = biome_color_map.get(biome_name, "#808080")

        # Create rectangle with transparency to show overlaps
        rect = mpatches.Rectangle(
            (precip_min, temp_min),
            precip_max - precip_min,
            temp_max - temp_min,
            linewidth=2,
            edgecolor="black",
            facecolor=color,
            alpha=0.4,
        )
        ax.add_patch(rect)

        # Add text label at center of rectangle
        center_x = (precip_min + precip_max) / 2.0
        center_y = (temp_min + temp_max) / 2.0

        # Format biome name for display (remove underscores, capitalize)
        display_name = biome_name.replace("_", " ").title()

        # Add text with background for readability
        ax.text(
            center_x,
            center_y,
            display_name,
            ha="center",
            va="center",
            fontsize=9,
            weight="bold",
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="#2F2F2F",
                alpha=0.8,
                edgecolor="black",
            ),
        )

        land_biomes_plotted.append(biome_name)

    # Set up the plot
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Rainfall Percentile (%)", fontsize=14)
    ax.set_ylabel("Temperature Percentile (%)", fontsize=14)
    ax.set_title(
        "Biome Range Coverage Map\n(Rectangles show temp/rainfall ranges for each biome)",
        fontsize=16,
    )

    # Add grid for easier reading
    ax.grid(True, alpha=0.3, linestyle="--")

    # Add minor ticks every 10%
    ax.set_xticks(range(0, 101, 10))
    ax.set_yticks(range(0, 101, 10))

    # Create legend showing all land biomes
    legend_patches = []
    for biome_name in sorted(land_biomes_plotted):
        color = biome_color_map.get(biome_name, "#808080")
        display_name = biome_name.replace("_", " ").title()
        patch = mpatches.Patch(color=color, alpha=0.4, label=display_name)
        legend_patches.append(patch)

    ax.legend(
        handles=legend_patches,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=10,
    )

    # Add annotation explaining overlaps
    ax.text(
        0.02,
        0.98,
        "Overlapping areas show biome competition\\nDarker regions = multiple biomes compete",
        transform=ax.transAxes,
        verticalalignment="top",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="#2F2F2F", alpha=0.8),
    )

    plt.tight_layout()

    # Terrain colors keyed by name so mod terrain IDs (e.g. marsh) map correctly
    terrain_styles = [
        (name, label, color)
        for name, label, color in (
            ("TERRAIN_GRASS", "Grass", "#228B22"),
            ("TERRAIN_PLAINS", "Plains", "#D49C0E"),
            ("TERRAIN_DESERT", "Desert", "#FFDE96"),
            ("TERRAIN_TUNDRA", "Tundra", "#708090"),
            ("TERRAIN_SNOW", "Snow", "#FFFAFA"),
            ("TERRAIN_MARSH", "Marsh", "#3A7D6B"),
            ("TERRAIN_COAST", "Coast", "#1D80DD"),
            ("TERRAIN_OCEAN", "Ocean", "#191970"),
            ("TERRAIN_PEAK", "Peak", "#696969"),
        )
        if game_context.getInfoTypeForString(name) != -1
    ]
    terrain_colors = [color for _name, _label, color in terrain_styles]
    terrain_labels = [label for _name, label, _color in terrain_styles]
    style_by_terrain_id = {
        game_context.getInfoTypeForString(name): index
        for index, (name, _label, _color) in enumerate(terrain_styles)
    }
    ocean_style = terrain_labels.index("Ocean")

    # Create custom colormap for terrain types
    terrain_cmap = mcolors.ListedColormap(terrain_colors)

    # Create terrain array; unknown or invalid IDs are drawn as ocean
    clean_terrain = []
    for i, terrain in enumerate(terrain_map.terrain_map):
        clean_terrain.append(style_by_terrain_id.get(terrain, ocean_style))

    # Convert to numpy array and reshape to grid
    terrain_data = np.array(clean_terrain, dtype=np.int32).reshape(
        map_config.num_plots_y, map_config.num_plots_x
    )

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 8))
    p = ax.imshow(
        terrain_data,
        origin="lower",
        cmap=terrain_cmap,
        vmin=0,
        vmax=len(terrain_colors) - 1,
    )

    # Add plot type overlays for peaks and hills
    iPeaks = [
        i for i, x in enumerate(elevation_map.plot_types) if x == PlotTypes.PLOT_PEAK
    ]
    iHills = [
        i for i, x in enumerate(elevation_map.plot_types) if x == PlotTypes.PLOT_HILLS
    ]

    # Plot peaks as triangles
    ax.plot(
        [i % map_config.num_plots_x for i in iPeaks],
        [i // map_config.num_plots_x for i in iPeaks],
        "^",
        mec="#808080",
        mfc="none",
        ms=6,
        alpha=0.8,
        label="Peaks",
    )

    # Plot hills as frown symbols
    ax.plot(
        [i % map_config.num_plots_x for i in iHills],
        [i // map_config.num_plots_x for i in iHills],
        linestyle="",
        marker="$\\frown$",
        mec="#8B4513",
        mfc="none",
        ms=6,
        alpha=0.8,
        label="Hills",
    )

    # Helper function to plot distributed forest/jungle symbols
    def plot_distributed_vegetation(
        tile_indices, symbol, edge_color, fill_color, symbol_size, label
    ):
        """Plot 4 small symbols distributed around each tile"""
        if not tile_indices:
            return

        # Calculate positions for 4 symbols per tile (corners)
        offsets = [(-0.2, -0.2), (0.2, -0.2), (-0.2, 0.2), (0.2, 0.2)]

        all_x = []
        all_y = []

        for tile_i in tile_indices:
            tile_x = tile_i % map_config.num_plots_x
            tile_y = tile_i // map_config.num_plots_x

            for dx, dy in offsets:
                all_x.append(tile_x + dx)
                all_y.append(tile_y + dy)

        ax.plot(
            all_x,
            all_y,
            linestyle="",
            marker=symbol,
            mec=edge_color,
            mfc=fill_color,
            ms=symbol_size,
            alpha=0.8,
            label=label,
        )

    # Plot non-vegetation features with single symbols (these don't block other features)
    if ice:
        ax.plot(
            [i % map_config.num_plots_x for i in ice],
            [i // map_config.num_plots_x for i in ice],
            "s",
            mec="#FFFFFF",
            mfc="#FFFFFF",
            ms=4,
            alpha=0.9,
            label="Ice",
        )

    if oasis:
        ax.plot(
            [i % map_config.num_plots_x for i in oasis],
            [i // map_config.num_plots_x for i in oasis],
            "o",
            mec="#0000FF",
            mfc="#0000FF",
            ms=4,
            alpha=0.9,
            label="Oasis",
        )

    for _feature_name, label, marker, color in PLOTTED_FEATURES:
        tiles = extra_feature_tiles.get(label, [])
        if tiles:
            ax.plot(
                [i % map_config.num_plots_x for i in tiles],
                [i // map_config.num_plots_x for i in tiles],
                linestyle="",
                marker=marker,
                mec=color,
                mfc=color,
                ms=4,
                alpha=0.9,
                label=label,
            )

    if flood_plains:
        ax.plot(
            [i % map_config.num_plots_x for i in flood_plains],
            [i // map_config.num_plots_x for i in flood_plains],
            linestyle="",
            marker="$\\sim$",
            mec="#265809",
            mfc="#265809",
            ms=6,
            alpha=0.8,
            label="Flood Plains",
        )

    # Plot vegetation features with distributed symbols and subtype support
    if jungle:
        # Jungle: bright green club
        plot_distributed_vegetation(
            jungle, "$\\Psi$", "#00E400", "#00E400", 3, "Jungle"
        )

    if forest:
        # Forest subtypes - placeholder for future subtype map
        # For now, check if subtype map exists, otherwise default to broadleaf
        if (
            hasattr(terrain_map, "features")
            and getattr(terrain_map.features, "feature_subtype_map", None) is not None
        ):
            # Group forests by subtype
            broadleaf_forests = []
            evergreen_forests = []
            snowy_forests = []

            for tile_i in forest:
                subtype = terrain_map.features.feature_subtype_map[tile_i]
                if subtype == 0:  # Broadleaf forest
                    broadleaf_forests.append(tile_i)
                elif subtype == 1:  # Evergreen forest
                    evergreen_forests.append(tile_i)
                elif subtype == 2:  # Snowy forest
                    snowy_forests.append(tile_i)
                else:  # -1 or unknown, default to broadleaf
                    broadleaf_forests.append(tile_i)

            # Plot each subtype with appropriate symbol/color
            if broadleaf_forests:
                plot_distributed_vegetation(
                    broadleaf_forests,
                    "$\\Psi$",
                    "#005A00",
                    "#005A00",
                    3,
                    "Broadleaf Forest",
                )
            if evergreen_forests:
                plot_distributed_vegetation(
                    evergreen_forests, "^", "#084B19", "#084B19", 3, "Evergreen Forest"
                )
            if snowy_forests:
                plot_distributed_vegetation(
                    snowy_forests, "^", "#8CCA8A", "#8CCA8A", 3, "Snowy Forest"
                )
        else:
            # Default to broadleaf forest for all forest tiles
            plot_distributed_vegetation(
                forest, "$\\Psi$", "#005A00", "#005A00", 3, "Broadleaf Forest"
            )

    # Add river visualization from river_map

    # Track which tiles have which types of rivers
    horizontal_rivers = set()  # north_of_rivers
    vertical_rivers = set()  # west_of_rivers

    for from_node, to_node, _, _ in climate_map.river_map:
        from_x, from_y = map_config.get_coords_from_index(from_node)
        to_x, to_y = map_config.get_coords_from_index(to_node)

        dx = to_x - from_x
        dy = to_y - from_y

        if map_config.wrap_x and abs(dx) > map_config.num_plots_x // 2:
            dx = dx - int(copysign(map_config.num_plots_x, dx))
        if map_config.wrap_y and abs(dy) > map_config.num_plots_y // 2:
            dy = dy - int(copysign(map_config.num_plots_y, dy))

        # Determine which tile gets the river edge (same logic as _is_river_tile)
        if abs(dx) > abs(dy):  # Horizontal river
            if dx > 0:
                edge_tile_x = to_x
                edge_tile_y = to_y
            else:
                edge_tile_x = from_x
                edge_tile_y = from_y
            edge_tile_i = edge_tile_y * map_config.num_plots_x + edge_tile_x
            horizontal_rivers.add(edge_tile_i)
        else:  # Vertical river
            if dy > 0:
                edge_tile_x = from_x
                edge_tile_y = from_y
            else:
                edge_tile_x = from_x
                edge_tile_y = to_y
            edge_tile_i = edge_tile_y * map_config.num_plots_x + edge_tile_x
            vertical_rivers.add(edge_tile_i)

    # Draw E/W rivers (horizontal lines on south edges of tiles)
    for tile_i in horizontal_rivers:
        x = tile_i % map_config.num_plots_x
        y = tile_i // map_config.num_plots_x
        # Horizontal line on south edge of tile
        ax.plot([x - 0.5, x + 0.5], [y - 0.5, y - 0.5], "cyan", linewidth=2, alpha=0.9)

    # Draw N/S rivers (vertical lines on east edges of tiles)
    for tile_i in vertical_rivers:
        x = tile_i % map_config.num_plots_x
        y = tile_i // map_config.num_plots_x
        # Vertical line on east edge of tile
        ax.plot([x + 0.5, x + 0.5], [y - 0.5, y + 0.5], "cyan", linewidth=2, alpha=0.9)

    # Create comprehensive legend combining terrain types, plot types, and features
    legend_handles = []

    # Add terrain type patches
    for color, label in zip(terrain_colors, terrain_labels):
        legend_handles.append(mpatches.Patch(color=color, label=label))

    # Add separator
    legend_handles.append(mpatches.Patch(color="none", label=""))  # Empty space

    # Add plot type and feature entries if they exist
    if iPeaks:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                marker="^",
                mec="#808080",
                mfc="none",
                markersize=6,
                linestyle="None",
                label="Peaks",
            )
        )
    if iHills:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                marker="$\\frown$",
                mec="#8B4513",
                mfc="none",
                markersize=6,
                linestyle="None",
                label="Hills",
            )
        )

    # Add feature entries if they exist
    if ice:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                marker="s",
                mec="#FFFFFF",
                mfc="#FFFFFF",
                markersize=4,
                linestyle="None",
                label="Ice",
            )
        )
    if jungle:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                marker="$\\Psi$",
                mec="#00E400",
                mfc="#00E400",
                markersize=5,
                linestyle="None",
                label="Jungle",
            )
        )
    if oasis:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                marker="o",
                mec="#0000FF",
                mfc="#0000FF",
                markersize=4,
                linestyle="None",
                label="Oasis",
            )
        )
    if flood_plains:
        legend_handles.append(
            mlines.Line2D(
                [],
                [],
                marker="$\\sim$",
                mec="#265809",
                mfc="#265809",
                markersize=6,
                linestyle="None",
                label="Flood Plains",
            )
        )

    for _feature_name, label, marker, color in PLOTTED_FEATURES:
        if extra_feature_tiles.get(label):
            legend_handles.append(
                mlines.Line2D(
                    [],
                    [],
                    marker=marker,
                    mec=color,
                    mfc=color,
                    markersize=5,
                    linestyle="None",
                    label=label,
                )
            )

    # Handle forest subtypes in legend
    if forest:
        if (
            hasattr(terrain_map, "features")
            and getattr(terrain_map.features, "feature_subtype_map", None) is not None
        ):
            # Add legend entries for present subtypes
            # Broadleaf or default
            legend_handles.append(
                mlines.Line2D(
                    [],
                    [],
                    marker="$\\Psi$",
                    mec="#005A00",
                    mfc="#005A00",
                    markersize=4,
                    linestyle="None",
                    label="Broadleaf Forest",
                )
            )
            # Evergreen
            legend_handles.append(
                mlines.Line2D(
                    [],
                    [],
                    marker="^",
                    mec="#084B19",
                    mfc="#084B19",
                    markersize=4,
                    linestyle="None",
                    label="Evergreen Forest",
                )
            )
            # Snowy
            legend_handles.append(
                mlines.Line2D(
                    [],
                    [],
                    marker="^",
                    mec="#8CCA8A",
                    mfc="#8CCA8A",
                    markersize=4,
                    linestyle="None",
                    label="Snowy Forest",
                )
            )
        else:
            # Default forest legend entry
            legend_handles.append(
                mlines.Line2D(
                    [],
                    [],
                    marker="$\\Psi$",
                    mec="#005A00",
                    mfc="#005A00",
                    markersize=4,
                    linestyle="None",
                    label="Broadleaf Forest",
                )
            )

    # Add rivers legend entry
    legend_handles.append(
        mlines.Line2D([], [], color="cyan", linewidth=2, label="Rivers")
    )

    # Create single legend
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1))

    ax.set_title("Final Map: Terrain Types, Features, Rivers & Bonuses")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")

    # Adjust layout to accommodate legends
    plt.tight_layout()

    # === RESOURCE VISUALIZATION ===
    # Overlay resource codes on the final map and show their name key at the left.
    if (
        hasattr(terrain_map, "resources")
        and terrain_map.resources.resource_map is not None
    ):
        # Derive letter codes from the live BonusTypes enum rather than a drift-prone hard-coded table.
        bonus_name_by_id = dict(game_context.bonus_types.items())
        resource_letter_codes = {}
        for bonus_id, bonus_name in sorted(
            bonus_name_by_id.items(), key=lambda item: item[1]
        ):
            if bonus_id > 0 and bonus_name in terrain_map.resource_definitions:
                base = bonus_name.replace("BONUS_", "")
                code_length = 2
                code = base[:code_length].upper()
                while code in resource_letter_codes.values() and code_length < len(
                    base
                ):
                    code_length += 1
                    code = base[:code_length].upper()
                resource_letter_codes[bonus_id] = code

        # Plot resource letter codes on map
        for tile_i, resource_id in enumerate(terrain_map.resources.resource_map):
            if resource_id and resource_id > 0:  # Skip empty tiles
                tile_x = tile_i % map_config.num_plots_x
                tile_y = tile_i // map_config.num_plots_x
                letter_code = resource_letter_codes.get(resource_id, "??")
                ax.text(
                    tile_x,
                    tile_y,
                    letter_code,
                    ha="center",
                    va="center",
                    fontsize=6,
                    weight="bold",
                    color="white",
                    clip_on=True,
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        facecolor="black",
                        alpha=0.6,
                        edgecolor="yellow",
                        linewidth=0.5,
                    ),
                )

        resource_key_entries = [
            "%s = %s" % (resource_letter_codes[bonus_id], bonus_name)
            for bonus_id, bonus_name in sorted(
                bonus_name_by_id.items(), key=lambda item: item[1]
            )
            if bonus_id in resource_letter_codes
        ]
        resource_key = "Bonus codes:\n" + "\n".join(resource_key_entries)
        fig.subplots_adjust(left=0.15)
        fig.text(
            0.02,
            0.98,
            resource_key,
            ha="left",
            va="top",
            fontsize=8,
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="black",
                alpha=0.75,
                edgecolor="yellow",
                linewidth=0.5,
            ),
        )

    plt.show()
else:
    print("Visualization disabled. Re-run with --show to open the diagnostic plots.")
