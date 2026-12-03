import unittest
from types import SimpleNamespace

from PlanetSim import ClimateMap, PlotTypes
from tests.test_map_config import make_map_config


class HydrologyBehaviorTests(unittest.TestCase):
    def test_short_river_keeps_its_trunk_when_split_target_is_unmet(self):
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = SimpleNamespace(river_desired_length_to_split=8.0)
        network = [(0, 1, 10.0), (1, 2, 10.0)]

        threshold = climate_map.find_optimal_threshold_efficient(network, 10.0)

        self.assertLessEqual(threshold, 10.0)
        self.assertEqual(network, [seg for seg in network if seg[2] >= threshold])

    def test_glacial_rivers_use_temperature_percentiles(self):
        map_config = make_map_config(width=2, height=2)
        map_config.river_glacial_temperature_percentile = 0.3
        map_config.glacial_peak_count_score = 10
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_PEAK] + [PlotTypes.PLOT_LAND] * 3
        )
        climate_map.temperature_map = [-10.0] * 4  # freezing in Celsius
        climate_map.temperature_percentiles = [0.9] * 4  # but warm for this map
        climate_map.watershed_database = {7: {"nodes": [2], "glacial": False}}

        self.assertEqual([], climate_map.select_glacial_rivers_for_continent([7], 1))

        climate_map.temperature_percentiles = [0.1] * 4
        self.assertEqual([7], climate_map.select_glacial_rivers_for_continent([7], 1))

    def test_elevation_source_bonus_goes_to_the_top_quarter_of_land_nodes(self):
        map_config = make_map_config(width=9, height=1)
        map_config.river_distance_flow_bonus = 0.0
        map_config.river_elevation_source_bonus = 1.0
        map_config.river_peak_source_bonus = 0.0
        map_config.river_hill_source_bonus = 0.0
        map_config.river_min_basin_size = 1
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_LAND] * 9
        )
        climate_map.node_elevations = [
            0.0,
            10.0,
            20.0,
            30.0,
            40.0,
            50.0,
            60.0,
            70.0,
            80.0,
        ]
        climate_map.initial_node_flows = [0.0] * 9
        climate_map.watershed_database = {}

        climate_map.calculate_enhanced_flow_accumulation({})

        self.assertEqual([0.0] * 7 + [10.0, 20.0], climate_map.enhanced_flows)

    def test_watershed_discovery_breaks_cycles_and_assigns_all_nodes(self):
        map_config = make_map_config(width=3, height=1)
        map_config.get_node_intersecting_tiles_from_index = lambda node_index: []
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_LAND] * 3
        )
        climate_map.flow_directions = [1, 0, -1]
        climate_map.watershed_ids = [-1, -1, -1]
        climate_map.node_elevations = [20.0, 10.0, 0.0]

        distances = climate_map.discover_watersheds_with_distances_spillover()

        self.assertEqual(-1, climate_map.flow_directions[1])
        self.assertEqual(climate_map.watershed_ids[0], climate_map.watershed_ids[1])
        self.assertEqual({0, 1}, set(distances))
        self.assertEqual(0, distances[1])
        self.assertEqual(1, distances[0])

    def test_southward_river_segment_validates_destination_row_at_source_column(self):
        map_config = make_map_config(width=5, height=5)
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_LAND] * map_config.num_plots
        )
        climate_map.river_map = []
        checked = []
        climate_map.is_valid_west_river_placement = (
            lambda x, y: checked.append((x, y)) or True
        )

        placed = climate_map.place_validated_river_segment(16, 11, 4, 12.5)

        self.assertTrue(placed)
        self.assertEqual([(1, 2)], checked)
        self.assertEqual([(16, 11, 4, 12.5)], climate_map.river_map)

    def test_wrapped_segment_uses_short_path_across_horizontal_edge(self):
        map_config = make_map_config(width=5, height=5, wrap_x=True)
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_LAND] * map_config.num_plots
        )
        climate_map.river_map = []
        checked = []
        climate_map.is_valid_north_river_placement = (
            lambda x, y: checked.append((x, y)) or True
        )

        placed = climate_map.place_validated_river_segment(14, 10, 2, 8.0)

        self.assertTrue(placed)
        self.assertEqual([(0, 2)], checked)

    def test_lake_growth_is_connected_and_stops_when_target_is_reached(self):
        map_config = make_map_config(width=3, height=3)
        map_config.lake_elevation_weight = 0.6
        map_config.lake_ocean_proximity_weight = 0.4
        map_config.lake_ocean_connection_range = 4
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_LAND] * map_config.num_plots,
            above_sea_level_map=[float(index) for index in range(map_config.num_plots)],
        )
        climate_map.ocean_distance_map = [0] * map_config.num_plots

        lake_tiles = climate_map.grow_lake_from_center_basin(4, 5)

        self.assertEqual(5, len(lake_tiles))
        self.assertEqual(5, len(set(lake_tiles)))
        self.assertTrue(
            all(
                climate_map.elevation_map.plot_types[tile] == PlotTypes.PLOT_OCEAN
                for tile in lake_tiles
            )
        )

    def _make_connection_map(self, plot_types):
        map_config = make_map_config(width=len(plot_types), height=1)
        climate_map = object.__new__(ClimateMap)
        climate_map.map_config = map_config
        climate_map.elevation_map = SimpleNamespace(plot_types=list(plot_types))
        return climate_map

    def test_ocean_connection_cuts_single_land_tile_between_lake_and_ocean(self):
        climate_map = self._make_connection_map(
            [PlotTypes.PLOT_OCEAN, PlotTypes.PLOT_LAND, PlotTypes.PLOT_OCEAN]
        )

        climate_map.attempt_ocean_connection({"final_tiles": [0]})

        self.assertEqual(
            [PlotTypes.PLOT_OCEAN] * 3, climate_map.elevation_map.plot_types
        )

    def test_ocean_connection_cuts_both_land_tiles_in_two_tile_gap(self):
        climate_map = self._make_connection_map(
            [
                PlotTypes.PLOT_OCEAN,
                PlotTypes.PLOT_LAND,
                PlotTypes.PLOT_LAND,
                PlotTypes.PLOT_OCEAN,
            ]
        )

        climate_map.attempt_ocean_connection({"final_tiles": [0]})

        self.assertEqual(
            [PlotTypes.PLOT_OCEAN] * 4, climate_map.elevation_map.plot_types
        )


if __name__ == "__main__":
    unittest.main()
