import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PlanetSim import FeatureMap, PlotTypes, TerrainMap
from tests.test_map_config import make_map_config


class FeaturePlacementTests(unittest.TestCase):
    def make_terrain_map(self):
        terrain_map = object.__new__(TerrainMap)
        terrain_map.game_context = SimpleNamespace(
            getInfoTypeForString=lambda feature_type: 5
        )
        terrain_map.feature_constraints = {}
        terrain_map.elevation_map = SimpleNamespace(
            plot_types=[PlotTypes.PLOT_LAND, PlotTypes.PLOT_HILLS, PlotTypes.PLOT_LAND]
        )
        terrain_map.terrain_map = [3, 3, 3]
        terrain_map.map_config = SimpleNamespace(
            is_adjacent_to_coast=lambda tile_index: False,
            is_adjacent_to_river=lambda tile_index: tile_index == 2,
            is_adjacent_to_feature=lambda tile_index, feature_type: False,
        )
        features = object.__new__(FeatureMap)
        features.terrain = terrain_map
        features.game_context = terrain_map.game_context
        features.feature_constraints = terrain_map.feature_constraints
        features.elevation_map = terrain_map.elevation_map
        features.map_config = terrain_map.map_config
        features.feature_map = [-1] * 3
        features._generate_secondary_features()
        terrain_map.features = features
        return terrain_map

    def test_open_tile_check_does_not_look_up_no_feature_by_name(self):
        # The engine logs every getInfoTypeForString miss to xml.log.
        terrain_map = self.make_terrain_map()
        terrain_map.features.feature_subtype_map = [-1] * 3
        looked_up = []
        terrain_map.features.game_context = SimpleNamespace(
            getInfoTypeForString=lambda name: looked_up.append(name) or 5
        )

        terrain_map.features._place_probability_features(
            [0, 1], "FEATURE_FOREST", 0, {"probability": 1.0}
        )

        self.assertNotIn("NO_FEATURE", looked_up)
        self.assertEqual([5, 5, -1], terrain_map.features.feature_map)

    def test_xml_feature_rules_enforce_flatland_and_river_constraints(self):
        terrain_map = self.make_terrain_map()
        terrain_map.features.feature_constraints = {
            5: {
                "bRequiresFlatlands": True,
                "bNoRiver": True,
                "TerrainBooleans": [3],
            }
        }

        self.assertTrue(
            terrain_map.features._check_xml_feature_constraints(0, "FEATURE_FOREST")
        )
        self.assertFalse(
            terrain_map.features._check_xml_feature_constraints(1, "FEATURE_FOREST")
        )
        self.assertFalse(
            terrain_map.features._check_xml_feature_constraints(2, "FEATURE_FOREST")
        )

    def test_xml_feature_rules_enforce_terrain_and_requires_river(self):
        terrain_map = self.make_terrain_map()
        terrain_map.features.feature_constraints = {
            5: {
                "bRequiresRiver": True,
                "TerrainBooleans": [4],
            }
        }

        self.assertFalse(
            terrain_map.features._check_xml_feature_constraints(2, "FEATURE_FOREST")
        )
        terrain_map.terrain_map[2] = 4
        self.assertTrue(
            terrain_map.features._check_xml_feature_constraints(2, "FEATURE_FOREST")
        )

    def test_procedural_rules_can_exclude_peaks_without_randomness(self):
        terrain_map = self.make_terrain_map()
        terrain_map.elevation_map.plot_types[0] = PlotTypes.PLOT_PEAK
        terrain_map.features._check_xml_feature_constraints = (
            lambda tile_index, feature_type: True
        )

        can_place = terrain_map.features._check_feature_placement_rules(
            0,
            {
                "type": "FEATURE_FOREST",
                "placement_rules": {"avoid_peaks": True},
            },
        )

        self.assertFalse(can_place)

    def test_missing_mod_feature_is_not_eligible(self):
        terrain_map = self.make_terrain_map()
        terrain_map.features._get_info_type = lambda feature_type: -1

        self.assertFalse(
            terrain_map.features._check_xml_feature_constraints(0, "FEATURE_SWAMP")
        )

    def test_no_coast_rejects_coastal_land_but_not_water(self):
        terrain_map = self.make_terrain_map()
        terrain_map.features.feature_constraints = {5: {"bNoCoast": True}}
        terrain_map.map_config.is_adjacent_to_coast = lambda tile_index: True
        self.assertFalse(
            terrain_map.features._check_xml_feature_constraints(0, "FEATURE_ISLAND")
        )
        terrain_map.elevation_map.plot_types[0] = PlotTypes.PLOT_OCEAN
        self.assertTrue(
            terrain_map.features._check_xml_feature_constraints(0, "FEATURE_ISLAND")
        )

    def test_boundary_rule_requires_mountain_and_nearby_boundary(self):
        terrain_map = self.make_terrain_map()
        terrain_map.elevation_map.boundary_distance_map = [0.1, 0.1, 0.8]
        terrain_map.features._generate_secondary_features()
        rule = terrain_map.features.secondary_features["hot_springs"][
            "placement_rules"
        ][1]

        self.assertFalse(terrain_map.features._tile_meets_rule_conditions(0, rule, "x"))
        self.assertTrue(terrain_map.features._tile_meets_rule_conditions(1, rule, "x"))
        terrain_map.elevation_map.plot_types[2] = PlotTypes.PLOT_HILLS
        self.assertFalse(terrain_map.features._tile_meets_rule_conditions(2, rule, "x"))

    def test_islands_favor_distinct_land_areas_and_skip_lakes(self):
        terrain_map = self.make_terrain_map()
        config = make_map_config(width=3, height=1)
        config.bottom_latitude = 0
        config.top_latitude = 0
        config.is_adjacent_to_coast = lambda tile_index: False
        config.is_adjacent_to_river = lambda tile_index: False
        terrain_map.map_config = config
        terrain_map.features.map_config = config
        terrain_map.elevation_map.plot_types = [
            PlotTypes.PLOT_LAND,
            PlotTypes.PLOT_OCEAN,
            PlotTypes.PLOT_LAND,
        ]
        terrain_map.terrain_map = [1, 2, 1]
        terrain_map.biome_assignments = ["plains", "temperate_coast", "plains"]
        terrain_map.lake_tiles = set()
        terrain_map.resources = SimpleNamespace(bonus_area_id=[0, 1, 2])
        terrain_map.features.feature_subtype_map = [-1] * 3
        ids = {"TERRAIN_COAST": 2, "FEATURE_ISLAND": 3, "FEATURE_ISLAND_NORTH": 4}
        terrain_map.features._get_info_type = lambda name: ids.get(name, -1)

        with patch("PlanetSim.random.shuffle"), patch(
            "PlanetSim.random.random", return_value=0.1
        ):
            terrain_map.features._place_island_features()
            self.assertEqual(3, terrain_map.features.feature_map[1])
            terrain_map.features.feature_map[1] = -1
            terrain_map.resources.bonus_area_id[2] = 0
            terrain_map.features._place_island_features()
            self.assertEqual(-1, terrain_map.features.feature_map[1])
            terrain_map.resources.bonus_area_id[2] = 2
            terrain_map.lake_tiles.add(1)
            terrain_map.features._place_island_features()
            self.assertEqual(-1, terrain_map.features.feature_map[1])

    def run_island_placement(self, coast_biome):
        terrain_map = self.make_terrain_map()
        config = make_map_config(width=3, height=1)
        config.bottom_latitude = 0
        config.top_latitude = 0
        config.is_adjacent_to_coast = lambda tile_index: False
        config.is_adjacent_to_river = lambda tile_index: False
        terrain_map.features.map_config = config
        terrain_map.elevation_map.plot_types = [
            PlotTypes.PLOT_LAND,
            PlotTypes.PLOT_OCEAN,
            PlotTypes.PLOT_LAND,
        ]
        terrain_map.terrain_map = [1, 2, 1]
        terrain_map.biome_assignments = ["plains", coast_biome, "plains"]
        terrain_map.lake_tiles = set()
        terrain_map.resources = SimpleNamespace(bonus_area_id=[0, 1, 2])
        terrain_map.features.feature_subtype_map = [-1] * 3
        ids = {"TERRAIN_COAST": 2, "FEATURE_ISLAND": 3, "FEATURE_ISLAND_NORTH": 4}
        terrain_map.features._get_info_type = lambda name: ids.get(name, -1)

        with patch("PlanetSim.random.shuffle"), patch(
            "PlanetSim.random.random", return_value=0.1
        ):
            terrain_map.features._place_island_features()
        return terrain_map.features.feature_map[1]

    def test_polar_coast_uses_northern_island(self):
        self.assertEqual(4, self.run_island_placement("polar_coast"))

    def test_warm_and_temperate_coasts_use_regular_island(self):
        self.assertEqual(3, self.run_island_placement("tropical_coast"))
        self.assertEqual(3, self.run_island_placement("temperate_coast"))

    def test_ocean_biome_gets_no_island(self):
        self.assertEqual(-1, self.run_island_placement("temperate_ocean"))


if __name__ == "__main__":
    unittest.main()
