# pylint: disable=invalid-name  # fake Civ IV engine API mirrors game core names
import math
import unittest
import xml.etree.ElementTree as element_tree
from pathlib import Path
from types import SimpleNamespace

from CvPythonExtensions import TeamTypes, YieldTypes
from PlanetSim import PlotTypes, StartingPlotFinder
from tests.test_map_config import make_map_config


class FakeArea(object):
    def __init__(self, size):
        self.size = size

    def isNone(self):
        return False

    def getNumTiles(self):
        return self.size


class FakePlot(object):
    def __init__(self, area_size):
        self.water = False
        self.peak = False
        self.hills = False
        self.river = False
        self.fresh_water = False
        self.lake = False
        self.river_side = False
        self.bonus = -1
        self.yields = [0.0, 0.0, 0.0]
        self.yield_calls = []
        self._area = FakeArea(area_size)

    def isWater(self):
        return self.water

    def getPlotType(self):
        return PlotTypes.PLOT_OCEAN if self.water else PlotTypes.PLOT_LAND

    def isPeak(self):
        return self.peak

    def isHills(self):
        return self.hills

    def isRiver(self):
        return self.river

    def isFreshWater(self):
        return self.fresh_water

    def isRiverSide(self):
        return self.river_side

    def isLake(self):
        return self.lake

    def getBonusType(self, team_id=-1):
        return self.bonus

    def calculateBestNatureYield(self, yield_type, team_id=-1):
        self.yield_calls.append((yield_type, team_id))
        return self.yields[yield_type]

    def area(self):
        return self._area


class FakeMap(object):
    def __init__(self, plots, width):
        self.plots = plots
        self.width = width

    def plotByIndex(self, tile_index):
        return self.plots[tile_index]


class FakeBonusInfo(object):
    def __init__(self, name, reveal_tech=-1):
        self.name = name
        self.reveal_tech = reveal_tech

    def getTechReveal(self):
        return self.reveal_tech

    def getType(self):
        return self.name


class FakeTeam(object):
    def __init__(self, techs=None):
        self.techs = set(techs or [])

    def isHasTech(self, tech_id):
        return tech_id in self.techs


class FakePlayer(object):
    def __init__(self, player_id, civilization_id, human=False, alive=True):
        self.player_id = player_id
        self.civilization_id = civilization_id
        self.human = human
        self.alive = alive
        self.assigned_plots = []

    def isAlive(self):
        return self.alive

    def isHuman(self):
        return self.human

    def getCivilizationType(self):
        return self.civilization_id

    def getTeam(self):
        return self.player_id

    def setStartingPlot(self, plot, _update_starting_plot):
        self.assigned_plots.append(plot)


class FakeGlobalContext(object):
    def __init__(self, players=None, techs=None):
        self.players = players or []
        self.teams = [FakeTeam(techs) for _ in self.players]
        self.names = {
            "TERRAIN_GRASS": 0,
            "TERRAIN_DESERT": 1,
            "TERRAIN_PLAINS": 2,
            "FEATURE_JUNGLE": 0,
            "FEATURE_FOREST": 1,
            "FEATURE_SAVANNA": 2,
            "BONUS_IRON": 0,
            "BONUS_COW": 1,
            "BONUS_STONE": 2,
            "BONUS_COAL": 3,
            "BONUS_HORSE": 4,
            "BONUS_GOLD": 5,
            "BONUS_BISON": 6,
            "CIVILIZATION_EGYPT": 100,
            "CIVILIZATION_UNKNOWN": 101,
            "CIVILIZATION_AZTEC": 102,
            "CIVILIZATION_BABYLON": 103,
            "CIVILIZATION_MALI": 104,
            "CIVILIZATION_SUMERIA": 105,
            "CIVILIZATION_NATIVE_AMERICA": 106,
            "CIVILIZATION_ETHIOPIA": 107,
            "CIVILIZATION_IROQUOIS": 108,
            "CIVILIZATION_ASSYRIA": 109,
            "CIVILIZATION_HITTITES": 110,
            "CIVILIZATION_SIAM": 111,
        }
        self.bonus_infos = [
            FakeBonusInfo("BONUS_IRON", 7),
            FakeBonusInfo("BONUS_COW"),
            FakeBonusInfo("BONUS_STONE"),
            FakeBonusInfo("BONUS_COAL"),
            FakeBonusInfo("BONUS_HORSE"),
            FakeBonusInfo("BONUS_GOLD"),
            FakeBonusInfo("BONUS_BISON"),
        ]

    def getInfoTypeForString(self, name):
        return self.names.get(name, -1)

    def getMAX_CIV_PLAYERS(self):
        return len(self.players)

    def getPlayer(self, player_id):
        return self.players[player_id]

    def getNumBonusInfos(self):
        return len(self.bonus_infos)

    def getBonusInfo(self, bonus_id):
        return self.bonus_infos[bonus_id]

    def getTeam(self, team_id):
        return self.teams[team_id]


class StartingPlotFinderTests(unittest.TestCase):
    def make_finder(self, width=28, height=16, players=None, techs=None):
        self.game_context = FakeGlobalContext(players, techs)
        self.map_config = make_map_config(width=width, height=height)
        self.map_config._initialize_starting_parameters()
        self.map_config.get_terrain_string_from_id = lambda terrain_id: {
            0: "TERRAIN_GRASS",
            1: "TERRAIN_DESERT",
            2: "TERRAIN_PLAINS",
        }.get(terrain_id)
        self.map_config.get_feature_string_from_id = lambda feature_id: {
            0: "FEATURE_JUNGLE",
            1: "FEATURE_FOREST",
            2: "FEATURE_SAVANNA",
        }.get(feature_id)
        self.elevation_map = type(
            "Elevation",
            (object,),
            {
                "plot_types": [PlotTypes.PLOT_LAND] * self.map_config.num_plots,
                "new_world_id": -1,
            },
        )()
        self.terrain_map = type(
            "Terrain",
            (object,),
            {
                "terrain_map": [0] * self.map_config.num_plots,
                "features": SimpleNamespace(
                    feature_map=[-1] * self.map_config.num_plots,
                ),
                "resources": SimpleNamespace(
                    resource_map=[-1] * self.map_config.num_plots
                ),
            },
        )()
        plots = [
            FakePlot(self.map_config.num_plots)
            for _ in range(self.map_config.num_plots)
        ]
        self.map = FakeMap(plots, width)
        self.finder = StartingPlotFinder(
            self.game_context,
            self.map_config,
            self.elevation_map,
            self.terrain_map,
            self.map,
        )
        return plots

    def test_starting_parameters_use_integer_civilization_weights_and_multiplier(self):
        self.make_finder()

        self.assertEqual(10.0, self.map_config.starting_civilization_weight_multiplier)
        self.assertEqual(
            3,
            self.map_config.starting_civilization_biases["CIVILIZATION_EGYPT"][
                "terrain"
            ]["DESERT"],
        )
        for profile in self.map_config.starting_civilization_biases.values():
            for weight_type in ("terrain", "bonuses"):
                for weight in profile.get(weight_type, {}).values():
                    self.assertIsInstance(weight, int)
            for weight_type in (
                "coast",
                "peaks",
                "island",
                "river",
                "lake",
                "open_grassland",
            ):
                if weight_type in profile:
                    self.assertIsInstance(profile[weight_type], int)

    def test_city_radius_scores_yields_and_excludes_outer_corners(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        base, _, _, _ = self.finder._score_base_plot(center)

        included = self.map_config.get_index_from_coords(12, 9)
        excluded = self.map_config.get_index_from_coords(12, 10)
        plots[included].yields[0] = 10
        plots[excluded].yields[0] = 1000

        scored, _, _, _ = self.finder._score_base_plot(center)

        self.assertEqual(10.0, scored - base)

    def test_yield_scoring_passes_game_enum_values(self):
        self.make_finder()
        plot = FakePlot(1)

        self.finder._score_yields(plot)

        self.assertEqual(
            [
                (YieldTypes.YIELD_FOOD, TeamTypes.NO_TEAM),
                (YieldTypes.YIELD_PRODUCTION, TeamTypes.NO_TEAM),
                (YieldTypes.YIELD_COMMERCE, TeamTypes.NO_TEAM),
            ],
            plot.yield_calls,
        )

    def test_starting_tech_adds_weight_for_its_revealed_bonus(self):
        player = FakePlayer(0, 101)
        plots = self.make_finder(players=[player], techs=[7])
        center = self.map_config.get_index_from_coords(10, 8)
        plots[center].bonus = self.game_context.getInfoTypeForString("BONUS_IRON")
        base, bonuses, flags, peaks = self.finder._score_base_plot(center)
        revealed = self.finder._revealed_bonus_ids(player)

        without_tech = self.finder._score_civilization(
            player, center, base, bonuses, flags, peaks, set()
        )
        with_tech = self.finder._score_civilization(
            player, center, base, bonuses, flags, peaks, revealed
        )

        self.assertEqual({0}, revealed)
        self.assertEqual(5.0, with_tech - without_tech)

    def test_early_strategic_bonus_scores_above_later_strategic_bonus(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        plots[center].bonus = self.game_context.getInfoTypeForString("BONUS_IRON")
        iron_score = self.finder._score_base_plot(center)[0]
        plots[center].bonus = self.game_context.getInfoTypeForString("BONUS_COAL")
        coal_score = self.finder._score_base_plot(center)[0]

        self.assertEqual(3.0, iron_score - coal_score)

    def test_civilization_bias_rewards_its_historical_terrain(self):
        egypt = FakePlayer(0, 100)
        self.make_finder(players=[egypt])
        center = self.map_config.get_index_from_coords(10, 8)
        self.terrain_map.terrain_map[center] = 1
        base, bonuses, flags, peaks = self.finder._score_base_plot(center)

        score = self.finder._score_civilization(
            egypt, center, base, bonuses, flags, peaks, set()
        )

        expected = 30.0 + 20.0 * math.exp(-((29.0 / 25.0) ** 2))
        self.assertAlmostEqual(expected, score - base)

    def test_historical_heartland_latitudes_and_regional_preferences(self):
        self.make_finder()
        biases = self.map_config.starting_civilization_biases
        latitudes = {
            "ARABIA": 21,
            "AZTEC": 19,
            "BABYLON": 33,
            "CARTHAGE": 37,
            "EGYPT": 29,
            "ETHIOPIA": 14,
            "INCA": 13,
            "INDIA": 25,
            "KHMER": 13,
            "MALI": 13,
            "MAYA": 17,
            "PERSIA": 30,
            "SUMERIA": 31,
            "ZULU": 28,
        }
        for civilization, latitude in latitudes.items():
            self.assertEqual(
                latitude, biases["CIVILIZATION_" + civilization]["latitude"]
            )
        self.assertEqual(-2, biases["CIVILIZATION_AZTEC"]["terrain"]["JUNGLE"])
        self.assertEqual(2, biases["CIVILIZATION_AZTEC"]["peaks"])
        self.assertEqual(2, biases["CIVILIZATION_ETHIOPIA"]["peaks"])
        self.assertEqual(-1, biases["CIVILIZATION_MALI"]["terrain"]["DESERT"])
        self.assertEqual(2, biases["CIVILIZATION_MALI"]["bonuses"]["BONUS_GOLD"])
        self.assertEqual(2, biases["CIVILIZATION_NATIVE_AMERICA"]["open_grassland"])
        self.assertNotIn("TUNDRA", biases["CIVILIZATION_VIKING"]["terrain"])
        self.assertEqual(
            {"BONUS_BISON": 2}, biases["CIVILIZATION_NATIVE_AMERICA"]["bonuses"]
        )

    def test_comt_civilizations_have_regional_profiles(self):
        self.make_finder()
        biases = self.map_config.starting_civilization_biases
        for civilization in ("ASSYRIA", "HITTITES", "IROQUOIS", "SIAM"):
            self.assertIn("CIVILIZATION_" + civilization, biases)
            self.assertIn("latitude", biases["CIVILIZATION_" + civilization])
        self.assertEqual(2, biases["CIVILIZATION_IROQUOIS"]["terrain"]["FOREST"])
        self.assertEqual(2, biases["CIVILIZATION_INCA"]["bonuses"]["BONUS_POTATO"])
        self.assertEqual(2, biases["CIVILIZATION_MAYA"]["bonuses"]["BONUS_COCOA"])
        self.assertEqual(2, biases["CIVILIZATION_GREECE"]["bonuses"]["BONUS_OLIVES"])

    def test_comt_playable_civilizations_and_bonus_types_match_xml(self):
        self.make_finder()
        example_dir = Path(__file__).resolve().parents[1] / "examples" / "comt"
        civilization_xml = element_tree.parse(example_dir / "CIV4CivilizationInfos.xml")
        playable = set()
        for node in civilization_xml.iter():
            if node.tag.rsplit("}", 1)[-1] != "CivilizationInfo":
                continue
            fields = {child.tag.rsplit("}", 1)[-1]: child.text for child in node}
            if fields.get("bPlayable") == "1" or fields.get("bAIPlayable") == "1":
                playable.add(fields["Type"])
        biases = self.map_config.starting_civilization_biases
        self.assertTrue(playable)
        self.assertEqual(set(), playable - set(biases))

        bonus_xml = element_tree.parse(example_dir / "CIV4BonusInfos.xml")
        bonus_types = {
            node.text
            for node in bonus_xml.iter()
            if node.tag.rsplit("}", 1)[-1] == "Type"
        }
        referenced_bonuses = set()
        for civilization in playable:
            referenced_bonuses.update(biases[civilization].get("bonuses", {}))
        self.assertEqual(set(), referenced_bonuses - bonus_types)

    def test_iroquois_forest_and_lakota_bison_preferences(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        iroquois = FakePlayer(0, 108)
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        without_forest = self.finder._score_civilization(
            iroquois, center, 0, bonuses, flags, peaks, set()
        )
        self.terrain_map.features.feature_map[center] = 1
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        with_forest = self.finder._score_civilization(
            iroquois, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(20.0, with_forest - without_forest)

        lakota = FakePlayer(0, 106)
        without_bison = self.finder._score_civilization(
            lakota, center, 0, bonuses, flags, peaks, set()
        )
        plots[center].bonus = self.game_context.getInfoTypeForString("BONUS_BISON")
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        with_bison = self.finder._score_civilization(
            lakota, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(20.0, with_bison - without_bison)
        self.finder.bias_bonus_ids["BONUS_BISON"] = -1
        missing_bison = self.finder._score_civilization(
            lakota, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(without_bison, missing_bison)

    def test_new_civilizations_score_distinct_regional_features(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        for civilization, flags, peaks, river in (
            ("ASSYRIA", {}, False, True),
            ("HITTITES", {}, True, False),
            ("SIAM", {"JUNGLE": True}, False, False),
        ):
            player = FakePlayer(
                0,
                self.game_context.getInfoTypeForString("CIVILIZATION_" + civilization),
            )
            plots[center].river = False
            without_feature = self.finder._score_civilization(
                player, center, 0, {}, {}, False, set()
            )
            plots[center].river = river
            with_feature = self.finder._score_civilization(
                player, center, 0, {}, flags, peaks, set()
            )
            self.assertAlmostEqual(20.0, with_feature - without_feature)

    def test_mali_prefers_the_comt_savanna_feature(self):
        self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        player = FakePlayer(
            0, self.game_context.getInfoTypeForString("CIVILIZATION_MALI")
        )
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        without_savanna = self.finder._score_civilization(
            player, center, 0, bonuses, flags, peaks, set()
        )
        self.terrain_map.features.feature_map[center] = 2
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        with_savanna = self.finder._score_civilization(
            player, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(10.0, with_savanna - without_savanna)

    def test_historical_water_preferences_use_center_plot_and_multiplier(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        plot = plots[center]
        for civilization, weight in (
            ("EGYPT", 3),
            ("BABYLON", 2),
            ("MALI", 2),
            ("SUMERIA", 2),
        ):
            player = FakePlayer(
                0,
                self.game_context.getInfoTypeForString("CIVILIZATION_" + civilization),
            )
            plot.river = False
            without_river = self.finder._score_civilization(
                player, center, 0, {}, {}, False, set()
            )
            plot.river = True
            with_river = self.finder._score_civilization(
                player, center, 0, {}, {}, False, set()
            )
            self.assertAlmostEqual(weight * 10.0, with_river - without_river)

    def test_aztec_lake_preference_distinguishes_rivers_and_ocean(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        aztec = FakePlayer(
            0, self.game_context.getInfoTypeForString("CIVILIZATION_AZTEC")
        )
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        without_lake = self.finder._score_civilization(
            aztec, center, 0, bonuses, flags, peaks, set()
        )
        plots[center].river = True
        plots[center].fresh_water = True
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        river = self.finder._score_civilization(
            aztec, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(without_lake, river)

        neighbour = self.map_config.get_index_from_coords(11, 8)
        plots[neighbour].water = True
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        ocean = self.finder._score_civilization(
            aztec, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(without_lake, ocean)
        plots[neighbour].lake = True
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        with_lake = self.finder._score_civilization(
            aztec, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(20.0, with_lake - without_lake)
        self.map_config.starting_civilization_weight_multiplier = 0.0
        self.assertEqual(
            0.0,
            self.finder._score_civilization(
                aztec, center, 0, bonuses, flags, peaks, set()
            ),
        )

    def test_mali_gold_rewards_visible_resources(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        player = FakePlayer(
            0, self.game_context.getInfoTypeForString("CIVILIZATION_MALI")
        )
        without_bonus = self.finder._score_civilization(
            player, center, 0, {}, {}, False, set()
        )
        plots[center].bonus = self.game_context.getInfoTypeForString("BONUS_GOLD")
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        with_bonus = self.finder._score_civilization(
            player, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(20.0, with_bonus - without_bonus)

    def test_lakota_prefers_open_flat_grassland_and_plains_not_horses(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        player = FakePlayer(
            0, self.game_context.getInfoTypeForString("CIVILIZATION_NATIVE_AMERICA")
        )
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        open_score = self.finder._score_civilization(
            player, center, 0, bonuses, flags, peaks, set()
        )
        self.assertEqual(1.0, flags["OPEN_GRASSLAND"])
        horse_score = self.finder._score_civilization(
            player, center, 0, {4: 1}, flags, peaks, set()
        )
        self.assertEqual(open_score, horse_score)

        indices = [
            self.map_config.get_index_from_coords(10 + dx, 8 + dy)
            for dx, dy in self.map_config.starting_city_radius_offsets
        ]
        self.terrain_map.terrain_map[indices[0]] = 2
        self.terrain_map.features.feature_map[indices[1]] = 1
        plots[indices[2]].hills = True
        plots[indices[3]].peak = True
        plots[indices[4]].water = True
        _, bonuses, flags, peaks = self.finder._score_base_plot(center)
        changed_score = self.finder._score_civilization(
            player, center, 0, bonuses, flags, peaks, set()
        )
        self.assertAlmostEqual(17.0 / 21.0, flags["OPEN_GRASSLAND"])
        self.assertAlmostEqual(20.0 * 4.0 / 21.0, open_score - changed_score)

    def test_ethiopian_highlands_penalize_jungle_desert_and_small_islands(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        player = FakePlayer(
            0, self.game_context.getInfoTypeForString("CIVILIZATION_ETHIOPIA")
        )
        clear = self.finder._score_civilization(player, center, 0, {}, {}, True, set())
        jungle = self.finder._score_civilization(
            player, center, 0, {}, {"JUNGLE": True}, True, set()
        )
        desert = self.finder._score_civilization(
            player, center, 0, {}, {"DESERT": True}, True, set()
        )
        min_area = self.map_config.starting_min_area_size
        plots[center]._area.size = min_area
        island = self.finder._score_civilization(player, center, 0, {}, {}, True, set())
        plots[center]._area.size = 3 * min_area
        half_island = self.finder._score_civilization(
            player, center, 0, {}, {}, True, set()
        )
        plots[center]._area.size = 3 * min_area + 1
        far_island = self.finder._score_civilization(
            player, center, 0, {}, {}, True, set()
        )
        self.assertAlmostEqual(20.0, clear - jungle)
        self.assertAlmostEqual(10.0, clear - desert)
        self.assertAlmostEqual(20.0, clear - island)
        self.assertAlmostEqual(10.0, clear - half_island)
        self.assertAlmostEqual(clear, far_island)
        self.map_config.starting_civilization_weight_multiplier = 0.0
        self.assertEqual(
            0.0,
            self.finder._score_civilization(
                player, center, 0, {}, {"JUNGLE": True}, True, set()
            ),
        )

    def test_start_candidates_require_minimum_area(self):
        plots = self.make_finder()
        center = self.map_config.get_index_from_coords(10, 8)
        min_area = self.map_config.starting_min_area_size
        plots[center]._area.size = min_area - 1
        self.assertIsNone(self.finder._score_base_plot(center))
        plots[center]._area.size = min_area
        self.assertIsNotNone(self.finder._score_base_plot(center))

    def test_assigns_human_first_and_keeps_starts_separated(self):
        ai = FakePlayer(0, 101)
        human = FakePlayer(1, 101, human=True)
        plots = self.make_finder(players=[ai, human])

        self.assertTrue(self.finder.assign_starting_plots())
        self.assertEqual(1, len(human.assigned_plots))
        self.assertEqual(1, len(ai.assigned_plots))
        self.assertIsNot(human.assigned_plots[0], ai.assigned_plots[0])
        first = plots.index(human.assigned_plots[0])
        second = plots.index(ai.assigned_plots[0])
        self.assertGreaterEqual(self.finder._distance(first, second), 10.0)

    def test_old_world_only_keeps_starts_out_of_the_new_world(self):
        ai = FakePlayer(0, 101)
        plots = self.make_finder(players=[ai])
        self.map_config.start_in_old_world_only = True
        self.elevation_map.coast_continent_id = [
            1 if self.map_config.get_coords_from_index(index)[0] < 14 else 0
            for index in range(self.map_config.num_plots)
        ]
        self.elevation_map.new_world_id = 1

        self.assertTrue(self.finder.assign_starting_plots())

        x, _ = self.map_config.get_coords_from_index(plots.index(ai.assigned_plots[0]))
        self.assertGreaterEqual(x, 14)

    def test_old_world_only_falls_back_when_too_few_old_world_starts(self):
        ai = FakePlayer(0, 101)
        human = FakePlayer(1, 101, human=True)
        self.make_finder(players=[ai, human])
        self.map_config.start_in_old_world_only = True
        self.elevation_map.coast_continent_id = [1] * self.map_config.num_plots
        self.elevation_map.coast_continent_id[0] = 0
        self.elevation_map.new_world_id = 1

        self.assertTrue(self.finder.assign_starting_plots())
        self.assertEqual(1, len(ai.assigned_plots))
        self.assertEqual(1, len(human.assigned_plots))

    def test_best_scored_tile_prefers_high_score_then_lowest_index(self):
        self.make_finder()

        chosen = self.finder._best_scored_tile([(7, 10.0), (4, 10.0), (1, 9.0)])

        self.assertEqual(4, chosen)


if __name__ == "__main__":
    unittest.main()
