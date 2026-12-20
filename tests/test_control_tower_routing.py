"""Regression checks for arbitrary goals and unchanged OEL movement rules."""

import unittest
from math import inf

import numpy as np

from src.control_tower.routing import Router, RoutingWorld
from src.planning.search import Limits, plan, replay
from src.world.model import TwistSettings, World, load_official


class ProjectRoutingTests(unittest.TestCase):
    def test_official_five_stop_task_preserves_oel_cost(self):
        world, _ = load_official()
        expected = plan(world, "ucs", measure_memory=False)
        actual = Router(world).plan(world.start, world.stops,
                                    fragile_destination=world.stops[1])
        self.assertEqual(expected.status, "solved")
        self.assertEqual(actual.status, "solved")
        self.assertEqual(actual.cost, expected.cost)

    def test_arbitrary_goal_matches_ucs_and_replays(self):
        world, _ = load_official()
        goal = next(cell for cell in world.component
                    if cell not in world.stops and cell != world.start)
        router = Router(world)
        result = router.plan(world.start, [goal])
        request = RoutingWorld(world, world.start, [goal])
        reference = plan(request, "ucs", measure_memory=False)
        self.assertEqual(result.status, "solved")
        self.assertEqual(result.cost, reference.cost)
        _, final, total = replay(request, (world.start, 0),
                                 [step.action for step in result.route])
        self.assertEqual(final, (goal, 1))
        self.assertEqual(total, result.cost)
        self.assertEqual(request.endpoints, world.endpoints)

    def test_directed_cost_and_same_cell(self):
        world = World(np.array([[0, 1, 0]]), (1, 3, 5, 8), (0, 0), ((0, 2),),
                      TwistSettings(False, False, False))
        router = Router(world)
        self.assertEqual(router.cost((0, 0), (0, 1)), 3)
        self.assertEqual(router.cost((0, 1), (0, 0)), 1)
        self.assertEqual(router.cost((0, 1), (0, 1)), 0)
        self.assertEqual(router.plan((0, 0), []).cost, 0)

    def test_unreachable_and_timeout_are_distinct(self):
        world = World(np.array([[0, 0, -1, 0]]), (1, 3, 5, 8), (0, 0), ((0, 1),),
                      TwistSettings(False, False, False))
        router = Router(world)
        self.assertEqual(router.cost((0, 0), (0, 3)), inf)
        with self.assertRaises(ValueError):
            router.cost((0, 0), (0, 1), limits=Limits(max_seconds=0))
        with self.assertRaises(ValueError):
            router.cost((0, 0), (0, 2))

    def test_fragile_destination_and_duplicate_goals(self):
        world = World(np.array([[0, 2, 0]]), (1, 3, 5, 8), (0, 0), ((0, 2),),
                      TwistSettings(False, False, False))
        router = Router(world)
        result = router.plan((0, 0), [(0, 2), (0, 2)], fragile_destination=(0, 2))
        self.assertEqual(result.cost, 10)
        self.assertEqual(router.cost((0, 0), (0, 2)), 6)


if __name__ == "__main__":
    unittest.main()
