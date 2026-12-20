"""Small schedules with independently checkable travel and depot constraints."""

from dataclasses import replace
import unittest

import numpy as np

from src.control_tower.fleet import FleetProblem, Parcel, backtracking, min_conflicts
from src.world.model import TwistSettings, World


class FleetTests(unittest.TestCase):
    def setUp(self):
        self.world = World(np.array([[0, 1, 0]]), (1, 3, 5, 8), (0, 0), ((0, 2),),
                           TwistSettings(False, True, False))
        self.settings = dict(horizon_slots=2, vehicle_capacity=2, charging_bays=1,
                             vehicle_capabilities=[['standard'], ['standard', 'fragile']])

    def test_both_solvers_and_multiple_trips(self):
        parcels = [Parcel(i, (0, 2), 'standard', 0, 1) for i in range(6)]
        problem = FleetProblem(self.world, self.settings, parcels, slot_units=100)
        for solver in (backtracking, min_conflicts):
            result = solver(problem, seconds=2)
            self.assertEqual(result['status'], 'solved')
            self.assertTrue(problem.validate(result['assignments']))
            self.assertTrue(all(len(t['parcels']) <= 2 for t in problem.trips(result['assignments'])))

    def test_wind_constraint_changes_travel_time(self):
        parcel = Parcel(0, (0, 2), 'fragile', 0, 0)
        problem = FleetProblem(self.world, self.settings, [parcel], slot_units=7)
        self.assertEqual(problem.legs[(0, 0), (0, 2), False], 1)
        self.assertEqual(problem.legs[(0, 0), (0, 2), True], 4)
        self.assertFalse(problem.validate({0: (0, 0)}))  # incompatible vehicle
        self.assertFalse(problem.validate({0: (1, 1)}))  # outside time window
        self.assertFalse(problem.validate({0: (1, 0)}))  # round trip costs 8

    def test_depot_and_infeasible_capabilities(self):
        parcels = [Parcel(i, (0, 2), 'standard', 0, 1) for i in range(2)]
        problem = FleetProblem(self.world, self.settings, parcels)
        self.assertFalse(problem.validate({0: (0, 0), 1: (1, 0)}))
        impossible = FleetProblem(self.world, self.settings,
                                   [replace(parcels[0], kind='hazmat')])
        for solver in (backtracking, min_conflicts):
            self.assertEqual(solver(impossible)['status'], 'infeasible')


if __name__ == '__main__':
    unittest.main()
