"""Protect fractional costs, causal inference and tool validation boundaries."""

import unittest
from unittest.mock import patch

import numpy as np

from src.control_tower.dispatcher import TowerTools, dispatch, tower_model
from src.dispatcher.dispatcher import ModelError
from src.control_tower.fleet import NoWindWorld
from src.control_tower.risk import PARENTS, RiskModel, RoadWorld, verify_pgmpy
from src.control_tower.routing import Router
from src.world.model import TwistSettings, World


def independent_model():
    from itertools import product
    tables = {node: [dict(parents=list(states), probability=.3)
              for states in product((0, 1), repeat=len(parents))] for node, parents in PARENTS.items()}
    model = RiskModel(tables)
    model.inference_backend = 'exact_enumeration'
    return model


class SemesterTests(unittest.TestCase):
    def test_pgmpy_variable_elimination_matches_all_evidence_cases(self):
        model = independent_model()
        model.inference_backend = 'pgmpy'
        verification = verify_pgmpy(model)
        self.assertEqual(verification['query_cases'], 1458)
        self.assertLessEqual(verification['max_absolute_error'], 1e-12)
        self.assertAlmostEqual(model.query('delay', {'weather': 1}), .3)
        self.assertEqual(model.inference_backend, 'pgmpy')
        self.assertIsNone(model.backend_error)

    def test_incompatible_pgmpy_dependency_uses_labelled_fallback(self):
        model = independent_model()
        model.inference_backend = 'pgmpy'
        with patch.object(model, 'query_pgmpy', side_effect=AttributeError('torch.jit.script unavailable')):
            self.assertAlmostEqual(model.query('delay'), .3)
        self.assertEqual(model.inference_backend, 'exact_enumeration')
        self.assertIn('torch.jit.script', model.backend_error)

    def test_lm_studio_identifier_and_embedding_rejection(self):
        with patch('src.control_tower.dispatcher.LocalModel') as factory:
            client = factory.return_value
            client.request.return_value = {'data': [{'id': 'qwen/qwen3-4b-2507'}]}
            self.assertIs(tower_model(), client)
            self.assertEqual(client.model_id, 'qwen/qwen3-4b-2507')
            client.request.return_value = {'data': [{'id': 'text-embedding-nomic-embed-text-v1.5'}]}
            with self.assertRaises(ModelError):
                tower_model()

    def test_exact_inference_and_rejection(self):
        model = independent_model()
        self.assertAlmostEqual(model.query('delay', {'weather': 1}), .3)
        sample = model.rejection('delay', {'weather': 1}, 10000)
        self.assertAlmostEqual(sample['probability'], .3, delta=.04)
        with self.assertRaises(ValueError):
            model.query('delay', {'invented_cause': 1})

    def test_fractional_risk_cost_matches_ucs_and_occupied_wind(self):
        world = World(np.array([[0, 1, 0], [0, 0, 0]]), (1, 3, 5, 8),
                      (0, 0), ((0, 2),), TwistSettings(False, True, False))
        aware = RoadWorld(world, model=independent_model())
        router = Router(aware)
        self.assertAlmostEqual(router.cost((0, 0), (0, 2)), 1.387)
        self.assertEqual(router.cost((0, 0), (0, 2)), router.cost((0, 0), (0, 2), algorithm='ucs'))
        self.assertNotIn('ride_wind', [m.action for m in NoWindWorld(world).resolve_moves((0, 0), ((1, 0),))])
        closed = RoadWorld(world, blocked=[(0, 1)])
        self.assertNotIn('ride_wind', [m.action for m in closed.moves[(0, 0)]])

    def test_tool_validation_precedes_execution(self):
        from src.world.model import load_official
        world, _ = load_official()
        tools = TowerTools(world, dict(horizon_slots=10), independent_model())
        class FakeModel:
            def complete(self, *args, **kwargs):
                return {'choices': [{'finish_reason': 'tool_calls', 'message': {'content': None,
                    'tool_calls': [{'id': 'test', 'type': 'function', 'function':
                    {'name': 'plan_route', 'arguments': '{"stop":99}'}}]}}]}
        with patch.object(tools, 'invoke') as invoke:
            trace = dispatch('Plan stop 99', tools, FakeModel())
            self.assertEqual(trace['status'], 'validation_error')
            invoke.assert_not_called()
        with self.assertRaises(ValueError):
            tools.validate('simulate', {'seed': True})


if __name__ == '__main__':
    unittest.main()
