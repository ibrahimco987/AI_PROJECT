"""Count-fitted binary Bayesian network and spatial road-risk costs."""

from itertools import product
from importlib.metadata import version
import json
from random import Random

import numpy as np

from src.control_tower.routing import Router
from src.world.model import CARDINAL, Move, Transition


PARENTS = {
    'weather': (), 'rush_hour': (), 'driver_fatigue': (), 'public_event': (),
    'congestion': ('weather', 'rush_hour', 'public_event'),
    'delay': ('weather', 'congestion', 'driver_fatigue'),
}


def simulate_training(world, count=2400, seed=370):
    """Execute delivery legs with contextual slips, congestion and fatigue pauses.

    Context probabilities define a synthetic data-generating experiment. The
    fitted CPDs are estimated from its recorded outcomes, never hand-entered.
    """
    if count < 2000:
        raise ValueError('At least 2000 simulations are required')
    router, rng = Router(world), Random(seed)
    reference = {goal: router.plan(world.start, [goal]) for goal in world.stops}
    records = []
    for index in range(count):
        weather, rush, fatigue, event = (int(rng.random() < p) for p in (.3, .4, .25, .2))
        congestion_probability = 1 - .95 * (.35 if weather else 1) * (.3 if rush else 1) * (.2 if event else 1)
        congestion = int(rng.random() < congestion_probability)
        goal = world.stops[index % len(world.stops)]
        intended = reference[goal]
        position, elapsed, slips, replans, steps = world.start, 0., 0, 0, 0
        route = list(intended.route)
        while position != goal and steps < 200:
            if not route:
                proposal = router.plan(position, [goal])
                replans += 1
                if proposal.status != 'solved':
                    break
                route = list(proposal.route)
            expected = route.pop(0)
            action = expected.action
            legal = {move.action: move for move in world.moves[position]}
            if action not in legal:
                route = []
                continue
            move = legal[action]
            if action not in ('teleport',) and rng.random() < min(.8, .2 + .15 * weather):
                direction = 'east' if action == 'ride_wind' else action
                directions = [name for name, _ in CARDINAL]
                slipped = directions[(directions.index(direction) + rng.choice((-1, 1))) % 4]
                move = legal.get(slipped)
                slips += 1
                route = []
            if move is None:
                elapsed += 1
            else:
                position = move.landing
                elapsed += move.base_cost * (1 + .8 * congestion)
                if fatigue and rng.random() < .35:
                    elapsed += 4
            steps += 1
        records.append(dict(weather=weather, rush_hour=rush, driver_fatigue=fatigue,
            public_event=event, congestion=congestion,
            delay=int(position != goal or elapsed > 1.5 * intended.cost),
            elapsed=elapsed, reference_cost=intended.cost, slips=slips, replans=replans,
            steps=steps, reached=position == goal))
    return records


class RiskModel:
    def __init__(self, tables):
        self.tables = tables
        self._inference = None
        self._cache = {}
        self.inference_backend = 'pgmpy'
        self.backend_error = None

    @classmethod
    def fit(cls, records):
        tables = {}
        for node, parents in PARENTS.items():
            rows = []
            for states in product((0, 1), repeat=len(parents)):
                selected = [row for row in records if all(row[p] == s for p, s in zip(parents, states))]
                ones = sum(row[node] for row in selected)
                rows.append(dict(parents=list(states), observations=len(selected), ones=ones,
                                 probability=(ones + 1) / (len(selected) + 2)))
            tables[node] = rows
        return cls(tables)

    def network(self):
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.factors.discrete import TabularCPD
        network = DiscreteBayesianNetwork([(p, node) for node, parents in PARENTS.items() for p in parents])
        network.add_nodes_from(PARENTS)
        for node, parents in PARENTS.items():
            probabilities = [row['probability'] for row in self.tables[node]]
            kwargs = dict(evidence=list(parents), evidence_card=[2] * len(parents)) if parents else {}
            network.add_cpds(TabularCPD(node, 2, [[1-p for p in probabilities], probabilities], **kwargs))
        network.check_model()
        return network

    def validate_query(self, target, evidence):
        if target not in PARENTS or not isinstance(evidence, dict):
            raise ValueError('Query requires a known node and an evidence object')
        if target in evidence:
            raise ValueError('The query target must be separate from the evidence')
        if any(node not in PARENTS or type(value) is not int or value not in (0, 1)
               for node, value in evidence.items()):
            raise ValueError('Evidence must map known nodes to binary integers')

    def query_pgmpy(self, target='delay', evidence=None):
        from pgmpy.inference import VariableElimination
        evidence = {} if evidence is None else evidence
        self.validate_query(target, evidence)
        if self._inference is None:
            self._inference = VariableElimination(self.network())
        return float(self._inference.query([target], evidence=evidence, show_progress=False).values[1])

    def query(self, target='delay', evidence=None):
        evidence = {} if evidence is None else evidence
        self.validate_query(target, evidence)
        key = (target, tuple(sorted(evidence.items())))
        if key not in self._cache:
            if self.inference_backend == 'pgmpy':
                try:
                    self._cache[key] = self.query_pgmpy(target, evidence)
                    return self._cache[key]
                except (ImportError, OSError, AttributeError) as error:
                    self.inference_backend = 'exact_enumeration'
                    self.backend_error = str(error)
            # Sum the 64 complete assignments. This fallback keeps the dashboard
            # usable on machines where Windows blocks a numerical dependency.
            denominator = numerator = 0.
            for states in product((0, 1), repeat=len(PARENTS)):
                row = dict(zip(PARENTS, states))
                if any(row[node] != value for node, value in evidence.items()):
                    continue
                joint = 1.
                for node, parents in PARENTS.items():
                    index = 0
                    for parent in parents:
                        index = 2 * index + row[parent]
                    probability = self.tables[node][index]['probability']
                    joint *= probability if row[node] else 1-probability
                denominator += joint
                numerator += joint * row[target]
            self._cache[key] = numerator / denominator
        return self._cache[key]

    def rejection(self, target, evidence, samples, seed=0):
        self.validate_query(target, evidence)
        if type(samples) is not int or samples < 1:
            raise ValueError('Sample count must be positive')
        rng, accepted, ones = Random(seed), 0, 0
        for _ in range(samples):
            row = {}
            for node, parents in PARENTS.items():
                index = 0
                for parent in parents:
                    index = 2 * index + row[parent]
                row[node] = int(rng.random() < self.tables[node][index]['probability'])
            if all(row[node] == state for node, state in evidence.items()):
                accepted += 1
                ones += row[target]
        return dict(probability=ones/accepted if accepted else None, accepted=accepted,
                    generated=samples)

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text(encoding='utf-8'))['tables'])


class RoadWorld:
    """Immutable movement snapshot with closures and optional fractional weights."""

    def __init__(self, world, *, blocked=(), model=None, evidence=None, risk_lambda=1.29):
        self.world = world
        self.blocked = frozenset(blocked)
        self.model, self.evidence, self.risk_lambda = model, evidence or {}, risk_lambda
        if risk_lambda < 0 or not np.isfinite(risk_lambda):
            raise ValueError('Risk weight must be finite and nonnegative')
        self.moves = {cell: tuple(self.resolve_moves(cell)) for cell in world.moves
                      if cell not in self.blocked}

    def __getattr__(self, name):
        return getattr(self.world, name)

    def open_cell(self, cell, occupied=()):
        return cell not in self.blocked and self.world.open_cell(cell, occupied)

    def probability(self, cell):
        evidence = dict(self.evidence)
        # Observed congestion is spatial: an eastern corridor and central event zone.
        row, col = cell
        exposed = col >= len(self.board[0]) // 2 or (bool(evidence.get('public_event')) and 6 <= row <= 12)
        evidence['congestion'] = int(bool(evidence.get('congestion', 1)) and exposed)
        return self.model.query('delay', evidence) if self.model else 0.

    def resolve_moves(self, position, occupied=()):
        for move in self.world.resolve_moves(position, occupied):
            if any(cell in self.blocked for cell in move.entered):
                continue
            multiplier = 1 + self.risk_lambda * self.probability(move.landing)
            yield Move(move.action, move.landing, move.entered, move.base_cost * multiplier)

    def successors(self, state, *, first_stop=None, avoid=(), occupied=()):
        position, mask = state
        for move in self.resolve_moves(position, occupied):
            if any(self.board[r][c] in avoid for r, c in move.entered):
                continue
            bit = self.stop_bits.get(move.landing, 0)
            if first_stop and not mask & (1 << (first_stop - 1)) and bit != 1 << (first_stop - 1):
                bit = 0
            yield Transition(move.action, (move.landing, mask | bit),
                             move.base_cost + self.fragile_landing_surcharge(move.landing, mask), move.entered)


def verify_pgmpy(model):
    """Cross-check genuine variable elimination against every binary query case."""
    reference = RiskModel(model.tables)
    reference.inference_backend = 'exact_enumeration'
    checked, maximum_error = 0, 0.
    for target in PARENTS:
        others = [node for node in PARENTS if node != target]
        for states in product((None, 0, 1), repeat=len(others)):
            evidence = {node: state for node, state in zip(others, states) if state is not None}
            exact = model.query_pgmpy(target, evidence)
            error = abs(exact - reference.query(target, evidence))
            if error > 1e-12:
                raise RuntimeError(f'pgmpy verification failed for {target} with {evidence}')
            maximum_error = max(maximum_error, error)
            checked += 1
    return dict(inference_class='pgmpy.inference.VariableElimination',
                query_cases=checked, max_absolute_error=maximum_error, tolerance=1e-12,
                versions={name: version(name) for name in ('pgmpy', 'torch', 'pyro-ppl', 'numpy')})


def evaluate_risk(world, records):
    model = RiskModel.fit(records)
    questions = [('delay', {'weather': 1, 'rush_hour': 1}),
                 ('weather', {'congestion': 1}),
                 ('weather', {'congestion': 1, 'rush_hour': 1})]
    queries = []
    for target, evidence in questions:
        # Assessment evidence must execute the required library backend.
        exact = model.query_pgmpy(target, evidence)
        queries.append(dict(target=target, evidence=evidence, exact=exact,
                            sampling={str(n): model.rejection(target, evidence, n, seed=42)
                                      for n in (1000, 100000)}))
    verification = verify_pgmpy(model)
    risk_world = RoadWorld(world, model=model,
                          evidence={'weather': 1, 'rush_hour': 1, 'public_event': 1})
    candidates = [world.start, *world.stops, *sorted(world.component)[::12]]
    change = None
    for goal in candidates:
        base = Router(world).plan(world.start, [goal])
        aware = Router(risk_world).plan(world.start, [goal])
        if base.status == aware.status == 'solved' and [s.action for s in base.route] != [s.action for s in aware.route]:
            change = dict(start=world.start, goal=goal, base_cost=base.cost, risk_cost=aware.cost,
                          base_actions=[s.action for s in base.route],
                          risk_actions=[s.action for s in aware.route])
            break
    if change is None:
        raise RuntimeError('No route-change example was found')
    return model, dict(tables=model.tables, parents=PARENTS, simulations=records,
                        count=len(records), seed=370, smoothing='Laplace add-one',
                        queries=queries, route_change=change,
                        inference_backend=model.inference_backend, backend_error=model.backend_error,
                        pgmpy_verification=verification)
