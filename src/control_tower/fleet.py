"""Parcel CSP with explicit trips, MRV forward checking and min-conflicts."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from random import Random
from time import perf_counter


@dataclass(frozen=True)
class Parcel:
    identifier: int
    destination: tuple[int, int]
    kind: str
    earliest: int
    latest: int


class FleetProblem:
    """Each value assigns one parcel to a vehicle and slot.

    A slot has 300 travel-cost time units. Active vehicles occupy one depot bay
    for that slot. Each vehicle reloads between trips of at most capacity parcels.
    Trips return to the depot. Parcels are served in identifier order within each
    vehicle/slot. Wind is forbidden while a fragile parcel remains on board,
    providing the additional constraint from the assigned Wind Drift twist.
    """

    def __init__(self, world, settings, parcels, *, slot_units=300):
        from src.control_tower.routing import Router
        from src.planning.search import Limits, PlanOptions

        if type(slot_units) is not int or slot_units <= 0:
            raise ValueError("Slot duration must be a positive integer")
        self.world, self.settings = world, settings
        self.parcels = tuple(parcels)
        if any(type(p.identifier) is not int or p.identifier < 0 for p in self.parcels):
            raise ValueError("Parcel identifiers must be nonnegative integers")
        if len({p.identifier for p in self.parcels}) != len(self.parcels):
            raise ValueError("Parcel identifiers must be unique")
        for name in ('vehicle_capacity', 'charging_bays', 'horizon_slots'):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f'{name} must be a positive integer')
        self.by_id = {p.identifier: p for p in self.parcels}
        self.slot_units = slot_units
        self.domains = {}
        for parcel in self.parcels:
            if not 0 <= parcel.earliest <= parcel.latest < settings['horizon_slots']:
                raise ValueError("Parcel window is outside the scheduling horizon")
            self.domains[parcel.identifier] = tuple(
                (vehicle, slot)
                for slot in range(parcel.earliest, parcel.latest + 1)
                for vehicle, capabilities in enumerate(settings['vehicle_capabilities'])
                if parcel.kind in capabilities)
        # Use an immutable world snapshot. Do not share cached distances after edits.
        router = Router(world)
        self.legs = {}
        points = sorted({world.start, *(p.destination for p in self.parcels)})
        for fragile in (False, True):
            options = PlanOptions()
            # Fragile wind restriction is applied by a routing view below.
            view = router
            if fragile:
                view = Router(NoWindWorld(world))
            for origin in points:
                for target in points:
                    self.legs[origin, target, fragile] = view.cost(
                        origin, target, options=options, limits=Limits(max_seconds=5))

    def trips(self, assignments):
        groups = defaultdict(list)
        for identifier, value in assignments.items():
            groups[value].append(self.by_id[identifier])
        result = []
        capacity = self.settings['vehicle_capacity']
        for (vehicle, slot), parcels in sorted(groups.items()):
            batches = defaultdict(list)
            # Stable batches preserve monotonic travel costs during forward
            # checking. Inserting a parcel cannot repack earlier trips.
            for parcel in sorted(parcels, key=lambda p: p.identifier):
                batches[parcel.identifier // capacity].append(parcel)
            for batch in batches.values():
                position, total = self.world.start, 0
                fragile_left = sum(p.kind == 'fragile' for p in batch)
                for parcel in batch:
                    total += self.legs[position, parcel.destination, bool(fragile_left)]
                    position = parcel.destination
                    fragile_left -= parcel.kind == 'fragile'
                total += self.legs[position, self.world.start, False]
                result.append(dict(vehicle=vehicle, slot=slot,
                                   parcels=[p.identifier for p in batch], cost=total))
        return result

    def conflicts(self, assignments):
        """Return violated constraints and the responsible parcel identifiers."""
        conflicts = []
        groups = defaultdict(list)
        for identifier, value in assignments.items():
            if identifier not in self.by_id:
                raise ValueError("Unknown parcel identifier")
            if value not in self.domains[identifier]:
                conflicts.append((identifier,))
            groups[value].append(identifier)
        slots = defaultdict(list)
        for (vehicle, slot), identifiers in groups.items():
            slots[slot].extend(identifiers)
        for slot, identifiers in slots.items():
            active = {assignments[i][0] for i in identifiers}
            if len(active) > self.settings['charging_bays']:
                conflicts.append(tuple(identifiers))
        totals = defaultdict(float)
        for trip in self.trips(assignments):
            totals[trip['vehicle'], trip['slot']] += trip['cost']
        for key, total in totals.items():
            if not isfinite(total) or total > self.slot_units:
                conflicts.append(tuple(groups[key]))
        return conflicts

    def validate(self, assignments):
        return set(assignments) == set(self.by_id) and not self.conflicts(assignments)

    def penalty(self, assignments):
        """Magnitude gives local search a gradient inside an overloaded slot."""
        active = defaultdict(set)
        penalty = 0
        for identifier, (vehicle, slot) in assignments.items():
            penalty += 100 * ((vehicle, slot) not in self.domains[identifier])
            active[slot].add(vehicle)
        penalty += sum(100 * max(0, len(vehicles) - self.settings['charging_bays'])
                       for vehicles in active.values())
        totals = defaultdict(float)
        for trip in self.trips(assignments):
            totals[trip['vehicle'], trip['slot']] += trip['cost']
        return penalty + sum(max(0, total - self.slot_units) / self.slot_units
                             for total in totals.values())


class NoWindWorld:
    """Restrict movement through the same interface consumed by the OEL planner."""

    def __init__(self, world):
        self.world = world
        self.moves = {cell: tuple(move for move in moves if move.action != 'ride_wind')
                      for cell, moves in world.moves.items()}

    def __getattr__(self, name):
        return getattr(self.world, name)

    def resolve_moves(self, position, occupied=()):
        return (move for move in self.world.resolve_moves(position, occupied)
                if move.action != 'ride_wind')


def generate_parcels(world, settings, count, seed=0):
    """Reproducible synthetic demand at the five official delivery addresses."""
    rng = Random(seed)
    classes = ['standard', *settings['special_parcel_classes']]
    width = settings['time_window_width_slots']
    parcels = []
    for identifier in range(count):
        earliest = rng.randrange(settings['horizon_slots'] - width + 1)
        parcels.append(Parcel(identifier, rng.choice(world.stops), rng.choice(classes),
                              earliest, earliest + width - 1))
    return parcels


def backtracking(problem, *, seconds=10, max_assignments=100000):
    """MRV selects the smallest remaining domain. Forward checking prunes it."""
    if not isfinite(seconds) or seconds < 0 or max_assignments < 1:
        raise ValueError('Expected a finite nonnegative time limit and positive assignment bound')
    started = perf_counter()
    assignments = {}
    tried = 0
    limited = False

    def visit(domains):
        nonlocal tried, limited
        if perf_counter() - started >= seconds or tried >= max_assignments:
            limited = True
            return None
        if not domains:
            return dict(assignments)
        identifier = min(domains, key=lambda key: (len(domains[key]), key))
        # Reuse an active vehicle/slot first to conserve depot bays.
        active = set(assignments.values())
        values = sorted(domains[identifier], key=lambda value: (value not in active, value))
        for value in values:
            tried += 1
            assignments[identifier] = value
            if not problem.conflicts(assignments):
                remaining = {}
                for other, candidates in domains.items():
                    if other == identifier:
                        continue
                    legal = []
                    for candidate in candidates:
                        if perf_counter() - started >= seconds:
                            limited = True
                            assignments.pop(identifier)
                            return None
                        trial = dict(assignments)
                        trial[other] = candidate
                        if not problem.conflicts(trial):
                            legal.append(candidate)
                    remaining[other] = legal
                    if not legal:
                        break
                else:
                    solution = visit(remaining)
                    if solution is not None:
                        return solution
            assignments.pop(identifier)
            if limited:
                return None
        return None

    solution = visit(problem.domains)
    return dict(method='mrv_forward_checking', status='solved' if solution is not None
                else 'limit' if limited else 'infeasible', assignments=solution or {},
                assignments_tried=tried, seconds=perf_counter() - started)


def min_conflicts(problem, *, seed=0, seconds=10, max_steps=10000):
    """Repair a randomly chosen conflicted parcel with a minimum-conflict value."""
    if not isfinite(seconds) or seconds < 0 or max_steps < 1:
        raise ValueError('Expected a finite nonnegative time limit and positive step bound')
    rng = Random(seed)
    started = perf_counter()
    if any(not domain for domain in problem.domains.values()):
        return dict(method='min_conflicts', status='infeasible', assignments={},
                    assignments_tried=0, seconds=perf_counter() - started)
    assignments = {key: rng.choice(domain) for key, domain in problem.domains.items()}
    tried = 0
    for step in range(max_steps):
        conflicts = problem.conflicts(assignments)
        if not conflicts:
            return dict(method='min_conflicts', status='solved', assignments=assignments,
                        assignments_tried=tried, seconds=perf_counter() - started)
        if perf_counter() - started >= seconds:
            break
        identifier = rng.choice(sorted({key for conflict in conflicts for key in conflict}))
        best, candidates = float('inf'), []
        for value in problem.domains[identifier]:
            assignments[identifier] = value
            count = problem.penalty(assignments)
            tried += 1
            if count < best:
                best, candidates = count, [value]
            elif count == best:
                candidates.append(value)
        assignments[identifier] = rng.choice(candidates)
        # Occasional seeded random movement helps escape flat local minima.
        if step % 50 == 49:
            assignments[identifier] = rng.choice(problem.domains[identifier])
    return dict(method='min_conflicts', status='limit', assignments=assignments,
                assignments_tried=tried, seconds=perf_counter() - started,
                remaining_conflicts=len(problem.conflicts(assignments)))
