"""Reproduce the semester rival and fleet milestones with stamped raw records."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from math import sqrt
from pathlib import Path
from statistics import mean

from src.adversarial.game import WEIGHT_CANDIDATES
from src.control_tower.fleet import FleetProblem, backtracking, generate_parcels, min_conflicts
from src.evaluation.phase3 import pruning_pilot
from src.evaluation.stamping import output_label
from src.simulation.episode import SimulationConfig, simulate
from src.world.model import ROOT, load_official


def wilson(successes, count):
    if not count:
        return None
    z = 1.959963984540054
    rate = successes / count
    denominator = 1 + z * z / count
    centre = (rate + z * z / (2 * count)) / denominator
    radius = z * sqrt(rate * (1 - rate) / count + z * z / (4 * count * count)) / denominator
    return [centre - radius, centre + radius]


def save(name, result):
    folder = ROOT / 'experiments/output/semester'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{name}.json'
    # Replace only after the complete JSON has been written.
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(target)
    print(f'Saved {target}', flush=True)


def rival(world, label, games):
    if games < 30:
        raise ValueError('The assessed rival evaluation requires at least 30 games')
    config = SimulationConfig(game_seconds=60, search_seconds=5, rival_depth=5)
    # Tuning seeds are disjoint from the subsequent evaluation seeds.
    tuning = {}
    for name, weights in WEIGHT_CANDIDATES.items():
        records = [simulate(world, replace(config, seed=seed, player_weights=weights))
                   for seed in range(1000, 1003)]
        tuning[name] = dict(weights=weights._asdict(), records=records,
                            wins=sum(r['outcome'] == 'win' for r in records))
    chosen = max(tuning, key=lambda name: (tuning[name]['wins'],
                 -sum(r['travel_cost'] for r in tuning[name]['records'])))
    result = dict(stamp=label, instance_id='eb47ac61', selected_weights=chosen,
                  tuning=tuning, pruning=pruning_pilot(world, seconds=30), games=[])
    for seed in range(games):
        record = simulate(world, replace(config, seed=seed,
                          player_weights=WEIGHT_CANDIDATES[chosen]))
        result['games'].append(record)
        save('rival', result)
        print(f"Game {seed + 1}/{games}: {record['status']} {record['outcome']}", flush=True)
    counts = Counter(r['outcome'] for r in result['games'] if r['status'] == 'completed')
    completed = sum(counts.values())
    result['summary'] = dict(attempted=games, completed=completed,
        failures=games-completed, outcomes={name: dict(count=counts[name],
        rate=counts[name]/completed if completed else None,
        interval95=wilson(counts[name], completed)) for name in ('win', 'draw', 'loss')},
        mean_replans=mean(sum(r['replans'].values())-r['replans']['initial']
                          for r in result['games']))
    save('rival', result)


def fleet(world, label, seconds, slot_units=300):
    settings = json.loads((ROOT / 'config/project.json').read_text())['project_extension']
    result = dict(stamp=label, instance_id='eb47ac61', seed=42, slot_units=slot_units, cases=[])
    for workload, count in [('daily', settings['parcels_per_day']),
                            ('stress', settings['stress_test_parcels'])]:
        parcels = generate_parcels(world, settings, count, seed=42)
        problem = FleetProblem(world, settings, parcels, slot_units=slot_units)
        case = dict(workload=workload, parcels=[asdict(p) for p in parcels], runs=[])
        for solver in (backtracking, min_conflicts):
            run = solver(problem, seconds=seconds)
            if run['status'] == 'solved' and not problem.validate(run['assignments']):
                raise RuntimeError('Solver returned a schedule that violates the constraints')
            run['verified'] = problem.validate(run['assignments'])
            run['trips'] = problem.trips(run['assignments'])
            case['runs'].append(run)
            print(f"{workload}: {run['method']} {run['status']}, "
                  f"{run['assignments_tried']} assignments", flush=True)
        result['cases'].append(case)
        save('fleet' if slot_units == 300 else f'fleet_{slot_units}', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('milestone', choices=('rival', 'fleet', 'all'))
    parser.add_argument('--games', type=int, default=30)
    parser.add_argument('--solver-seconds', type=float, default=15)
    parser.add_argument('--slot-units', type=int, default=300)
    args = parser.parse_args()
    label = output_label(False)
    print(label, flush=True)
    world, _ = load_official()
    if args.milestone in ('fleet', 'all'):
        fleet(world, label, args.solver_seconds, args.slot_units)
    if args.milestone in ('rival', 'all'):
        rival(world, label, args.games)


if __name__ == '__main__':
    main()
