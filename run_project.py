"""One-command reproduction of the semester project, raw evidence and report."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from scipy.stats import sem, t

from prepare_project import prepare
from semester_evaluate import fleet, rival, save
from src.control_tower.daily import simulate_day
from src.control_tower.dispatcher import REQUESTS, TowerTools, dispatch
from src.control_tower.risk import RiskModel, evaluate_risk, simulate_training
from src.evaluation.stamping import output_label
from src.world.model import ROOT, load_official


def interval(values):
    average = mean(values)
    radius = float(t.ppf(.975, len(values)-1)*sem(values)) if len(set(values)) > 1 else 0.
    return dict(mean=average, interval95=[average-radius, average+radius], n=len(values))


def run(days=10, fresh=False, refresh_dispatcher=False, refresh_risk=False):
    prepare()
    label = output_label(False)
    world, _ = load_official()
    settings = json.loads((ROOT/'config/project.json').read_text())['project_extension']
    folder = ROOT/'experiments/output/semester'
    risk_file = folder/'risk.json'
    saved_risk = json.loads(risk_file.read_text()) if risk_file.exists() else None
    if fresh or refresh_risk or saved_risk is None or not saved_risk.get('pgmpy_verification'):
        observations = saved_risk['simulations'] if saved_risk and not fresh else simulate_training(world)
        _, result = evaluate_risk(world, observations)
        save('risk', dict(stamp=label, **result))
    model = RiskModel.load(folder/'risk.json')
    if fresh or not (folder/'fleet.json').exists():
        fleet(world, label, 15)
    if fresh or not (folder/'fleet_600.json').exists():
        fleet(world, label, 15, 600)
    if fresh or not (folder/'rival.json').exists():
        rival(world, label, 30)
    records = []
    for seed in range(days):
        for configuration in ('C0', 'C1', 'C2'):
            checkpoint = folder/f'day_{seed}_{configuration}.json'
            if fresh or not checkpoint.exists():
                result = simulate_day(world, settings, model, seed=seed, configuration=configuration)
                save(checkpoint.stem, dict(stamp=label, **result))
            records.append(json.loads(checkpoint.read_text()))
    metrics = ('on_time_rate', 'total_route_cost', 'rival_interceptions')
    summary = {configuration: {metric: interval([r[metric] for r in records if r['configuration'] == configuration])
                               for metric in metrics} for configuration in ('C0', 'C1', 'C2')}
    paired = {comparison: {metric: interval([
        next(r[metric] for r in records if r['seed'] == seed and r['configuration'] == b)
        - next(r[metric] for r in records if r['seed'] == seed and r['configuration'] == a)
        for seed in range(days)]) for metric in metrics}
        for comparison, a, b in [('C1-C0', 'C0', 'C1'), ('C2-C1', 'C1', 'C2')]}
    save('comparison', dict(stamp=label, days=days, summary=summary, paired_differences=paired,
                           risk_training_inference_backend=json.loads((folder/'risk.json').read_text())['inference_backend']))
    if fresh or not (folder/'normal_day.json').exists():
        save('normal_day', dict(stamp=label, **simulate_day(world, settings, model,
             seed=0, configuration='C2', disruptions=False)))
    dispatcher_path = folder/'dispatcher.json'
    if fresh or refresh_dispatcher or not dispatcher_path.exists():
        tools = TowerTools(world, settings, model)
        traces = []
        unavailable = None
        for request, expected_tool, expected_args in REQUESTS:
            trace = dispatch(request, tools) if unavailable is None else dict(
                request=request, status='model_unavailable', message=unavailable, calls=[], llm_generated=True)
            if trace['status'] == 'model_unavailable':
                unavailable = trace.get('message')
            trace['expected_tool'] = expected_tool
            trace['expected_arguments'] = expected_args
            calls = trace['calls']
            trace['wrong_tool'] = bool(calls and calls[0]['tool'] != expected_tool)
            arguments = calls[0].get('arguments') if calls else None
            trace['wrong_value'] = (any(arguments.get(k) != v for k, v in expected_args.items())
                                    if arguments is not None else None)
            traces.append(trace)
            print(f'Dispatcher {len(traces)}/{len(REQUESTS)}: {trace["status"]}', flush=True)
            save('dispatcher', dict(stamp=label, requests=traces,
                 live_requests_executed=sum(bool(r['calls']) for r in traces),
                 wrong_tool_count=sum(r['wrong_tool'] for r in traces),
                 wrong_value_count=sum(r['wrong_value'] is True for r in traces)))
    if fresh or not (folder/'tool_contracts.json').exists():
        tools = TowerTools(world, settings, model)
        checks = []
        for request, name, args in REQUESTS:
            check = dict(request=request, tool=name, arguments=args,
                         source='prescribed_expected_arguments', llm_generated=False)
            try:
                check['observation'] = tools.invoke(name, args)
                check['status'] = 'completed'
            except ValueError as error:
                check.update(status='validation_error', error=str(error))
            checks.append(check)
        save('tool_contracts', dict(stamp=label, checks=checks))
    from build_project_report import build_report
    build_report()
    files = sorted(folder.glob('*.json'))
    save('manifest', dict(stamp=label, days=days, evidence=[
        dict(file=p.name, sha256=sha256(p.read_bytes()).hexdigest())
        for p in files if p.name != 'manifest.json']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--days', type=int, default=10)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--refresh-dispatcher', action='store_true',
                        help='rerun the ten live-model requests and rebuild the report')
    parser.add_argument('--refresh-risk', action='store_true',
                        help='refit saved simulations and verify exact pgmpy inference')
    args = parser.parse_args()
    if args.days < 10:
        parser.error('The assessed comparison requires at least 10 days')
    run(args.days, args.fresh, args.refresh_dispatcher, args.refresh_risk)
