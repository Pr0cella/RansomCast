#!/usr/bin/env python3
"""Generate synthetic weekly count panels and compatible event exports offline.

Layout written under --output (default: this directory):
    reference/                 input reference tables (copied when --output differs)
    scenarios/<scenario>/      incidents.csv, weekly_panel.csv
    ground_truth/              <scenario>.csv, incomplete_observation_log.csv
    manifest.json              versions, seeds, parameters and SHA-256 hashes
"""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE_FILES = ('historical_reference.csv', 'regions.csv', 'sectors.csv', 'wz_reference.csv')
START = date(2023, 7, 3)
WEEKS = 156
SEVEN = timedelta(days=7)
BASE_SEED = 20261204
VARIANTS = (
    ('canonical', 0), ('poisson_independent', 1), ('heterogeneous_clustered', 2),
    ('overdispersed', 3), ('structural_drift', 4), ('incomplete_observations', 5),
)
EVENT_FIELDS = ['Company/Domain Name', 'Group Name', 'Discovered Date', 'Sector', 'Bundesland', 'Synthetic']
PANEL_FIELDS = ['scenario_id', 'group_id', 'region_id', 'Bundesland', 'Sector', 'week_start', 'split', 'observed_count', 'observation_status']
TRUTH_FIELDS = ['scenario_id', 'group_id', 'week_start', 'true_count', 'expected_count', 'base_rate', 'history_state', 'latent_multiplier']


def read_csv(name):
    with (ROOT / 'reference' / name).open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def quarter(day):
    return f'{day.year}-Q{(day.month - 1) // 3 + 1}'


def split(week):
    return 'train' if week < 78 else 'validation' if week < 104 else 'test'


def normalize(values):
    total = sum(values)
    return [value / total for value in values]


def poisson(rng, intensity):
    if intensity < 0 or not math.isfinite(intensity):
        raise ValueError(f'invalid intensity: {intensity}')
    threshold = math.exp(-intensity)
    product = rng.random()
    count = 0
    while product > threshold:
        count += 1
        product *= rng.random()
    return count


def decimal(value):
    return '' if value is None else format(value, '.12g')


def catalogue():
    regions = read_csv('regions.csv')
    sectors = read_csv('sectors.csv')
    return [(f"{r['region_id']}|{s['Sector']}", r, s) for r in regions for s in sectors]


def reference_counts():
    return {r['period']: int(r['count']) for r in read_csv('historical_reference.csv') if r['series'] == 'bsi_de_leak_victims'}


def synthetic_weights(rng, groups, exposure=False):
    # national-scale structural reference only, with invented joint heterogeneity
    values = []
    for _, region, sector in groups:
        factor = rng.lognormvariate(-0.5 * 0.8**2, 0.8)
        if exposure:
            factor *= (int(region['population_2025_12_31']) * int(sector['national_legal_units_2024']))**0.35
        values.append(factor)
    weights = normalize(values)
    # preserve positive representation of all catalogue cells
    return [0.85 * weight + 0.15 / len(groups) for weight in weights]


def canonical(rng, groups, reference):
    """Fixed aggregate quarter counts, with synthetic clustered dates and allocations."""
    weights = synthetic_weights(rng, groups, exposure=True)
    national_mean = sum(reference.values()) / WEEKS
    cells = len(groups)
    expected = [[0.0] * cells for _ in range(WEEKS)]
    multipliers = []
    weekly_shock = 0.0
    group_shocks = [0.0] * cells
    for _ in range(WEEKS):
        weekly_shock = 0.55 * weekly_shock + rng.gauss(0.0, 0.38)
        for g in range(cells):
            group_shocks[g] = 0.60 * group_shocks[g] + rng.gauss(0.0, 0.32)
        multipliers.append([math.exp(weekly_shock + value) for value in group_shocks])
    # group each complete-week date by calendar quarter to avoid assigning edge dates to the wrong quarter
    days_by_quarter = defaultdict(list)
    for w in range(WEEKS):
        for offset in range(7):
            day = START + w * SEVEN + timedelta(days=offset)
            days_by_quarter[quarter(day)].append((w, day))
    events = defaultdict(list)
    for period, n in reference.items():
        days = days_by_quarter[period]
        entries = [(w, day, g) for w, day in days for g in range(cells)]
        probs = [weights[g] * multipliers[w][g] for w, day, g in entries]
        total = sum(probs)
        for (w, day, g), p in zip(entries, probs):
            expected[w][g] += n * p / total
        for w, day, g in rng.choices(entries, weights=probs, k=n):
            events[w, g].append(day)
    rows = {}
    for w in range(WEEKS):
        for g in range(cells):
            rows[w, g] = (expected[w][g], national_mean * weights[g], None, multipliers[w][g])
    return events, rows


def simulate(rng, groups, reference, scenario):
    """Independent controls use a known count distribution and state recurrence."""
    cells = len(groups)
    weights = [1 / cells] * cells if scenario == 'poisson_independent' else synthetic_weights(rng, groups)
    rates = [sum(reference.values()) / WEEKS * value for value in weights]
    dynamic = scenario in {'heterogeneous_clustered', 'incomplete_observations'}
    alpha, excitation = (0.65, 0.40) if dynamic else (0.0, 0.0)
    state = [0.0] * cells
    if dynamic:
        for _ in range(104):
            for g, rate in enumerate(rates):
                count = poisson(rng, (1 - excitation) * rate + state[g])
                state[g] = alpha * state[g] + excitation * (1 - alpha) * count
    drift_factors = [rng.lognormvariate(-0.5 * 0.7**2, 0.7) for _ in groups] if scenario == 'structural_drift' else [1.0] * cells
    drift_scale = sum(r * f for r, f in zip(rates, drift_factors)) / sum(rates)
    events = defaultdict(list)
    truth = {}
    for w in range(WEEKS):
        for g, rate in enumerate(rates):
            multiplier = 1.0
            if scenario == 'structural_drift' and w >= 78:
                multiplier = 1.45 * drift_factors[g] / drift_scale
            base = rate * multiplier
            history = state[g]
            expected = (1 - excitation) * base + history
            # gamma-Poisson mixture has NB mean expected and dispersion shape 0.08
            intensity = rng.gammavariate(0.08, expected / 0.08) if scenario == 'overdispersed' else expected
            count = poisson(rng, intensity)
            truth[w, g] = (expected, base, history if dynamic else None, multiplier)
            for _ in range(count):
                events[w, g].append(START + w * SEVEN + timedelta(days=rng.randrange(7)))
            if dynamic:
                state[g] = alpha * history + excitation * (1 - alpha) * count
    return events, truth


def materialize(out, scenario, rng, groups, events, truth):
    """Maintain separate model inputs and latent evaluation data."""
    folder = out / 'scenarios' / scenario
    truth_path = out / 'ground_truth' / f'{scenario}.csv'
    incomplete = scenario == 'incomplete_observations'
    missing = set()
    if incomplete:
        for g in rng.sample(range(len(groups)), 22):
            start = rng.randrange(WEEKS - 5)
            missing.update((w, g) for w in range(start, start + rng.randint(2, 5)))
        missing.update((rng.randrange(WEEKS), rng.randrange(len(groups))) for _ in range(450))
    panel, ground, observed_events, observation_log = [], [], [], []
    sequence = 0
    for w in range(WEEKS):
        week_start = START + w * SEVEN
        week_end = week_start + timedelta(days=6)
        for g, (group_id, region, sector) in enumerate(groups):
            dates = sorted(events[w, g])
            status = 'missing' if (w, g) in missing else 'observed'
            current_count = 0
            for day in dates:
                sequence += 1
                event_id = f'SYN-{scenario.upper()}-{sequence:06d}'
                if status == 'missing':
                    available = None
                elif incomplete and rng.random() < 0.18:
                    available = week_end + timedelta(days=rng.randint(1, 35))
                    status = 'partial'
                else:
                    available = day
                if available is not None and available <= week_end:
                    current_count += 1
                    observed_events.append({'Company/Domain Name': event_id, 'Group Name': 'SYNTHETIC', 'Discovered Date': day.isoformat(), 'Sector': sector['Sector'], 'Bundesland': region['Bundesland'], 'Synthetic': 'true'})
                if incomplete:
                    observation_log.append({'synthetic_event_id': event_id, 'group_id': group_id, 'event_date': day.isoformat(), 'available_date': available.isoformat() if available else '', 'visible_at_week_end': str(available is not None and available <= week_end).lower()})
            expected, base, history, multiplier = truth[w, g]
            panel.append(dict(scenario_id=scenario, group_id=group_id, region_id=region['region_id'], Bundesland=region['Bundesland'], Sector=sector['Sector'], week_start=week_start.isoformat(), split=split(w), observed_count='' if status == 'missing' else current_count, observation_status=status))
            ground.append(dict(scenario_id=scenario, group_id=group_id, week_start=week_start.isoformat(), true_count=len(dates), expected_count=decimal(expected), base_rate=decimal(base), history_state=decimal(history), latent_multiplier=decimal(multiplier)))
    observed_events.sort(key=lambda row: (row['Discovered Date'], row['Company/Domain Name']))
    write_csv(folder / 'incidents.csv', EVENT_FIELDS, observed_events)
    write_csv(folder / 'weekly_panel.csv', PANEL_FIELDS, panel)
    write_csv(truth_path, TRUTH_FIELDS, ground)
    if incomplete:
        write_csv(out / 'ground_truth' / 'incomplete_observation_log.csv', ['synthetic_event_id', 'group_id', 'event_date', 'available_date', 'visible_at_week_end'], observation_log)
    return [folder / 'incidents.csv', folder / 'weekly_panel.csv', truth_path] + ([out / 'ground_truth' / 'incomplete_observation_log.csv'] if incomplete else [])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--seed', type=int, default=BASE_SEED)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if out != ROOT:
        (out / 'reference').mkdir(parents=True, exist_ok=True)
        for name in REFERENCE_FILES:
            shutil.copyfile(ROOT / 'reference' / name, out / 'reference' / name)
        for name in ('generate_dataset.py', 'validate_dataset.py'):
            shutil.copyfile(ROOT / name, out / name)
    groups = catalogue()
    reference = reference_counts()
    generated = []
    for scenario, offset in VARIANTS:
        rng = random.Random(args.seed + 1009 * offset)
        if scenario == 'canonical':
            events, truth = canonical(rng, groups, reference)
        else:
            events, truth = simulate(rng, groups, reference, scenario)
        generated.extend(materialize(out, scenario, rng, groups, events, truth))
    manifest = {
        'dataset_version': '1.0.0', 'generator_version': '1.1.0', 'synthetic': True,
        'python_version': '.'.join(map(str, sys.version_info[:3])),
        'base_seed': args.seed, 'variant_seeds': {name: args.seed + 1009 * offset for name, offset in VARIANTS},
        'start_date': START.isoformat(), 'end_date_inclusive': (START + WEEKS * SEVEN - timedelta(days=1)).isoformat(),
        'weeks': WEEKS, 'groups': len(groups), 'regions': len(read_csv('regions.csv')), 'sectors': len(read_csv('sectors.csv')),
        'splits': {'train': [0, 78], 'validation': [78, 104], 'test': [104, 156]},
        'parameters': {'canonical': {'quarter_totals': 'fixed_to_BSI_reference', 'exposure_power': 0.35, 'lognormal_sd': 0.8, 'uniform_mix': 0.15, 'weekly_ar': 0.55, 'weekly_sd': 0.38, 'group_ar': 0.60, 'group_sd': 0.32}, 'independent': {'rate': 'reference_total/(weeks*groups)'}, 'dynamic': {'alpha': 0.65, 'excitation_ratio': 0.40, 'warmup_weeks': 104}, 'overdispersed': {'negative_binomial_shape': 0.08}, 'drift': {'change_week_zero_based': 78, 'aggregate_multiplier': 1.45, 'lognormal_sd': 0.7}, 'incomplete': {'gap_groups': 22, 'gap_weeks': [2, 5], 'random_missing_draws': 450, 'delay_probability': 0.18, 'delay_days_after_week_end': [1, 35]}},
        'reference_files': {name: sha256(ROOT / name) for name in [f'reference/{f}' for f in REFERENCE_FILES] + ['generate_dataset.py']},
        'generated_files': {path.relative_to(out).as_posix(): sha256(path) for path in sorted(generated)},
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')
    print(f'Generated {len(VARIANTS)} datasets, {len(groups)} groups, {WEEKS} weeks, {len(generated)} data files.')


if __name__ == '__main__':
    main()
