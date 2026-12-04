#!/usr/bin/env python3
"""Validate complete panel structure, event reconciliation and reproducibility hashes."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import date, timedelta
from pathlib import Path


def read(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quarter(day):
    return f'{day.year}-Q{(day.month - 1)//3 + 1}'


def monday(day):
    return day - timedelta(days=day.weekday())


def lag1(values):
    a, b = values[:-1], values[1:]
    ma, mb = statistics.mean(a), statistics.mean(b)
    divisor = math.sqrt(sum((x-ma)**2 for x in a)*sum((x-mb)**2 for x in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/divisor if divisor else 0.0


def validate(root):
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    for name, digest in {**manifest['reference_files'], **manifest['generated_files']}.items():
        assert sha(root/name)==digest, name
    regions={r['region_id']:r['Bundesland'] for r in read(root/'reference'/'regions.csv')}
    sectors={r['Sector'] for r in read(root/'reference'/'sectors.csv')}
    names={v:k for k,v in regions.items()}
    assert len(regions)==16 and len(sectors)==14
    catalogue={f'{r}|{s}' for r in regions for s in sectors}
    start=date.fromisoformat(manifest['start_date'])
    weeks=[(start+timedelta(days=7*i)).isoformat() for i in range(manifest['weeks'])]
    expected_keys={(g,w) for g in catalogue for w in weeks}
    reference={r['period']:int(r['count']) for r in read(root/'reference'/'historical_reference.csv') if r['series']=='bsi_de_leak_victims'}
    metrics={}
    for scenario in manifest['variant_seeds']:
        folder=root/'scenarios'/scenario
        panel=read(folder/'weekly_panel.csv'); truth=read(root/'ground_truth'/f'{scenario}.csv'); events=read(folder/'incidents.csv')
        p={(r['group_id'],r['week_start']):r for r in panel}; t={(r['group_id'],r['week_start']):r for r in truth}
        assert len(p)==len(panel)==len(expected_keys) and set(p)==expected_keys
        assert len(t)==len(truth)==len(expected_keys) and set(t)==expected_keys
        counts=Counter(); quarters=Counter(); ids=set()
        for r in events:
            assert r['Synthetic']=='true' and r['Company/Domain Name'].startswith('SYN-') and r['Group Name']=='SYNTHETIC'
            assert r['Company/Domain Name'] not in ids
            ids.add(r['Company/Domain Name'])
            d=date.fromisoformat(r['Discovered Date']); key=(f"{names[r['Bundesland']]}|{r['Sector']}",monday(d).isoformat())
            assert key in expected_keys; counts[key]+=1; quarters[quarter(d)]+=1
        nation=Counter(); true_total=0; observed_values=[]; active_groups=set(); status_counts=Counter(); true_vals=[]
        for key,row in p.items():
            g,w=key; reg,sector=g.split('|'); assert row['region_id']==reg and row['Bundesland']==regions[reg] and row['Sector']==sector
            assert row['scenario_id']==scenario and t[key]['scenario_id']==scenario
            idx=(date.fromisoformat(w)-start).days//7; assert row['split']==('train' if idx<78 else 'validation' if idx<104 else 'test')
            actual=int(t[key]['true_count']); expected=float(t[key]['expected_count']); assert actual>=0 and math.isfinite(expected) and expected>=0
            true_vals.append(actual); true_total+=actual; status=row['observation_status']; status_counts[status]+=1
            if status=='missing': assert row['observed_count']=='' and counts[key]==0
            else:
                observed=int(row['observed_count']); assert observed==counts[key] and 0<=observed<=actual
                assert (observed==actual)==(status=='observed'); observed_values.append(observed); nation[w]+=observed
                if observed: active_groups.add(g)
            if scenario!='incomplete_observations': assert status=='observed'
        if scenario=='canonical':
            assert quarters==reference and true_total==sum(reference.values())
            assert math.isclose(sum(float(r['expected_count']) for r in truth),true_total,rel_tol=1e-10)
        if scenario=='incomplete_observations':
            log=read(root/'ground_truth'/'incomplete_observation_log.csv'); assert len(log)==true_total and len({r['synthetic_event_id'] for r in log})==true_total
            by_cell=Counter(); by_visible=Counter()
            for r in log:
                d=date.fromisoformat(r['event_date']); key=(r['group_id'],monday(d).isoformat()); assert key in expected_keys; by_cell[key]+=1
                available=date.fromisoformat(r['available_date']) if r['available_date'] else None
                visible=available is not None and available<=monday(d)+timedelta(days=6)
                assert r['visible_at_week_end']==str(visible).lower()
                if visible: by_visible[key]+=1; assert r['synthetic_event_id'] in ids
            for key in expected_keys: assert by_cell[key]==int(t[key]['true_count']) and by_visible[key]==counts[key]
        mean=statistics.mean(true_vals)
        metrics[scenario]={'true_events':true_total,'visible_events':len(events),'panel_rows':len(p),'zero_fraction_known':sum(x==0 for x in observed_values)/len(observed_values),'missing_cells':status_counts['missing'],'partial_cells':status_counts['partial'],'observed_nonempty_weeks':sum(nation[w]>0 for w in weeks),'observed_active_groups':len(active_groups),'true_count_variance_to_mean':statistics.pvariance(true_vals)/mean if mean else 0,'weekly_national_lag1':lag1([nation[w] for w in weeks]),'quarter_visible_counts':dict(sorted(quarters.items()))}
    return metrics


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); args=parser.parse_args()
    print(json.dumps(validate(args.root),indent=2,sort_keys=True))
