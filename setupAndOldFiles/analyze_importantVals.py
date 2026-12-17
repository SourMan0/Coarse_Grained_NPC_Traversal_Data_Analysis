#!/usr/bin/env python3
"""Compute per-version entrance/traversal rates and average speeds.

Outputs:
 - version_metrics.csv: columns: version, num_seeds, entrance_rate, traversal_rate
 - version_speeds.csv: columns: version, avg_speed, num_speed_samples

Assumptions for speed calculation:
 - entrance_time = first element of 'Times at Pore Entrance' list
 - if 'Time Exited' > 0 then time_spent = timeExited - entrance_time
 - otherwise, time_spent = last element of 'timesExitedPoreFromEntrance' if present,
   else last element of 'Times at Pore Entrance' minus entrance_time
 - distance = maximumZPenetration (assumed starting Z = 0)
 - speed = distance / time_spent when time_spent > 0
 - repeated versions: keep first encountered version and ignore later rows for that version
"""
import csv
import ast
import os
import math

BASE = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE, 'importantVals.csv')
OUT_METRICS = os.path.join(BASE, 'version_metrics.csv')
OUT_SPEEDS = os.path.join(BASE, 'version_speeds.csv')

def parse_list_field(s):
    # field may look like [] or "[1, 2, 3]"; use ast.literal_eval safely
    if s is None:
        return []
    s = s.strip()
    if not s:
        return []
    try:
        val = ast.literal_eval(s)
        if isinstance(val, (list, tuple)):
            return list(val)
    except Exception:
        pass
    # fallback: remove brackets and split
    if s.startswith('[') and s.endswith(']'):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [float(x.strip()) for x in inner.split(',')]
    return []

def to_bool(s):
    if isinstance(s, bool):
        return s
    s = str(s).strip()
    return s.lower() in ('true', '1', 't', 'yes')

def to_float(s):
    try:
        return float(s)
    except Exception:
        return 0.0

def main():
    per_version = {}  # version -> list of seed dicts

    with open(IN_FILE, newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            # normalize key names (strip spaces/quotes)
            # expected keys from header: 'Version','Seed Number','Vector Representation',
            # 'Entered Pore?','Times at Pore Entrance,Exited?','Time Exited',
            # 'Maximum Z Penetration','timesExitedPoreFromEntrance','timestepsLeftPoreFromEnterance'
            v_raw = row.get('Version') or row.get('Version ')
            seed_raw = row.get('Seed Number') or row.get('Seed Number ')
            if v_raw is None or seed_raw is None:
                # missing essential fields; skip row
                continue
            try:
                version = int(float(v_raw))
            except Exception:
                continue
            seed = int(float(seed_raw))

            entered = to_bool(row.get('Entered Pore?') or row.get('Entered Pore? '))

            times_at = parse_list_field(row.get('"Times at Pore Entrance,Exited?') or row.get('Times at Pore Entrance,Exited?') or row.get('Times at Pore Entrance') or row.get('Times at Pore Entrance,Exited?'))

            # some files have odd header splitting; attempt other keys
            times_exited_from_ent = parse_list_field(row.get('timesExitedPoreFromEnterance') or row.get('timesExitedPoreFromEntrance') or row.get('timestepsLeftPoreFromEnterance') or row.get('timestepsLeftPoreFromEntrance'))

            time_exited = to_float(row.get('Time Exited') or row.get('Time Exited ' ) or row.get('timeExited') or row.get('Time Exited'))

            max_z = to_float(row.get('Maximum Z Penetration') or row.get('Maximum Z Penetration ' ) or row.get('Maximum Z Penetration'))

            per_version.setdefault(version, []).append({
                'seed': seed,
                'entered': entered,
                'times_at': times_at,
                'times_exited_from_ent': times_exited_from_ent,
                'time_exited': time_exited,
                'max_z': max_z,
            })

    # compute metrics
    metrics_rows = []
    speed_rows = []

    for v in range(1, 261):
        seeds = per_version.get(v, [])
        num = len(seeds)
        if num == 0:
            metrics_rows.append([v, 0, 0.0, 0.0])
            speed_rows.append([v, '', 0])
            continue
        entered_count = sum(1 for s in seeds if s['entered'])
        exited_count = sum(1 for s in seeds if s['time_exited'] and float(s['time_exited']) > 0)
        entrance_rate = entered_count / num
        traversal_rate = exited_count / num

        # compute speeds for seeds that entered
        speeds = []
        for s in seeds:
            if not s['entered']:
                continue
            times_at = s['times_at']
            if not times_at:
                continue
            entrance_time = float(times_at[0])
            time_exited = float(s['time_exited']) if s['time_exited'] else 0.0
            if time_exited > 0 and time_exited > entrance_time:
                time_spent = time_exited - entrance_time
            else:
                # fallback: use last time exited from entrance if available
                if s['times_exited_from_ent']:
                    last = float(s['times_exited_from_ent'][-1])
                    time_spent = last - entrance_time if last > entrance_time else None
                else:
                    # fallback: use last times_at - entrance_time
                    if len(times_at) > 1:
                        last = float(times_at[-1])
                        time_spent = last - entrance_time if last > entrance_time else None
                    else:
                        time_spent = None
            if time_spent and time_spent > 0:
                distance = float(s['max_z'])
                speed = distance / time_spent
                if math.isfinite(speed):
                    speeds.append(speed)

        avg_speed = sum(speeds) / len(speeds) if speeds else ''
        # keep full precision (no rounding) so downstream analysis can decide formatting
        metrics_rows.append([v, num, entrance_rate, traversal_rate])
        speed_rows.append([v, avg_speed if avg_speed != '' else '', len(speeds)])

    # write outputs
    with open(OUT_METRICS, 'w', newline='') as outfh:
        w = csv.writer(outfh)
        w.writerow(['version', 'num_seeds', 'entrance_rate', 'traversal_rate'])
        w.writerows(metrics_rows)

    with open(OUT_SPEEDS, 'w', newline='') as outfh:
        w = csv.writer(outfh)
        w.writerow(['version', 'avg_speed', 'num_speed_samples'])
        w.writerows(speed_rows)

    print('Wrote', OUT_METRICS, 'and', OUT_SPEEDS)

if __name__ == '__main__':
    main()
