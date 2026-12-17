#!/usr/bin/env python3
import csv
import os

BASE = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE, 'importantVals.csv')
OUT_FILE = os.path.join(BASE, 'entry_exit_fractions.csv')

# candidate header names to find the boolean "entered" column
ENTERED_KEYS = ['Entered Pore?', 'Entered Pore? ', 'Entered?', 'Entered', 'entered', 'Entered Pore']
# candidate boolean exit keys; if none present we'll fall back to 'Time Exited' > 0
EXIT_BOOL_KEYS = ['Exited?', 'Exited', 'Exited Pore?', 'Exited Pore? ', 'exited', 'Exited? ']
TIME_EXIT_KEYS = ['Time Exited', 'Time Exited ', 'timeExited', 'time_exited', 'TimeExited']

DIVISOR = 501.0

def find_key(row, candidates):
    for k in candidates:
        if k in row:
            return k
    # try lowercase match
    lower_map = {kk.lower(): kk for kk in row.keys()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None

def to_bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip()
    return s.lower() in ('true', '1', 't', 'yes')

def to_float(v):
    try:
        return float(v)
    except Exception:
        return 0.0

def main():
    per_version_counts = {v: {'entered': 0, 'exited': 0, 'rows': 0} for v in range(1, 261)}

    with open(IN_FILE, newline='') as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise SystemExit('No header found in input CSV')
        entered_key = find_key({k: None for k in reader.fieldnames}, ENTERED_KEYS)
        exit_bool_key = find_key({k: None for k in reader.fieldnames}, EXIT_BOOL_KEYS)
        time_exit_key = find_key({k: None for k in reader.fieldnames}, TIME_EXIT_KEYS)

        for row in reader:
            if not row:
                continue
            # parse version
            try:
                v = int(float(row.get('Version') or row.get('Version ') or row.get('version') or row.get('version ')))
            except Exception:
                # try first column fallback
                first = next(iter(row.values()), None)
                try:
                    v = int(float(first))
                except Exception:
                    continue

            if v < 1 or v > 260:
                continue

            per_version_counts[v]['rows'] += 1

            # entered: prefer explicit boolean column when present
            entered = False
            if entered_key and entered_key in row:
                entered = to_bool(row.get(entered_key))
            else:
                # fallback: if Times at Pore Entrance field exists and non-empty, treat as entered
                if any(k for k in row.keys() if 'Times at Pore Entrance' in k or 'times at pore' in k.lower()):
                    # find that key
                    key = next((k for k in row.keys() if 'Times at Pore Entrance' in k or 'times at pore' in k.lower()), None)
                    if key and row.get(key):
                        val = row.get(key).strip()
                        if val and val not in ('[]', '"[]"'):
                            entered = True

            if entered:
                per_version_counts[v]['entered'] += 1

            # exited: prefer boolean column if present, else use time_exited > 0
            exited = False
            if exit_bool_key and exit_bool_key in row:
                exited = to_bool(row.get(exit_bool_key))
            elif time_exit_key and time_exit_key in row:
                if to_float(row.get(time_exit_key)) > 0:
                    exited = True
            else:
                # try common 'Time Exited' variations in any key
                matched = None
                for k in row.keys():
                    if 'time' in k.lower() and 'exit' in k.lower():
                        matched = k
                        break
                if matched and to_float(row.get(matched)) > 0:
                    exited = True

            if exited:
                per_version_counts[v]['exited'] += 1

    # write output
    with open(OUT_FILE, 'w', newline='') as outfh:
        w = csv.writer(outfh)
        w.writerow(['version', 'fraction_entered', 'fraction_exited'])
        for v in range(1, 261):
            ent = per_version_counts[v]['entered'] / DIVISOR
            ex = per_version_counts[v]['exited'] / DIVISOR
            w.writerow([v, ent, ex])

    print('Wrote', OUT_FILE)

if __name__ == '__main__':
    main()
