#!/usr/bin/env python3
import csv
import os

def safe_int(x):
    try:
        return int(x)
    except Exception:
        try:
            return int(float(x))
        except Exception:
            return None

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    merged = os.path.join(base, 'importantVals.csv')
    if not os.path.exists(merged):
        print('Merged file not found:', merged)
        return

    present = set()
    total_rows = 0
    with open(merged, newline='') as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            print('Merged file is empty')
            return
        for r in reader:
            if not r:
                continue
            v = safe_int(r[0])
            s = safe_int(r[1])
            if v is None or s is None:
                continue
            present.add((v, s))
            total_rows += 1

    missing = []
    missing_per_version = {}
    for v in range(1, 261):
        miss_count = 0
        for s in range(1, 502):
            if (v, s) not in present:
                missing.append((v, s))
                miss_count += 1
        if miss_count:
            missing_per_version[v] = miss_count

    out_missing = os.path.join(base, 'missing_pairs.csv')
    with open(out_missing, 'w', newline='') as outfh:
        writer = csv.writer(outfh)
        writer.writerow(['version', 'seed'])
        for v, s in missing:
            writer.writerow([v, s])

    print(f'Present data rows: {total_rows}')
    print(f'Missing pairs: {len(missing)} (written to {out_missing})')
    if missing_per_version:
        print('Versions with missing seeds and counts:')
        for v in sorted(missing_per_version)[:20]:
            print(f'  {v}: {missing_per_version[v]}')
        if len(missing_per_version) > 20:
            print(f'  ... and {len(missing_per_version)-20} more versions')
    else:
        print('No missing pairs — dataset is complete.')

if __name__ == '__main__':
    main()
