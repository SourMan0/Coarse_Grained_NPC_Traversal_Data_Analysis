#!/usr/bin/env python3
import csv
import os

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    missing_pairs = os.path.join(base, 'missing_pairs.csv')
    if not os.path.exists(missing_pairs):
        print('missing_pairs.csv not found; run check_missing_importantVals.py first')
        return

    by_version = {}
    with open(missing_pairs, newline='') as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for v_str, s_str in reader:
            try:
                v = int(v_str)
                s = int(s_str)
            except Exception:
                continue
            by_version.setdefault(v, []).append(s)

    out = os.path.join(base, 'missing_summary.csv')
    with open(out, 'w', newline='') as outfh:
        writer = csv.writer(outfh)
        writer.writerow(['version', 'missing_count', 'missing_seeds'])
        for v in range(1, 261):
            seeds = sorted(by_version.get(v, []))
            seeds_str = ';'.join(str(s) for s in seeds) if seeds else ''
            writer.writerow([v, len(seeds), seeds_str])

    total_missing = sum(len(s) for s in by_version.values())
    versions_with_missing = sum(1 for v in range(1,261) if v in by_version and by_version[v])
    print(f'Wrote {out} — {total_missing} missing pairs across {versions_with_missing} versions')

if __name__ == '__main__':
    main()
