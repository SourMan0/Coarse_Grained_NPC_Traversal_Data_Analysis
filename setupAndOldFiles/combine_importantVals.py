#!/usr/bin/env python3
import csv
import glob
import os
import sys

def safe_int(x):
    try:
        return int(x)
    except Exception:
        try:
            return int(float(x))
        except Exception:
            return x

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(base_dir, "importantVals")
    pattern = os.path.join(input_dir, "*.csv")
    files = sorted(glob.glob(pattern), key=lambda p: os.path.basename(p))

    if not files:
        print("No CSV files found in", input_dir)
        sys.exit(1)

    rows = []
    header = None
    total_per_file = []
    for f in files:
        count = 0
        with open(f, newline='') as fh:
            reader = csv.reader(fh)
            try:
                file_header = next(reader)
            except StopIteration:
                continue
            if header is None:
                header = file_header
            for r in reader:
                if not r:
                    continue
                rows.append(r)
                count += 1
        total_per_file.append((os.path.basename(f), count))

    rows.sort(key=lambda r: (safe_int(r[0]) if len(r)>0 else r[0], safe_int(r[1]) if len(r)>1 else 0))

    out_path = os.path.join(base_dir, "importantVals.csv")
    with open(out_path, "w", newline='') as outfh:
        writer = csv.writer(outfh)
        if header:
            writer.writerow(header)
        writer.writerows(rows)

    print(f"Processed {len(files)} files.")
    for name, c in total_per_file:
        print(f"  {name}: {c} data rows")
    print(f"Wrote {len(rows)} total rows to {out_path}")

if __name__ == '__main__':
    main()
