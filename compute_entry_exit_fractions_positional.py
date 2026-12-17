#!/usr/bin/env python3
import csv
import os

BASE = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE, 'importantVals.csv')
OUT_FILE = os.path.join(BASE, 'entry_exit_fractions_positional.csv')
DIV = 501.0

def main():
    counts = {v: {'entered': 0, 'exited': 0, 'rows': 0} for v in range(1, 261)}

    with open(IN_FILE, newline='') as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        for row in reader:
            if not row:
                continue
            try:
                version = int(float(row[0]))
            except Exception:
                continue
            if version < 1 or version > 260:
                continue
            counts[version]['rows'] += 1

            # Entered? is column 4 (index 3)
            entered = False
            try:
                entered = str(row[3]).strip().lower() == 'true'
            except Exception:
                entered = False
            if entered:
                counts[version]['entered'] += 1

            # Exited? is column 6 (index 5)
            exited = False
            try:
                exited = str(row[5]).strip().lower() == 'true'
            except Exception:
                exited = False
            if exited:
                counts[version]['exited'] += 1

    with open(OUT_FILE, 'w', newline='') as outfh:
        w = csv.writer(outfh)
        w.writerow(['version', 'fraction_entered', 'fraction_exited'])
        for v in range(1, 261):
            ent = counts[v]['entered'] / DIV
            ex = counts[v]['exited'] / DIV
            w.writerow([v, ent, ex])

    print('Wrote', OUT_FILE)

if __name__ == '__main__':
    main()
