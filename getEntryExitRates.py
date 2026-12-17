import csv
from ast import literal_eval

versions = range(1, 261)
per_version_counts = {v: {'entered': 0, 'exited': 0, 'vector representation': []} for v in versions}
DIV = 501.0


with open('importantVals.csv', newline='') as fh:
    reader = csv.reader(fh)
    header = next(reader, None)
    for row in reader:
        if not row:
            continue
        # parse version
        try:
            v = int(float(row[0]))
        except Exception:
            continue

        if v < 1 or v > 260:
            continue
        if per_version_counts[v]['vector representation'] == []:
            per_version_counts[v]['vector representation'] = literal_eval(row[2])
        # entered: is column 4 (index 3)
        entered = False
        try:
            entered = str(row[3]).strip().lower() == 'true'
        except Exception:
            entered = False

        # exited: is column 6 (index 5)
        exited = False
        try:
            exited = str(row[5]).strip().lower() == 'true'
            print(exited)
        except Exception:
            exited = False
        per_version_counts[v]['entered'] += 1 if entered else 0
        per_version_counts[v]['exited'] += 1 if exited else 0

with open('entry_exit_fractions_positional.csv', 'w', newline='') as outfh:
    w = csv.writer(outfh)
    w.writerow(['version', 'fraction_entered', 'fraction_exited', 'vector representation'])
    for v in versions:
        ent = per_version_counts[v]['entered'] / DIV
        ex = per_version_counts[v]['exited'] / DIV
        w.writerow([v, ent, ex, per_version_counts[v]['vector representation']])
print('Wrote entry_exit_fractions_positional.csv')