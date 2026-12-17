#!/usr/bin/env python3
"""Remove later versions that share a vector representation with an earlier version.

Reads `vector_duplicates.csv`, keeps the first listed version for each duplicated vector,
and removes rows for the other versions from `importantVals.csv`. Backs up the original
`importantVals.csv` to `importantVals.bak.csv` before writing the filtered file.
"""
import csv
import os

BASE = os.path.dirname(os.path.abspath(__file__))
IMPORT_FILE = os.path.join(BASE, 'importantVals.csv')
BACKUP_FILE = os.path.join(BASE, 'importantVals.bak.csv')
DUP_FILE = os.path.join(BASE, 'vector_duplicates.csv')

def read_duplicates(path):
    to_remove = set()
    if not os.path.exists(path):
        return to_remove
    with open(path, newline='') as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if not row or len(row) < 2: continue
            versions_field = row[1]
            parts = [p.strip() for p in versions_field.split(';') if p.strip()]
            # keep the first listed version, remove subsequent ones
            if len(parts) > 1:
                for p in parts[1:]:
                    try:
                        to_remove.add(int(p))
                    except Exception:
                        pass
    return to_remove

def filter_file(src, dst, remove_versions):
    kept = 0
    removed = 0
    with open(src, newline='') as inf, open(dst, 'w', newline='') as outf:
        rdr = csv.reader(inf)
        w = csv.writer(outf)
        header = next(rdr, None)
        if header:
            w.writerow(header)
        for row in rdr:
            if not row:
                continue
            try:
                v = int(float(row[0]))
            except Exception:
                # if can't parse version, keep row
                w.writerow(row)
                kept += 1
                continue
            if v in remove_versions:
                removed += 1
                continue
            w.writerow(row)
            kept += 1
    return kept, removed

def main():
    to_remove = read_duplicates(DUP_FILE)
    if not to_remove:
        print('No duplicate versions to remove found in', DUP_FILE)
        return
    if not os.path.exists(IMPORT_FILE):
        print('Input file not found:', IMPORT_FILE)
        return
    # backup
    if not os.path.exists(BACKUP_FILE):
        os.rename(IMPORT_FILE, BACKUP_FILE)
        src = BACKUP_FILE
    else:
        # backup exists, read from original and write to temp
        src = IMPORT_FILE
    # write filtered to IMPORT_FILE (overwrite)
    kept, removed = filter_file(src, IMPORT_FILE, to_remove)
    print(f'Removed {removed} rows for versions: {sorted(to_remove)}')
    print(f'Kept {kept} rows; backup of original is at {BACKUP_FILE}')

if __name__ == '__main__':
    main()
