#!/usr/bin/env python3
import csv
import ast
import os

BASE = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE, 'importantVals.csv')
OUT_VAL = os.path.join(BASE, 'vector_validation.csv')
OUT_DUP = os.path.join(BASE, 'vector_duplicates.csv')

def parse_vector(s):
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    try:
        v = ast.literal_eval(s)
        if isinstance(v, (list, tuple)):
            return tuple(v)
    except Exception:
        pass
    # fallback: try removing brackets
    if s.startswith('[') and s.endswith(']'):
        inner = s[1:-1].strip()
        if not inner:
            return tuple()
        parts = [p.strip() for p in inner.split(',')]
        return tuple(int(p) if p.isdigit() else int(float(p)) for p in parts)
    return tuple([s])

def main():
    per_version = {}  # version -> set of vectors
    counts = {}

    with open(IN_FILE, newline='') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            v_raw = row.get('Version') or row.get('Version ')
            vec_raw = row.get('Vector Representation') or row.get('Vector Representation ')
            if v_raw is None:
                continue
            try:
                v = int(float(v_raw))
            except Exception:
                continue
            vec = parse_vector(vec_raw)
            per_version.setdefault(v, set()).add(vec)
            counts[v] = counts.get(v, 0) + 1

    # build vector->versions map
    vec_to_versions = {}
    for v, vecs in per_version.items():
        for vec in vecs:
            vec_to_versions.setdefault(vec, set()).add(v)

    # write per-version validation
    with open(OUT_VAL, 'w', newline='') as outfh:
        w = csv.writer(outfh)
        w.writerow(['version', 'num_seeds', 'num_unique_vectors', 'example_vector', 'consistent'])
        for v in range(1, 261):
            vecs = per_version.get(v, set())
            num = counts.get(v, 0)
            example = ''
            if vecs:
                # pick one example for readability
                ex = next(iter(vecs))
                example = str(list(ex)) if ex is not None else ''
            consistent = (len(vecs) <= 1)
            w.writerow([v, num, len(vecs), example, consistent])

    # write duplicates across versions
    with open(OUT_DUP, 'w', newline='') as outfh:
        w = csv.writer(outfh)
        w.writerow(['vector', 'versions'])
        duplicates = 0
        for vec, vers in sorted(vec_to_versions.items(), key=lambda x: (-len(x[1]), x[0])):
            if len(vers) > 1:
                duplicates += 1
                w.writerow([str(list(vec)), ';'.join(str(x) for x in sorted(vers))])

    print(f'Wrote {OUT_VAL} and {OUT_DUP}.')
    bad_versions = sum(1 for v, vecs in per_version.items() if len(vecs) > 1)
    print(f'Found {bad_versions} versions with inconsistent vectors; {duplicates} vectors shared by >1 version.')

if __name__ == '__main__':
    main()
