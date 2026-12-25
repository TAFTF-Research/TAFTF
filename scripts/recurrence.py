#!/usr/bin/env python3
"""Recompute the recurrence figures of the network table from the public files.   usage: recurrence.py SOURCE_DIR

SOURCE_DIR holds the public FLFT text files under upstream/extracted/FedLFT_SGD/Data/ (as for prepare_splits.py). It is
only read; nothing is written. The complete network is the original training file plus the original test file.
A pair is one distinct ordered (source, target) with at least one link. It recurs if its links lie in at least two different
slots. Column "Recur." of the table is recurring_pairs / pairs. It describes the complete network, not the overlap of folds and
not the training links of a client. Links with weight zero are recorded links and are counted.
The output must equal results/recurrence.json."""
import collections, hashlib, json, os, sys
FILES = {"yelp": "yelp/Yelp_Ratings", "cds": "cds/CDs_and_Vinyl_O_Ratings", "net6a": "net6a/networkpackage6a_3_new_p70", "net7a": "net7a/networkpackage7a_8_new"}

def count(source, ds):
    slots = collections.defaultdict(set); files = {}; links = zero = repeated = 0
    for part, suffix in (("train", "_tr.txt"), ("test", "_ts.txt")):
        raw = open(os.path.join(source, "upstream/extracted/FedLFT_SGD/Data", FILES[ds] + suffix), "rb").read(); n = 0
        for line in raw.decode("ascii").split("\n"):
            if not line.strip(): continue
            i, j, k, x = line.strip().split("::"); i, j, k = int(i), int(j), int(k)      # any other format is an error
            n += 1; zero += float(x) == 0; repeated += k in slots[i, j]; slots[i, j].add(k)
        files[part] = {"links": n, "sha256": hashlib.sha256(raw).hexdigest()}; links += n
    h = collections.Counter(len(s) for s in slots.values())
    return {"files": files, "links": links, "pairs": len(slots), "recurring_pairs": len(slots) - h[1], "sources_with_links": len({i for i, j in slots}), "targets_with_links": len({j for i, j in slots}),
            "rows_repeated_within_a_slot": repeated, "zero_weight_links": zero, "pairs_by_number_of_slots": {str(m): h[m] for m in sorted(h)}}

if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    want = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "recurrence.json"))); bad = 0
    for ds in FILES:
        got = count(sys.argv[1], ds); same = got == want[ds]; bad += not same
        print(ds, json.dumps(got)); print(f"  recurring pairs {100 * got['recurring_pairs'] / got['pairs']:.4f} %,", "equal to results/recurrence.json" if same else "DIFFERS from results/recurrence.json")
    sys.exit(bad > 0)
