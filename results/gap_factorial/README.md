# Recalculating the four-arm gap-redrawing comparison

Extract this archive and run `python score.py` with Python 3 and NumPy. The validated environment used Python 3.10 and NumPy 1.26. The code computes the endpoints and checks the results against full-precision archive references before writing three `recalculated_*.csv` outputs. Running again replaces those outputs.

FC and FB keep each utterance's first three-segment gap throughout training. The initial starts are class-related in FC and approximately balanced within class in FB. RC and RB start respectively from FC and FB; from epoch two on, the same class-stratified donor permutation redistributes the original starts at each epoch. Each corpus contributes nine fits for each arm. The mask seeds are 731035, 731036 and 731037. Within each allocation the training seeds are 20260929, 20260930 and 20261001. See `design.json` for the locked design.

Each array in `counts.npz` contains integer counts by anonymous corpus-local test speaker, paired fit, arm (FC, FB, RB, RC), test view, and 18 count fields. Those fields give true positives by class, then actual totals, then predicted totals for the six common emotion classes. Count arrays are aggregated from aligned frozen predictions on the published test partitions. There are no media, feature vectors, personal identifiers or utterance-level outputs in the archive. `counts.sha256` verifies the binary data. These inputs reproduce the performance statistics; reproducing model fitting requires licensed feature archives.

For each evaluation view the script sums counts across speakers and computes the six-class macro-F1 or UAR. Each arm score averages views within fit and then the nine fit scores. The primary comparison, (RC−FC)−(RB−FB), uses the six gap starts with equal weights. The other panels (keep, unlink, reverse) use the eight archived draws with equal weights. Within a corpus, each bootstrap replicate uses identical test-speaker multiplicities for all arms, views and fits. Each percentile interval uses 10,000 draws from NumPy PCG64 seeded at 424242. Intervals condition on the trained heads and mask schedules.

The reproducer writes `recalculated_arms.csv` (0–100 scores and pointwise intervals), `recalculated_contrasts.csv` (differences and intervals in percentage points) and `recalculated_fits.csv` (individual paired differences). Filter the latter to `panel=six` and `metric=MacroF1` for Supplementary Table S6. C, B and I in that table correspond to RC−FC, RB−FB and their difference.

## Repeating model fitting with licensed inputs

The [training instructions](training/README.md) describe the original fit, blind inference and verification scripts for the class-related redraw arm, the archived dependencies and the separate CPU scoring workflow.
