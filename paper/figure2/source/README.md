# Figure 2 — audio positions presented through the common checkpoint

The figure illustrates the archived CREMA-D replay for training recording `T00001`, seed `20260929`. The selected epochs were 24 for fixed gaps (B0) and 3 for redrawn gaps (M0). Panels B and C cover the first three epochs of both schedules.

In `example.json`, rows in `states` are epochs and columns are the eight chronological positions. A cell of 0 denotes a presented segment, 1 the base gap, and 2 an additional deletion. The file preserves four archived rows for validation against the archived `counts`. The figure uses only the rows through the earlier selected checkpoint. The `lo` and `hi` arrays are waveform display envelopes for panel A.

| Policy | Presentations at positions 1–8 through epoch 3 | Total presentations | Distinct positions |
| --- | --- | ---: | ---: |
| Fixed (B0) | 2, 3, 0, 0, 0, 3, 3, 1 | 12 | 5 |
| Redrawn (M0) | 2, 3, 2, 1, 0, 0, 2, 2 | 12 | 6 |

On Windows with WPS Presentation and Python with `pywin32`, run the following from this directory. Use an empty output directory.

```powershell
python draw_figure2.py export
```

The command regenerates an editable WPS presentation, a vector PDF and a PNG from the same replay. All three panels use native drawing objects in the presentation.
