# Manuscript and reproduction guide

**Training audiovisual emotion recognizers with fixed or resampled audio gaps under synthetic missingness shifts**

[English manuscript](Manuscript.pdf) · [Supplementary material](Supplementary-material.pdf) · [Reviewer scoring package](reviewer_reproduction.zip)

Each corpus was trained and tested separately. CREMA-D and RAVDESS cover reversal and preservation. EmotionTalk covers reversal only. Both follow-up corpora had informed the exploratory study design. Derived intervals are conditional on the fitted models and test masks.

| Display | Inputs and reproduction |
| --- | --- |
| Table 4 and Figure 3, paired results at selected checkpoints | Extract the reviewer scoring package, follow its README, and score its anonymous speaker-level counts. See also the [three-corpus reproduction guide](../results/reproducibility/README.md). |
| Table 5 and Supplementary Tables S1–S5, S7 | The reviewer package contains the additional panel scores, common-epoch checks, class recall, development analyses and secondary contrasts. Its README maps each table to the inputs and commands. |
| Table 6 and Supplementary Table S6 | Run `python results/gap_factorial/score.py` from the repository root with Python and NumPy. The [four-policy package](../results/gap_factorial/README.md) contains the scorer, reference estimates, nine paired fits per corpus and [instructions for fitting with authorized features](../results/gap_factorial/training/README.md). |
| Figure 2 example, Figure 4 and Supplementary Figure S1 | [Figure 2 editable slide](figure2/Figure2_WPS.pptx), [vector artwork](figure2/fig2_training_exposure.pdf) and [replay example and drawing instructions](figure2/source/README.md) illustrate one recording at the selected checkpoint. Figure 4 and Figure S1 summarize [coverage at the earlier checkpoint](../results/training_coverage/paired.csv), [per-seed exposures](../results/training_coverage/by_seed.csv) and [exposure by epoch](../results/training_coverage/coverage_curve.csv). See the [mask replay protocol and code](../results/training_coverage/README.md). |

Coverage describes the positions exposed by a deterministic replay of the mask schedules. It cannot attribute the recognition contrasts to particular sounds. The four-policy comparison fixes five visible segments per pass and uses common training horizons. In the three-corpus comparison, deletion was matched between policies per pass, and each model was selected on validation speakers.
