# oCC

[Optimization of classifier chains via conditional likelihood maximization](https://doi.org/10.1016/j.patcog.2017.09.034)

## Run the bundled example

Run from this repository's root in MATLAB or GNU Octave. The enhanced presets need no external binary solver. Keep the legacy dependencies in `func/` off the search path.

~~~matlab
test_occ
addpath('benchmarks')
names = {'scene'};
[R,C] = reproduce_occ('data','','soft12',names,'recorded');
disp(C.delta)
disp([C.hits C.total])
~~~

The six columns of `R` are exact match, Hamming score, Macro-F1, Micro-F1, fit seconds and prediction seconds. Higher is better for the four scores. `C.delta` subtracts the published mean from each observed score. Reference values are read only after fitting and scoring.

## Train and predict

Use N rows of features in `X`, binary labels of shape L by N in `Y`, and D matching feature columns in `Xt`. Each output column contains the predictions for one test example.

Train optimized classifier chains with label-specific input masks. The enhanced variants use calibrated masked ridge models and soft parent responses. The paper used linear LIBLINEAR and optimized discrete feature counts. These variants cap direct inputs at 240 per single-chain node and 160 per ensemble node, and use up to 24 preceding labels. No auxiliary full-input model is enabled.

V12 reuses binary statistics, limits the input count for rare labels and adjusts selected cutoffs using a training holdout or out-of-bag predictions. On binary designs, pairs of ensemble members draw subspaces from opposite ends of one permutation to reduce overlap. Ten members each sample roughly 75% of rows and 50% of features.

~~~matlab
addpath('benchmarks')
o = occ_profile(X,'v12');
[P,margin,m] = oCC(X,Y,Xt,o);
[E,ensembleMargin,me] = EoCC(X,Y,Xt,o);
assert(isequal(E,double(ensembleMargin>=0)))
Q = oCC_predict(m,Xt,512);
~~~

Use `soft12` for oCC and `esoft12` for EoCC. Each is scored against its own column. In Table 5 the EoCC Genbase Macro-F1 entry reads `725`. The CSV marks 0.725 as inferred from the range and tied rank. This value is excluded from the 51 direct ensemble comparisons. The LanguageLog Hamming scores of 0.836 and 0.830 are kept as printed.

## Reproduce the published-table comparison

The [data guide](benchmarks/datasets.md) documents the sources, checksums and preprocessing differences. The [reference file](benchmarks/paper_targets.csv) lists Pattern Recognition 74 (2018), Tables 3–6, with printed page numbers. Prepare the 13 datasets in a new directory with Python, NumPy and SciPy. Birds requires libarchive with RAR support and the Python package libarchive-c.

~~~sh
python3 benchmarks/fetch_data.py --suite oCC --out prepared --cache raw
~~~

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[R,C] = reproduce_occ('prepared','','soft12',[],'recorded',seeds);
[E,Ce] = reproduce_occ('prepared','','esoft12',[],'recorded',seeds);
disp([C.hits C.total])
~~~

Each row averages five folds over all specified split seeds. All labels are included in Macro-F1. A zero denominator contributes zero. Pass a new output directory as the second argument to save detailed records containing test indices, labels and predictions. Keep those records private. The recorded plans enable the same splits across runtimes. They are independently generated because the papers did not provide the historical indices.

Comparisons are descriptive. Development used public benchmarks including examples from seed 1. The datasets, solver, hardware and random partitions can differ from the publication. Genbase excludes the protein ID. RCV1 has binary inputs here. Local measurements used Octave 9.4 and a single BLAS thread per process. Run each project in a separate session to keep the metric function signatures isolated.

## Measured results

[MATLAB R2026b benchmark](https://github.com/futuresun912/oCC/actions/runs/50964639368) runs both versions on the same five recorded five-fold plans. Each count is the number of dataset and metric means at least as high as the published figure, before rounding. The Octave column is an independent run of the same code on the same plans. Different internal random draws and floating-point computations can change results.

| Preset | MATLAB V11 | MATLAB V12 | V12 excluding seed 1 | Octave V12 | Faster datasets in MATLAB | Total time in MATLAB, V11 → V12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `soft12` | 42/52 | **40/52** | 39/52 | 40/52 | 8/13 | 134.60 s → 134.40 s |
| `esoft12` | 37/51 | **38/51** | 40/51 | 39/51 | 7/13 | 326.02 s → 330.46 s |

Times include training, calibration and prediction. The two versions ran on the same runner. Small timing changes can reflect measurement noise. The workflow runs on demand from Actions under **Published benchmark**. Its log emits one `PAPER_ROW` per fold.

The single chain lost two reference matches on Enron and Corel16k1 Macro-F1. Keep `soft11` as the single-chain comparison when prioritizing the number of published targets met. `esoft12` reports a separate ensemble run. EoCC improved on 29 scores, tied 16 and declined on six. On Delicious its Macro-F1 rose from 0.060407 to 0.101599 against 0.096 in the paper. We did not pick a version separately for each test metric.

<details>
<summary>MATLAB soft12 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| emotions | **0.33221** / 0.270 | **0.80741** / 0.767 | **0.68462** / 0.580 | **0.69783** / 0.606 |
| scene | **0.74250** / 0.669 | **0.92455** / 0.900 | **0.79170** / 0.724 | **0.78318** / 0.715 |
| yeast | **0.24609** / 0.210 | **0.80309** / 0.787 | **0.41804** / 0.410 | **0.66703** / 0.636 |
| birds | **0.52062** / 0.496 | **0.95669** / 0.951 | **0.38307** / 0.177 | **0.50983** / 0.300 |
| genbase | 0.97916 / 0.985 | **0.99913** / 0.999 | 0.74708 / 0.758 | 0.99067 / 0.993 |
| medical | **0.70593** / 0.694 | **0.99031** / 0.990 | **0.38906** / 0.387 | **0.82631** / 0.811 |
| enron | **0.14958** / 0.140 | **0.94871** / 0.946 | 0.18742 / 0.194 | **0.56253** / 0.532 |
| languagelog | **0.25041** / 0.161 | **0.98323** / 0.836 | 0.07663 / 0.365 | 0.24517 / 0.579 |
| rcv1s1 | 0.13093 / 0.148 | **0.97175** / 0.967 | **0.26427** / 0.235 | **0.44739** / 0.394 |
| bibtex | **0.22721** / 0.163 | **0.98678** / 0.985 | **0.33303** / 0.328 | **0.47430** / 0.430 |
| corel16k1 | **0.02525** / 0.023 | **0.97932** / 0.977 | 0.06111 / 0.064 | **0.21204** / 0.167 |
| corel5k | 0.01060 / 0.020 | **0.98954** / 0.988 | 0.03883 / 0.046 | **0.20401** / 0.191 |
| delicious | 0.00051 / 0.004 | **0.98069** / 0.979 | 0.12322 / 0.124 | **0.32018** / 0.233 |

</details>

<details>
<summary>MATLAB esoft12 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| emotions | **0.34299** / 0.290 | **0.81674** / 0.787 | **0.68767** / 0.613 | **0.70386** / 0.647 |
| scene | **0.74815** / 0.655 | **0.92678** / 0.909 | **0.79718** / 0.746 | **0.78956** / 0.738 |
| yeast | **0.24195** / 0.204 | **0.80836** / 0.794 | **0.43951** / 0.359 | **0.67938** / 0.645 |
| birds | **0.52744** / 0.487 | **0.95853** / 0.951 | **0.38271** / 0.127 | **0.53228** / 0.277 |
| genbase | **0.97856** / 0.973 | **0.99913** / 0.999 | 0.74296 / 0.725 (inferred) | **0.99075** / 0.989 |
| medical | **0.70716** / 0.683 | 0.98995 / 0.990 | **0.36518** / 0.330 | **0.81578** / 0.812 |
| enron | **0.16216** / 0.143 | 0.95075 / 0.951 | 0.17535 / 0.197 | **0.57507** / 0.573 |
| languagelog | **0.23959** / 0.162 | **0.98496** / 0.830 | 0.04879 / 0.398 | 0.20836 / 0.577 |
| rcv1s1 | 0.12470 / 0.137 | 0.97166 / 0.973 | **0.28995** / 0.209 | **0.49021** / 0.432 |
| bibtex | **0.21414** / 0.176 | 0.98645 / 0.988 | **0.34981** / 0.250 | **0.49248** / 0.418 |
| corel16k1 | **0.02265** / 0.015 | 0.97934 / 0.981 | **0.05754** / 0.045 | **0.22365** / 0.137 |
| corel5k | 0.00908 / 0.012 | 0.98999 / 0.990 | **0.03120** / 0.030 | **0.19589** / 0.167 |
| delicious | 0.00024 / 0.004 | 0.98006 / 0.982 | **0.10160** / 0.096 | **0.33880** / 0.223 |

</details>

## Citation

```bibtex
@article{sun2018occ,
  author  = {Sun, Lu and Kudo, Mineichi},
  title   = {Optimization of classifier chains via conditional likelihood maximization},
  journal = {Pattern Recognition},
  volume  = {74},
  pages   = {503--517},
  year    = {2018},
  doi     = {10.1016/j.patcog.2017.09.034},
  url     = {https://doi.org/10.1016/j.patcog.2017.09.034}
}
```
