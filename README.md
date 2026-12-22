# oCC

[Optimization of classifier chains via conditional likelihood maximization](https://doi.org/10.1016/j.patcog.2017.09.034)

## Run the bundled example

Run from this repository's root in MATLAB or GNU Octave. The enhanced presets need no external binary solver. Keep the legacy dependencies in `func/` off the search path.

~~~matlab
test_occ
addpath('benchmarks')
names = {'scene'};
[R,C] = reproduce_occ('data','','soft13',names,'recorded');
disp(C.delta)
disp([C.hits C.total])
~~~

The six columns of `R` are exact match, Hamming score, Macro-F1, Micro-F1, fit seconds and prediction seconds. Higher is better for the four scores. `C.delta` subtracts the published mean from each observed score. Reference values are read only after fitting and scoring.

## Train and predict

Use N rows of features in `X`, binary labels of shape L by N in `Y`, and D matching feature columns in `Xt`. Each output column contains the predictions for one test example.

Train optimized classifier chains with label-specific input masks. The enhanced variants use calibrated masked ridge models and soft parent responses. The paper used linear LIBLINEAR and optimized discrete feature counts. These variants cap direct inputs at 240 per single-chain node and 160 per ensemble node, and use up to 24 preceding labels. No auxiliary full-input model is enabled.

V13 adjusts feature counts to minority-class support and stores wide sparse targets compactly. On eligible binary inputs it reweights selected features by frequency while preserving the mean direct score. Calibration uses a training holdout for the single chain and out-of-bag scores for the ensemble. Ten ensemble members each sample roughly 75% of rows and 50% of columns. Binary subspaces are paired to reduce overlap. Select V13 explicitly as shown below.

~~~matlab
addpath('benchmarks')
o = occ_profile(X,'v13');
[P,margin,m] = oCC(X,Y,Xt,o);
[E,ensembleMargin,me] = EoCC(X,Y,Xt,o);
assert(isequal(E,double(ensembleMargin>=0)))
Q = oCC_predict(m,Xt,512);
~~~

Use `soft13` for oCC and `esoft13` for EoCC. Each is scored against its own column. In Table 5 the EoCC Genbase Macro-F1 entry reads `725`. The CSV marks 0.725 as inferred from the range and tied rank. This value is excluded from the 51 direct ensemble comparisons. The LanguageLog Hamming scores of 0.836 and 0.830 are kept as printed.

## Reproduce the published-table comparison

The [data guide](benchmarks/datasets.md) documents the sources, checksums and preprocessing differences. The [reference file](benchmarks/paper_targets.csv) lists Pattern Recognition 74 (2018), Tables 3–6, with printed page numbers. Prepare the 13 datasets in a new directory with Python, NumPy and SciPy. Birds requires libarchive with RAR support and the Python package libarchive-c.

~~~sh
python3 benchmarks/fetch_data.py --suite oCC --out prepared --cache raw
~~~

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[R,C] = reproduce_occ('prepared','','soft13',[],'recorded',seeds);
[E,Ce] = reproduce_occ('prepared','','esoft13',[],'recorded',seeds);
disp([C.hits C.total])
~~~

Each row averages five folds over all specified split seeds. All labels are included in Macro-F1. A zero denominator contributes zero. Pass a new output directory as the second argument to save detailed records containing test indices, labels and predictions. Keep those records private. The recorded plans enable the same splits across runtimes. They are independently generated because the papers did not provide the historical indices.

Comparisons are descriptive. Development used public benchmarks including the splits from seeds 1 and 23. The other splits have also appeared in prior evaluation rounds. The datasets, solver, hardware and random partitions can differ from the publication. Genbase excludes the protein ID. RCV1 has binary inputs here. Local measurements used Octave 9.4 and a single BLAS thread per process. Run each project in a separate session to keep the metric function signatures isolated.

## Measured results

[MATLAB R2026b benchmark](https://github.com/futuresun912/oCC/actions/runs/50971641206) runs both versions on the same five recorded five-fold plans, alternating version order across datasets and seeds. Each count is the number of dataset and metric means at least as high as the published figure, before rounding. The Octave column is an independent run of the same code on the same plans. Different internal random draws and floating-point computations can change results.

| Preset | MATLAB V12 | MATLAB V13 | V13 excluding seeds 1 and 23 | Octave V13 | Faster datasets in MATLAB | Total time in MATLAB, V12 → V13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `soft13` | 40/52 | **43/52** | 42/52 | 43/52 | 9/13 | 182.23 s → 163.16 s |
| `esoft13` | 38/51 | **40/51** | 40/51 | 40/51 | 11/13 | 409.70 s → 361.20 s |

Times include training, calibration and prediction. The two versions ran on the same runner. Small timing changes can reflect measurement noise. The workflow runs on demand from Actions under **Published benchmark**. Its log emits one `PAPER_ROW` per fold.

Relative to V12, `soft13` improved 19 directly comparable means, tied 24 within 1e-12 and declined on 9. Relative to V12, `esoft13` improved 14 directly comparable means, tied 24 within 1e-12 and declined on 13. The counts above use the same preset for all datasets within each row. The subset excluding seeds 1 and 23 checks sensitivity to the split. It reuses public data.

The single chain regained the Enron and Corel16k1 Macro-F1 matches lost in V12 and crossed the Delicious Macro-F1 target. Mean exact match and Hamming score across the 13 datasets decreased slightly.

EoCC crossed the Hamming score targets on Enron and Corel5k. On Corel5k the change from 0.989995 to 0.990019 crosses 0.990 before rounding. Both means round to 0.990, so the difference is small relative to the reporting precision. On RCV1s1, ensemble Macro-F1 decreased by 0.01387.

On LanguageLog, MATLAB EoCC Macro-F1 changed from 0.04879 to 0.11604 and Micro-F1 from 0.20836 to 0.31669. Both remain below the published values. Our copy has 304 distinct label sets compared with 286 in Table 2. It contains 1,256 unique feature vectors among 1,460 rows.

An additional Octave five-fold check grouped identical LanguageLog inputs together. On that split EoCC Macro-F1 rose from 0.04360 to 0.11015 and Micro-F1 from 0.20947 to 0.28220. Exact match fell from 0.23356 to 0.13630 and Hamming score from 0.98500 to 0.97879. The loss in exact match was concentrated in the fold containing 187 identical inputs with empty label sets. The other four folds improved. This check uses one extra split and is excluded from the table.

<details>
<summary>MATLAB soft13 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| emotions | **0.33221** / 0.270 | **0.80741** / 0.767 | **0.68462** / 0.580 | **0.69783** / 0.606 |
| scene | **0.74250** / 0.669 | **0.92455** / 0.900 | **0.79170** / 0.724 | **0.78318** / 0.715 |
| yeast | **0.24609** / 0.210 | **0.80309** / 0.787 | **0.41804** / 0.410 | **0.66703** / 0.636 |
| birds | **0.52062** / 0.496 | **0.95669** / 0.951 | **0.38307** / 0.177 | **0.50983** / 0.300 |
| genbase | 0.97916 / 0.985 | **0.99913** / 0.999 | 0.74708 / 0.758 | 0.99067 / 0.993 |
| medical | **0.70593** / 0.694 | **0.99031** / 0.990 | **0.38906** / 0.387 | **0.82631** / 0.811 |
| enron | **0.14465** / 0.140 | **0.94739** / 0.946 | **0.20002** / 0.194 | **0.57654** / 0.532 |
| languagelog | **0.25356** / 0.161 | **0.98328** / 0.836 | 0.07851 / 0.365 | 0.25136 / 0.579 |
| rcv1s1 | 0.12583 / 0.148 | **0.97097** / 0.967 | **0.29155** / 0.235 | **0.45877** / 0.394 |
| bibtex | **0.22385** / 0.163 | **0.98636** / 0.985 | **0.35760** / 0.328 | **0.48557** / 0.430 |
| corel16k1 | **0.02829** / 0.023 | **0.97882** / 0.977 | **0.07078** / 0.064 | **0.22478** / 0.167 |
| corel5k | 0.01100 / 0.020 | **0.98922** / 0.988 | 0.04337 / 0.046 | **0.22479** / 0.191 |
| delicious | 0.00060 / 0.004 | **0.98016** / 0.979 | **0.12985** / 0.124 | **0.33098** / 0.233 |

</details>

<details>
<summary>MATLAB esoft13 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| emotions | **0.34299** / 0.290 | **0.81674** / 0.787 | **0.68767** / 0.613 | **0.70386** / 0.647 |
| scene | **0.74815** / 0.655 | **0.92678** / 0.909 | **0.79718** / 0.746 | **0.78956** / 0.738 |
| yeast | **0.24195** / 0.204 | **0.80836** / 0.794 | **0.43951** / 0.359 | **0.67938** / 0.645 |
| birds | **0.52744** / 0.487 | **0.95853** / 0.951 | **0.38271** / 0.127 | **0.53228** / 0.277 |
| genbase | **0.97856** / 0.973 | **0.99913** / 0.999 | 0.74296 / 0.725 (inferred) | **0.99075** / 0.989 |
| medical | **0.70716** / 0.683 | 0.98995 / 0.990 | **0.36518** / 0.330 | **0.81578** / 0.812 |
| enron | **0.15123** / 0.143 | **0.95195** / 0.951 | 0.18171 / 0.197 | **0.59729** / 0.573 |
| languagelog | **0.26808** / 0.162 | **0.98237** / 0.830 | 0.11604 / 0.398 | 0.31669 / 0.577 |
| rcv1s1 | 0.13543 / 0.137 | 0.97193 / 0.973 | **0.27608** / 0.209 | **0.48672** / 0.432 |
| bibtex | **0.21763** / 0.176 | 0.98676 / 0.988 | **0.34254** / 0.250 | **0.49250** / 0.418 |
| corel16k1 | **0.02185** / 0.015 | 0.97974 / 0.981 | **0.05511** / 0.045 | **0.21684** / 0.137 |
| corel5k | 0.00892 / 0.012 | **0.99002** / 0.990 | **0.03118** / 0.030 | **0.19483** / 0.167 |
| delicious | 0.00024 / 0.004 | 0.98006 / 0.982 | **0.10042** / 0.096 | **0.33865** / 0.223 |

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
