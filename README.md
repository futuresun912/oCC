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
