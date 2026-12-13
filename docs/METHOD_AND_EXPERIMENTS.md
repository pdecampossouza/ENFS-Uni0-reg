# ENFS-Uni0-reg — Method and experimental details

Python implementation and numerical refinement of the evolving fuzzy neural regression architecture described by:

**Paulo Vitor de Campos Souza, Edwin Lughofer, and Huoston Rodrigues Batista (2022).** *An Explainable Evolving Fuzzy Neural Network to Predict the k Barriers for Intrusion Detection Using a Wireless Sensor Network*. Sensors, 22(14), 5446. https://doi.org/10.3390/s22145446

This Python implementation follows the published architecture and the revised classification implementation at https://github.com/pdecampossouza/ENFS-Uni0. The Python experiments use the protocols and settings documented below, rather than the original MATLAB environment and partitions.

## Evolving learning profiles

- `ENFS_Uni0_Reg(n_features, mode='OR')` in `enfs_uni0_reg.py`: paper-style architecture, ADPA, Gaussian memberships, LOFO FWSCR, ELM pseudoinverse and scalar RLS. OR matches the reported Sensors experiment. Exact original MATLAB version, settings and partitions are unavailable. This profile can be ill-conditioned, especially in higher dimensions.
- `RefinedReg(n_features)` in `stable_reg.py`: **refined profile**, original Gaussian widths, same ADPA births and centers, same LOFO FWSCR, seeded AND/OR endpoint assignment (`random_state=42`), ridge penalty `1/q0=0.001` on non-bias coefficients, and causal recalibration on at most 512 labeled observations. The signed additive output remains `bias + sum(activation * coefficient)`. This is not a pure single-pass RLS model: it stores and revisits a bounded window. The consistent ridge head supports pure recursive updating with `window=None`, but that is not the recommended profile from the diagnostic results. The OR variant is `RefinedReg(n_features, mode='OR')`; no dataset-specific configuration selection is recommended.

The 512-observation profile was selected after exploratory sensitivity tests; results are not unbiased estimates of a final selected model. Preserve the paper-style profile for historical comparison. The mixed configuration reflects the original family of logical neurons, not the exact OR-only experiment in Sensors.

## Usage

```python
import numpy as np
from enfs_uni0_reg import ENFS_Uni0_Reg
from stable_reg import RefinedReg

rng = np.random.default_rng(42)
X = rng.normal(size=(300, 3))
y = X[:, 0] - 0.6 * X[:, 1] + np.sin(X[:, 2])
model = RefinedReg(X.shape[1]).fit(X[:60], y[:60])
errors = []
for x, t in zip(X[60:], y[60:]):
    pred = model.predict_one(x)  # predict first
    errors.append(pred - t)
    model.learn_one(x, t)        # then reveal target and update
print('RMSE', np.sqrt(np.mean(np.square(errors))))
print(model.explain_one(X[-1]))
```

Install dependencies with `pip install -r requirements.txt`. Run `python verify_refinement.py` for functional checks; `python demo.py` for a short executable example. Fit scaling uses only the warmup set. The fuzzy explanation includes actual Gaussian memberships, learned weights, logical operator, signed coefficient, and exact additive contributions. Use `stable_reg.similarity_consistency` for refined models; the base diagnostic uses original widths. The reported coverage and consistency scores are diagnostics, not human interpretability validation. Crossing-height geometric similarity is insensitive to width changes with equal centers; inspect widths separately. Raw signed coefficients are contributions, not standalone rule target estimates.

## Experimental protocol and results

Data not included. Supply the original LT-FS-ID CSV (182 rows, four predictors, final column target) from UCI dataset 715: https://archive.ics.uci.edu/dataset/715/lt%2Bfs%2Bid%2Bintrusion%2Bdetection%2Bin%2Bwsns . ETTh1 from https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small . Diabetes from scikit-learn (`load_diabetes(scaled=False)`). WSN is Monte Carlo-generated; WSN and Diabetes are shuffled pseudo-streams, not measured chronological drift. Ten WSN seeds 10–19, 36 warmup/146 online and 127 train/55 static; five Diabetes seeds 3–7, 88 warmup/354 online. ETTh1: three disjoint segments starting at indices 0, 5000 and 10000 (zero-based), 1500 input/next-hour target pairs, 300 warmup/1200 test-then-learn. The last segment was not used in previous investigations, but it was included in this refinement selection. Each dataset uses identical paired splits across compared methods. Means of per-run RMSE; overlapping permutations do not constitute independent datasets. No inferential significance claims. The fixed TS comparator is a first-order Takagi–Sugeno model with fixed Gaussian premises and recursive linear consequent training, not full ANFIS.

Run from a fresh working directory containing the package:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiment.py --wsn /path/to/data.csv --ett /path/to/ETTh1.csv --suite wsn
python experiment.py --wsn /path/to/data.csv --ett /path/to/ETTh1.csv --suite diabetes
python experiment.py --wsn /path/to/data.csv --ett /path/to/ETTh1.csv --suite ett
python weighting_control.py --wsn /path/to/data.csv --ett /path/to/ETTh1.csv
python memory_control.py --ett /path/to/ETTh1.csv --suite diabetes
python memory_control.py --ett /path/to/ETTh1.csv --suite ett
python final_wsn.py --wsn /path/to/data.csv
python figures.py
```

`weighting_control.py` resumes already completed pairs if `weighting_runs.csv` exists; remove it before a fresh full rerun. Archived summary and per-run CSV files are in the package; raw observations and sample-level traces are not redistributed. Re-run the scripts to generate traces and the plot. The interrupted weighting run was completed by resuming the last five pairs; the saved per-run scores cover all 112 pairs. The full trace for that particular resumed run was not retained; it is not used in `figures.py`.

**Exploratory labels.** Some early variant identifiers in `experiment.py` and `weighting_control.py` contain OR while their constructors leave the mode implicit, which uses the endpoint default. The archived results and code retain those original identifiers. For connective-specific comparisons, rely on the explicit mode settings in `memory_control.py`, `final_wsn.py` and `offline_benchmark.py`.

| Prequential dataset | Linear | Refined AND/OR | Relative RMSE |
|---|---:|---:|---:|
| WSN | 23.2703 | 14.3592 | -38.3% |
| Diabetes | 55.6531 | 57.4257 | +3.2% |
| ETTh1 first | 1.2256 | 1.3285 | +8.4% |
| ETTh1 second | 0.9251 | 0.9741 | +5.3% |
| ETTh1 third | 0.8455 | 0.8888 | +5.1% |

See `recommended_profile.csv` for unrounded results; all candidate results are retained. The WSN static OR refined RMSE is 18.49 vs 22.34 linear; mixed refined RMSE is 23.48. The fixed TS comparator obtained 8.50 online on WSN, outperforming the refined model. The selected profile is a compromise, not a universal winner. The previous extreme unregularized Diabetes RMSE is retained, not used as a claim about MATLAB. RMS Gaussian widths reduced saturation but were not uniformly helpful, so original widths were retained. Single-feature FWSCR reduced saturation and improved Diabetes but was worse than LOFO on WSN. No claim that these adjustments belong to the 2022 published procedure.

## Limitations and future comparisons

The refined profile is bounded-memory rather than strict single-pass. Window storage scales as O(W*d), rule activations O(W*L*d) temporary memory, head matrices O(L^2); refitting the current activation matrix and normal equations costs O(W*L*d + W*L^2 + L^3) per update, in addition to premise/FWSCR updates. ADPA rule growth is not bounded by the sample window unless a separate rule budget is explicitly supplied. The implemented refit uses regularized normal equations, validated against augmented least squares on stress cases; extreme scaling can still require a more stable factorization. Further independent evaluation is appropriate for broader performance comparisons. For fair comparisons of new geometry or logical operators, share the same consequent-training policy, feature preprocessing and memory budget.

## Offline learning and linguistic rule export

`OfflineReg` uses the full training set and regularized ELM, with the same ADPA, FWSCR and selectable logical neurons. It does not update on test observations. The offline benchmark reports 72 paired model runs (18 splits x 4 profiles) in `offline_runs.csv`. `fuzzy_rules.py` orders distinct centers per feature and assigns ordinal labels, including rank qualifiers for more than seven distinct centers. The structured export retains exact Gaussian parameters, weights, operator and signed coefficients in the original units. The same export works with the evolving profiles; linguistic labels describe each snapshot, and compact descriptions are for display. The numerical checker independently evaluates exported rules and compares their predictions to the fitted model.

The repository includes a compact WSN example with all 11 learned rules, a local explanation and SVG figures generated from the archived numerical results. Use the included offline example and benchmark scripts to generate additional rule exports, numerical matrices and full-size plots.
