# ENFS-Uni0-reg

**Interpretable fuzzy neural networks for regression — offline and evolving learning in Python.**

ENFS-Uni0-reg combines data-driven Gaussian fuzzification through Autonomous Data Partitioning (ADPA), feature relevance for regression (FWSCR), logical fuzzy neurons and a linear neural output layer. The architecture is described in:

Paulo Vitor de Campos Souza, Edwin Lughofer, and Huoston Rodrigues Batista. *An Explainable Evolving Fuzzy Neural Network to Predict the k Barriers for Intrusion Detection Using a Wireless Sensor Network*. **Sensors**, 22(14), 5446 (2022). [Paper](https://doi.org/10.3390/s22145446).

The Python implementation provides the paper-style architecture and a refined profile for numerical stability. It supports both batch regression and evolving learning, with interpretable fuzzy rules and local prediction explanations.

## Installation

```sh
pip install -r requirements.txt
```

Python 3 with NumPy, pandas, scikit-learn and Matplotlib.

## Offline regression

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from offline_reg import OfflineReg
from fuzzy_rules import export_rules, explain_prediction

X, y = load_diabetes(return_X_y=True, scaled=False)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = OfflineReg(X.shape[1]).fit(X_train, y_train)
y_pred = model.predict(X_test)
print('RMSE:', mean_squared_error(y_test, y_pred)**0.5)

names = load_diabetes().feature_names
export_rules(model, 'rules', names, target_name='disease progression', categorical_features={'sex'})
explanation = explain_prediction(model, X_test[0], names, categorical_features={'sex'})
print(explanation['prediction'])
```

`OfflineReg` trains on the entire training set in one batch. Its Gaussian functions, feature weights, logical operators and consequent coefficients stay fixed at inference time. The default profile uses AND/OR neurons and a regularized ELM output layer. `mode='OR'` selects the logical connective used in the Sensors experiments. Instantiate a new model for every cross-validation fold.

## Evolving regression

```python
from stable_reg import RefinedReg

model = RefinedReg(X.shape[1]).fit(X_train[:60], y_train[:60])
for x, y_true in zip(X_train[60:], y_train[60:]):
    y_pred = model.predict_one(x)   # predict before the target is used
    model.learn_one(x, y_true)
```

The refined profile uses a regularized ELM and recalibrates the output layer on a causal window of up to 512 labeled observations as the Gaussian rule base evolves. Set `window=None` for regularized recursive updating without replay. The paper-style profile, `ENFS_Uni0_Reg(n_features, mode='OR')` in `enfs_uni0_reg.py`, uses a pseudoinverse followed by RLS. See [method details](docs/METHOD_AND_EXPERIMENTS.md) for all settings and experimental protocols.

## Interpretable fuzzy rules

The rule export follows the center ordering of the historical MATLAB rule generator and the weighted linguistic descriptions in Section 6.5 of the Sensors article. Learned Gaussian centers and widths are exported in the original input units. Each rule includes its stable ID, logical operator, feature importance weights, support and signed output coefficient.

```python
from fuzzy_rules import rule_records, format_rule, export_rules, explain_prediction

for rule in rule_records(model, names, target_name='disease progression', categorical_features={'sex'}):
    print(format_rule(rule))

export_rules(model, 'rules', names, target_name='disease progression', min_weight=0.1, categorical_features={'sex'})
local = explain_prediction(model, X_test[0], names, categorical_features={'sex'})
```

The export produces full and compact linguistic rule descriptions (`rules.txt`, `rules_compact.txt`), a long-form table (`rules.csv`) and numerical parameters (`rules.json`). Compact descriptions omit low-weight terms only from the display. Labels are ordinal descriptors of learned centers within a rule-base snapshot; their meaning is tied to the associated membership functions. For evolving models, stable rule IDs identify rules across snapshots, whereas linguistic ranks may change as rules evolve. Supply `categorical_features` for numerically coded categories to display their Gaussian centers without assigning low/high semantics. This is a display option, not a categorical membership model.

The model predicts `bias + sum(rule_activation * coefficient)`. Consequently, signed coefficients and local contributions should be interpreted in the context of the complete rule base. The local explanation exposes memberships, activations and signed contributions, whose sum with the bias reconstructs the prediction.

The package also provides Gaussian and functional rule similarity, consequent similarity, consistency and completeness through `stable_reg.similarity_consistency` for refined models and `enfs_uni0_reg.similarity_consistency` for the paper-style model. Use a fixed, training-derived target scale and a common reference set when comparing rule bases.

## Examples and evaluation

- `python demo.py`: evolving regression example.
- `python examples/offline_demo.py`: offline train/test, linguistic rules and local explanation.
- `python verify_refinement.py` and `python verify_offline.py`: numerical and functional checks.
- `python offline_benchmark.py --wsn /path/to/data.csv --ett /path/to/ETTh1.csv`: paired offline benchmark, including rule visualizations.

### Offline regression — RMSE

| Dataset | Linear Ridge | ENFS OR | ENFS AND/OR |
|---|---:|---:|---:|
| WSN | 22.34 | 18.49 | 23.48 |
| Diabetes | 56.24 | 78.08 | 62.49 |
| ETTh1, segment 1 | 0.970 | 1.966 | 2.110 |
| ETTh1, segment 2 | 0.889 | 0.998 | 1.022 |
| ETTh1, segment 3 | 0.931 | 2.778 | 1.787 |

WSN: 10 random 70/30 splits; Diabetes: five random 70/30 splits. ETTh1: three separate chronological 70/30 splits within 1,500 input/next-hour target pairs. All methods use the same split per run; input scaling is estimated on training data. Each table entry is a mean per-run RMSE; ETTh1 entries are single-segment results. See `offline_runs.csv` and `offline_summary.csv`.

### Evolving regression — RMSE

| Dataset | Incremental linear | Refined AND/OR |
|---|---:|---:|
| WSN | 23.27 | 14.36 |
| Diabetes | 55.65 | 57.43 |
| ETTh1, segment 1 | 1.226 | 1.329 |
| ETTh1, segment 2 | 0.925 | 0.974 |
| ETTh1, segment 3 | 0.845 | 0.889 |

The evolving table reports the earlier exploratory evaluation using 20% initial training and causal predict-then-update on the remaining data. The refined settings were chosen in that evaluation. Offline and evolving scores use different protocols and should not be directly compared. Data and run specifications are documented in [method details](docs/METHOD_AND_EXPERIMENTS.md). WSN is a simulated dataset, while ETTh1 contains measured transformer data.

![Evolving regression results](reference_results.svg)

## Comparing feature weighting methods

To compare FWSCR against alternative relevance estimators such as mutual information for regression, use identical training/test partitions, feature ordering and training-only preprocessing. Export the complete rule bases with the same schema; compare learned weights, Gaussian parameters, linguistic descriptions and predictive metrics. The impact weights in this model are shared across rules; different models can instead learn rule-specific weights. Use a common reference set and aligned features for functional comparisons.

- [Function reference and rule export schema](docs/API.md)
- [WSN example: full linguistic rules](example_output/wsn/rules.txt)
- [WSN example: structured rule parameters](example_output/wsn/rules.csv)
- [WSN example: local prediction explanation](example_output/wsn/explanation.json)
- [WSN membership functions](example_output/wsn/membership_functions.svg) and [signed rule contributions](example_output/wsn/local_contributions.svg)

## Citation

Please cite the Sensors article when using ENFS-Uni0-reg as a reference in academic work. Citation metadata are provided in `CITATION.cff`. Cite the software release as well once it has a versioned repository citation.
