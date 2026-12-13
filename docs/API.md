# API and rule export

The three model classes share the same Gaussian fuzzification and feature relevance mechanism.

| Class / function | Purpose |
|---|---|
| `enfs_uni0_reg.ENFS_Uni0_Reg` | Paper-style model, ELM pseudoinverse and RLS |
| `stable_reg.RefinedReg` | Regularized, bounded-memory evolving model |
| `offline_reg.OfflineReg` | Full-batch regression; fixed during testing |
| `fit(X, y)` | Fit premises, relevance weights and output layer from training data |
| `predict(X)`, `predict_one(x)` | Continuous predictions without updating the model |
| `learn_one(x, y)`, `partial_fit(X, y)` | Evolving modes: update after prediction and label arrival |
| `snapshot()` | Current rule parameters and persistent IDs |
| `explain_one(x)` | Numerical memberships, rule activations, weights and additive contributions |
| `fuzzy_rules.rule_records(model, feature_names)` | Structured linguistic rules in original input units |
| `fuzzy_rules.format_rule(rule, min_weight=0.0)` | Human-readable weighted IF–THEN rule |
| `fuzzy_rules.export_rules(model, directory, feature_names)` | Full/compact TXT, CSV, JSON |
| `fuzzy_rules.explain_prediction(model, x, feature_names)` | Local explanation with linguistic antecedents and exact contributions |
| `fuzzy_rules.predict_from_rules(exported, X)` | Evaluate the exported numerical rule base |
| `stable_reg.similarity_consistency(model, reference_X, target_scale=...)` | Geometric/functional similarity, consequent similarity, consistency and coverage |
| `enfs_uni0_reg.similarity_consistency(...)` | Corresponding diagnostic for the historical profile |

Model inputs are finite numeric arrays of shape (n_samples, n_features), with a one-dimensional continuous target. Scaling is fitted inside the model using training data. Instantiate a new model for each split.

## Feature importance comparison

The regression FWSCR is implemented by `FWSCR` in `enfs_uni0_reg.py`. The current global vector is available as `model.sep.weights`. Inspect the class implementation and [Sensors, Section 4](https://doi.org/10.3390/s22145446) for the separability criterion and the auxiliary target discretization. Select `weighting='lofo'` or `weighting='single'` when constructing a model. These are learned relevance scores, not causal effects.

When comparing another fuzzy regressor with mutual-information relevance, estimate all weights using training data only, retain their original numerical values, document normalization and any random seed, and evaluate on an identical held-out set. A controlled weight-only comparison should also hold premises, logical operators and consequent-fitting policy fixed. A cross-architecture comparison includes differences beyond the weights.

## Interchange format

The long-form rules.csv contains one row per antecedent per rule.

| Field | Interpretation |
|---|---|
| id | Stable rule identifier in this model |
| operator | AND, OR, UNI or MIXED |
| support | Number of assigned observations |
| coefficient | Signed linear output coefficient |
| feature | Original feature name |
| label | Ordinal linguistic term for the center |
| rank, n_levels | Center rank and total distinct centers in the snapshot |
| center, sigma | Gaussian parameters in original feature units |
| weight | Antecedent impact in [0,1] |

The JSON additionally stores the model bias, target name and grouped antecedents. The output is bias + sum(coefficient * activation). Do not interpret one coefficient as the complete target prediction. The exact numerical export is distinct from the compact linguistic display; low-impact terms omitted in the display remain in the model. For cross-model semantic comparisons, align linguistic terms to shared numerical anchors or compare membership functions directly; equal ordinal labels alone do not guarantee equivalent meaning.

See the [WSN example](../example_output/wsn/rules.csv) and [local explanation](../example_output/wsn/explanation.json). The observation has target 84 and prediction approximately 81.11; the bias and contributions reconstruct that prediction.
