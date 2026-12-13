"""Read-only rule export for the batch and evolving ENFS-Uni0-reg models.

The linguistic scheme follows the center ordering in historical generateRules.m
and the weighted antecedent descriptions in Sensors (2022), Sec. 6.5.
Labels describe ranks among learned centers, not independently elicited terms.
The signed linear head is additive, not a normalized Sugeno weighted average.
"""
from pathlib import Path
import csv
import json
import numpy as np

_TERMS = {
    1: ('single region',), 2: ('low', 'high'),
    3: ('low', 'medium', 'high'),
    4: ('low', 'medium-low', 'medium-high', 'high'),
    5: ('very low', 'low', 'medium', 'high', 'very high'),
    6: ('very low', 'low', 'medium-low', 'medium-high', 'high', 'very high'),
    7: ('extremely low', 'very low', 'low', 'medium', 'high', 'very high', 'extremely high'),
}


def rule_records(model, feature_names=None, *, target_name='target', categorical_features=()):
    """Structured rules with actual parameters in original feature units."""
    if not model.fitted:
        raise RuntimeError('fit first')
    names = list(feature_names) if feature_names is not None else [f'x{i+1}' for i in range(model.d)]
    if len(names) != model.d or len(set(names)) != model.d:
        raise ValueError('supply one distinct name per input feature')
    if not all(isinstance(n,str) and n.strip() for n in names):
        raise ValueError('feature names must be nonempty strings')
    categorical = set(categorical_features)
    if not categorical.issubset(names):
        raise ValueError('categorical feature names must appear in feature_names')
    if model.neuron is not None:
        raise ValueError('linguistic export supports built-in logical operators')
    snap = model.snapshot()
    centers = np.stack([r['center'] for r in snap]) * model.scale + model.offset
    levels = [np.unique(centers[:,j]) for j in range(model.d)]
    out = []
    for i, r in enumerate(snap):
        sig = np.asarray(r['sigma']) * model.scale
        ants = []
        for j, name in enumerate(names):
            c = float(centers[i,j]); rank = int(np.searchsorted(levels[j], c)) + 1; n = len(levels[j])
            term = (_TERMS[n][rank-1] if n in _TERMS else
                    f'{_TERMS[5][int(4*(rank-1)/(n-1)+0.5)]} (level {rank} of {n})')
            if name in categorical:
                term = f'coded region (center {c:.6g})'
            ants.append({'feature':name,'label':term,'rank':rank,'n_levels':n,
                         'center':c,'sigma':float(sig[j]),'weight':float(r['weights'][j])})
        out.append({'id':int(r['id']),'operator':r['operator'],'support':int(r['support']),
                    'target':str(target_name),'coefficient':float(r['consequent']),'antecedents':ants})
    return out


def format_rule(rule, *, min_weight=0.0):
    """Readable rule. Positive thresholds simplify DISPLAY only.

    Preserve the operator (including UNI/MIXED); do not imply that a signed
    coefficient alone predicts the target or that a hidden term was pruned.
    """
    if not 0 <= min_weight <= 1:
        raise ValueError('min_weight must be in [0,1]')
    op = rule['operator']
    # A MIXED zero-weight term can affect branch selection, so never hide it
    # at threshold zero. Positive thresholds are explicitly display-only.
    kept = [a for a in rule['antecedents'] if a['weight'] >= min_weight]
    if not kept:
        kept = list(rule['antecedents'])
    terms = [f"({a['feature']} is {a['label']}) with impact {a['weight']:.3f}" for a in kept]
    premise = (f' {op} '.join(terms) if op in ('AND','OR') else f'{op}(' + '; '.join(terms) + ')')
    c = rule['coefficient']
    text = f"Rule {rule['id']}: IF {premise} THEN add {c:+.6g} x rule activation to the {rule['target']} prediction."
    if len(kept) != len(rule['antecedents']):
        text += ' [Compact display; full model unchanged.]'
    return text


def export_rules(model, directory, feature_names=None, *, target_name='target', min_weight=0.1, categorical_features=()):
    """Write full/compact rules, all premise parameters, and the linear head."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    records = rule_records(model, feature_names, target_name=target_name, categorical_features=categorical_features)
    data = {'target':target_name,'bias':float(model.head.v[0]),'rules':records,
            'prediction':'bias + sum(rule_activation * coefficient)',
            'labels':'ordered distinct centers in current rule base; ordinal, snapshot-specific; coded features use numeric center descriptions',
            'categorical_features':sorted(categorical_features)}
    (directory/'rules.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (directory/'rules.txt').write_text(f"Bias: {data['bias']:+.9g}\n"+'\n'.join(format_rule(r) for r in records)+'\n',encoding='utf-8')
    (directory/'rules_compact.txt').write_text('Display only; all original terms remain in the model.\n'+
        f"Bias: {data['bias']:+.9g}\n"+'\n'.join(format_rule(r,min_weight=min_weight) for r in records)+'\n',encoding='utf-8')
    with (directory/'rules.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['id','operator','support','coefficient','feature','label','rank','n_levels','center','sigma','weight']
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for r in records:
            for a in r['antecedents']:
                writer.writerow({**{k:r[k] for k in ('id','operator','support','coefficient')},**a})
    return data


def explain_prediction(model, x, feature_names=None, *, target_name='target', categorical_features=()):
    """Exact local decomposition, sorted by absolute additive contribution."""
    records = {r['id']:r for r in rule_records(model,feature_names,target_name=target_name,categorical_features=categorical_features)}
    out = model.explain_one(x)
    for r in out['rules']:
        rec = records[r['id']]
        r['linguistic_rule'] = format_rule(rec)
        r['antecedents'] = [dict(a,membership=float(m)) for a,m in zip(rec['antecedents'],r['memberships'])]
    out['rules'].sort(key=lambda r:abs(r['contribution']),reverse=True)
    return out


def predict_from_rules(exported, X):
    """Independent numerical evaluation of exported built-in rule parameters."""
    from enfs_uni0_reg import logical_neuron
    X = np.asarray(X,float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError('X must be a finite two-dimensional array')
    result = np.full(len(X),exported['bias'],float)
    for r in exported['rules']:
        A=r['antecedents']; c=np.array([a['center'] for a in A]); s=np.array([a['sigma'] for a in A]); w=np.array([a['weight'] for a in A])
        if len(c) != X.shape[1]: raise ValueError('feature dimension mismatch')
        with np.errstate(over='ignore',under='ignore'):
            mu=np.exp(-.5*((X-c)/s)**2)
        z=np.array([logical_neuron(row,w,r['operator']) for row in mu])
        result += r['coefficient']*z
    return result
