"""Batch-only ENFS-Uni0-reg with the same ADPA, FWSCR and logical neurons."""
from stable_reg import RefinedReg


class OfflineReg(RefinedReg):
    """Fit all training observations once; predict with fixed fuzzy rules.

    Defaults: original Gaussian widths, LOFO FWSCR, seeded AND/OR and ridge ELM.
    Set mode='OR' for the connective used in Sensors (2022). The online memory
    window is disabled: every training observation contributes to the batch fit.
    """
    def __init__(self, n_features, *, mode='endpoints', **kwargs):
        if 'window' in kwargs:
            raise TypeError('OfflineReg has no online memory window')
        super().__init__(n_features, mode=mode, window=None, **kwargs)

    def learn_one(self, x, y):
        raise RuntimeError('OfflineReg is batch-only; use RefinedReg for online learning')

    def partial_fit(self, X, y):
        raise RuntimeError('OfflineReg is batch-only; create a fresh model to refit')
