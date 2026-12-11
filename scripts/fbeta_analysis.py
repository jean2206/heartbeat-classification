"""Calculer le Fβ moyen de S et F et les changements de première place."""

from itertools import combinations

import numpy as np
from numpy.polynomial import Polynomial

from .selection import FALSE_ALERTS


def _fbeta_fraction(precision_s, recall_s, precision_f, recall_f):
    """Écrire la somme des deux contributions sous forme de fraction en β²."""
    numerator, denominator = Polynomial([0.0]), Polynomial([1.0])
    for precision, recall in ((precision_s, recall_s), (precision_f, recall_f)):
        if precision > 0 and recall > 0:
            factor = Polynomial([recall, precision])
            numerator = numerator * factor + precision * recall * denominator
            denominator = denominator * factor
    return numerator, denominator


def fbeta_curves(scores):
    """Ordonner les courbes selon les alertes pour départager les scores égaux."""
    ordered = scores.sort_values(FALSE_ALERTS, kind="stable", ignore_index=True)
    columns = ["Precision S", "Recall S", "Precision F", "Recall F"]
    fractions = [
        _fbeta_fraction(*metrics)
        for metrics in ordered[columns].itertuples(index=False, name=None)
    ]
    return ordered, fractions


def mean_fbeta(fn_weight, fractions):
    """Rétablir le facteur commun (1 + β²) / 2 pour obtenir le Fβ moyen."""
    return np.stack([
        (1 + fn_weight) * numerator(fn_weight) / (2 * denominator(fn_weight))
        for numerator, denominator in fractions
    ], axis=-1)


def leading_zones(fractions):
    """Déterminer les zones de première place pour des poids de 1 à 9."""
    intersections = {1.0, 9.0}
    for (left_num, left_den), (right_num, right_den) in combinations(fractions, 2):
        # Le facteur commun du Fβ s’annule dans l’égalité des scores.
        for crossing in (left_num * right_den - right_num * left_den).roots():
            if abs(crossing.imag) < 1e-8 and 1 < crossing.real < 9:
                intersections.add(round(float(crossing.real), 10))

    boundaries = np.array(sorted(intersections))
    midpoints = (boundaries[:-1] + boundaries[1:]) / 2
    leaders = mean_fbeta(midpoints, fractions).argmax(axis=1)
    zone_starts = np.r_[0, np.flatnonzero(leaders[1:] != leaders[:-1]) + 1]
    return boundaries[np.r_[zone_starts, len(leaders)]], leaders[zone_starts]
