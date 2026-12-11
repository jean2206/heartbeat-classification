"""Associer un réglage ciblé à son résultat de référence au F1 macro."""

import pandas as pd

from .selection import CONFIGURATION_COLUMNS, SELECTION_COLUMNS


TUNING = "Réglage"
BASELINE_TUNING = "F1 macro"
RECALL_TUNING = "Rappel minimal de S et F"


def compare_tuning(reference, targeted):
    """Comparer deux réglages pour les mêmes configurations et plis externes."""
    original = targeted[CONFIGURATION_COLUMNS].merge(
        reference[SELECTION_COLUMNS], on=CONFIGURATION_COLUMNS, validate="one_to_one",
    )
    if len(original) != len(targeted):
        raise ValueError("Un candidat du réglage ciblé est absent du benchmark au F1 macro.")
    return pd.concat([
        original.assign(**{TUNING: BASELINE_TUNING}),
        targeted[SELECTION_COLUMNS].assign(**{TUNING: RECALL_TUNING}),
    ], ignore_index=True)[[*CONFIGURATION_COLUMNS, TUNING, *SELECTION_COLUMNS[len(CONFIGURATION_COLUMNS):]]]
