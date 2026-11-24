"""Canonical tactical state configuration, including legacy conversion."""
from copy import deepcopy
from .hibernation import SMAHibernation


def normalize_state_params(params: dict) -> dict:
    result = deepcopy(params)
    legacy = result.pop('hibernation', {})
    states = result.setdefault('states', [])
    if legacy:
        settings = SMAHibernation(**legacy)
        if settings.enabled:
            def gate(condition, threshold):
                return {'symbol': settings.symbol, 'indicator': 'sma',
                        'indicator_period': settings.window,
                        'require': [{'condition': condition, 'value': threshold}]}
            name = 'Overheating'
            names = {s.get('name') for s in states}
            suffix = 2
            while name in names:
                name = f'Overheating ({suffix})'
                suffix += 1
            states.insert(0, {'name': name, 'candidates': ['CASH'],
                              'when': [gate('above', settings.threshold_percent)],
                              'release': [gate('below', 0), gate('above', 0)],
                              'select': {'direction': 'strongest', 'count': 1, 'window': 10}})
    for state in states:
        for key in ('when', 'release'):
            gates = state.get(key)
            if gates is not None and not isinstance(gates, list):
                state[key] = [gates]
    return result
