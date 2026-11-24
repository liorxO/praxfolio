import unittest
from copy import deepcopy
from unittest.mock import patch

import pandas as pd
from starlette.datastructures import FormData

from praxfolio.strategies.state_config import normalize_state_params
from praxfolio.strategies.tactical_allocation import TacticalAllocationStrategy
from praxfolio.strategies.hibernation import SMAHibernation
from praxfolio.web.routes.builder.tactical_allocation import parse_params
from test_hibernation import bars


def gate(symbol, condition='above', value=0):
    return {'symbol': symbol, 'indicator': 'sma', 'indicator_period': 3,
            'require': [{'condition': condition, 'value': value}]}


class ReleaseStateTests(unittest.TestCase):
    def legacy(self):
        return {'states': [{'name': 'Invest', 'candidates': ['QQQ'], 'select': {'window': 1}}],
                'hibernation': {'enabled': True, 'window': 3, 'threshold_percent': 40}}

    def test_conversion_is_pure_idempotent_and_disabled_adds_nothing(self):
        old = self.legacy(); before = deepcopy(old)
        new = normalize_state_params(old)
        self.assertEqual(old, before)
        self.assertNotIn('hibernation', new)
        self.assertEqual(normalize_state_params(new), new)
        old['hibernation']['enabled'] = False
        self.assertEqual(len(normalize_state_params(old)['states']), 1)
        self.assertEqual(normalize_state_params({})['states'], [])

    def test_conversion_matches_old_behavior_without_lookahead(self):
        prices = [100, 100, 100, 400, 350, 330, 320, 340, 900, 100, 110]
        expected = SMAHibernation(True, window=3).cash_mask(pd.Series(prices))
        for end in range(3, len(prices)+1):
            strategy = TacticalAllocationStrategy(**normalize_state_params(self.legacy()))
            strategy.prepare_universe({'QQQ': bars('QQQ', prices[:end])})
            actual = strategy._matched_state.eq('Overheating').tolist()
            self.assertEqual(actual, expected.iloc[:end].tolist())

    def test_reordering_removes_precedence_and_dormant_states_do_not_latch(self):
        params = normalize_state_params(self.legacy())
        params['states'].reverse()
        strategy = TacticalAllocationStrategy(**params)
        strategy.prepare_universe({'QQQ': bars('QQQ', [100,100,100,400,350,330,320,340])})
        self.assertTrue(strategy._matched_state.eq('Invest').all())

    def test_release_works_with_non_cash_allocation(self):
        params = normalize_state_params(self.legacy())
        params['states'][0]['name'] = 'Temporary holding'
        params['states'][0]['candidates'] = ['VT']
        params['states'][0]['select']['window'] = 1
        strategy = TacticalAllocationStrategy(**params)
        strategy.prepare_universe({'QQQ': bars('QQQ', [100,100,100,400,350,330,320,340]),
                                   'VT': bars('VT', [10]*8)})
        self.assertEqual(strategy._selection.iloc[4], frozenset({'VT'}))
        self.assertEqual(strategy._selection.iloc[7], frozenset({'QQQ'}))

    def test_sequence_needs_later_bars_and_releases_to_next_state(self):
        states = [{'name':'Remember', 'candidates':['CASH'], 'when':[gate('ENTRY')],
                   'release':[gate('FIRST'),gate('SECOND')]},
                  {'name':'Fallback', 'candidates':['QQQ'], 'select':{'window':1}}]
        signals={'ENTRY':[False,True,False,False,False],
                 'FIRST':[False,False,True,False,False],
                 'SECOND':[False,False,True,True,False]}
        def trigger(g, universe, calendar):
            return pd.Series(signals[g.symbol],index=calendar)
        strategy=TacticalAllocationStrategy(states=states)
        with patch('praxfolio.strategies.tactical_allocation._gate_trigger',side_effect=trigger):
            strategy.prepare_universe({'QQQ':bars('QQQ',[10]*5)})
        self.assertEqual(strategy._matched_state.tolist(),['Fallback','Remember','Remember','Fallback','Fallback'])
        self.assertTrue(strategy._holding_state.iloc[2])
        self.assertFalse(strategy._holding_state.iloc[3])

    def test_release_saved_with_state_order_and_removal(self):
        fields={'states[3][name]':'Custom','states[3][candidates]':'VT',
                'states[3][when][0][symbol]':'QQQ','states[3][when][0][indicator]':'sma',
                'states[3][when][0][require][0][condition]':'above',
                'states[3][when][0][require][0][value]':'40',
                'states[3][when][0][require][0][enabled]':'on',
                'states[3][release][0][symbol]':'QQQ','states[3][release][0][indicator]':'sma',
                'states[3][release][0][require][0][condition]':'below',
                'states[3][release][0][require][0][value]':'0',
                'states[3][release][0][require][0][enabled]':'on',
                'state_order':'3'}
        parsed=parse_params(FormData(fields))
        self.assertEqual(parsed['states'][0]['release'][0]['require'][0]['value'],0)
        self.assertNotIn('hibernation',parsed)
        parsed=parse_params(FormData({k:v for k,v in fields.items() if '[release]' not in k}))
        self.assertEqual(parsed['states'][0]['release'],[])

    def test_release_requires_entry_and_enabled_steps(self):
        with self.assertRaises(ValueError):
            TacticalAllocationStrategy(states=[{'name':'Invalid','candidates':['CASH'],'release':[gate('QQQ')]}])
        disabled=gate('QQQ');disabled['require'][0]['enabled']=False
        with self.assertRaises(ValueError):
            TacticalAllocationStrategy(states=[{'name':'Invalid','candidates':['CASH'],'when':[gate('QQQ')],'release':[disabled]}])
