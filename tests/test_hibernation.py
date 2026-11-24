import unittest
from unittest.mock import patch

import pandas as pd
from starlette.datastructures import FormData

from praxfolio.models import BarSeries, Resolution
from praxfolio.strategies.hibernation import SMAHibernation
from praxfolio.strategies.tactical_allocation import TacticalAllocationStrategy
from praxfolio.web.routes.builder.tactical_allocation import parse_params


def bars(symbol, values):
    index = pd.date_range('2020-01-01', periods=len(values), tz='UTC')
    return BarSeries(symbol, Resolution.parse('1d'), pd.DataFrame({
        'open': values, 'high': values, 'low': values, 'close': values, 'volume': 1000,
    }, index=index))


class HibernationTest(unittest.TestCase):
    def test_requires_below_then_above_not_just_cooling(self):
        prices = pd.Series([100, 140, 141, 130, 100, 99, 100, 101])
        with patch('praxfolio.strategies.hibernation.sma', return_value=pd.Series(100, index=prices.index)):
            mask = SMAHibernation(True).cash_mask(prices)
        self.assertEqual(mask.tolist(), [False, False, True, True, True, True, True, False])

    def test_repeated_overheating_requires_another_reset(self):
        prices = pd.Series([150, 99, 150, 110, 99, 110, 150])
        with patch('praxfolio.strategies.hibernation.sma', return_value=pd.Series(100, index=prices.index)):
            mask = SMAHibernation(True).cash_mask(prices)
        self.assertEqual(mask.tolist(), [True, True, True, True, True, False, True])

    def test_real_average_no_lookahead_and_fresh_prepare(self):
        prices = pd.Series([100, 100, 100, 400, 350, 330, 320, 340])
        h = SMAHibernation(True, window=3)
        full = h.cash_mask(prices)
        self.assertEqual(full.tolist(), [False, False, False, True, True, True, True, False])
        for end in range(1, len(prices) + 1):
            self.assertEqual(h.cash_mask(prices.iloc[:end]).tolist(), full.iloc[:end].tolist())

    def test_overrides_all_holdings_and_explains_cash_sale(self):
        universe = {'QQQ': bars('QQQ', [100, 100, 100, 400, 350, 330, 320, 340]),
                    'TQQQ': bars('TQQQ', [10] * 8)}
        strategy = TacticalAllocationStrategy(states=[{'name':'hold', 'candidates':['TQQQ'],'select':{'window':1}}],
                     hibernation={'enabled':True,'symbol':'QQQ','window':3,'threshold_percent':40})
        strategy.prepare_universe(universe)
        signal = strategy.generate_signals(universe['TQQQ'])
        self.assertTrue(signal.sell_trigger.iloc[3])
        self.assertIn('Overheating', signal.sell_reason.iloc[3])
        self.assertFalse(signal.buy_trigger.iloc[4:7].any())
        self.assertTrue(signal.buy_trigger.iloc[7])
        self.assertEqual(strategy._selection.iloc[3], frozenset())
        expected = strategy._selection.copy()
        strategy.prepare_universe(universe)
        pd.testing.assert_series_equal(strategy._selection, expected)
        self.assertIn('SMA(3)', strategy.generate_signals(universe['QQQ']).indicators)

    def test_other_allocation_rules_still_apply_at_reentry(self):
        universe = {'QQQ': bars('QQQ', [100, 100, 100, 400, 350, 330, 320, 340])}
        strategy = TacticalAllocationStrategy(states=[{'name':'deleveraged', 'candidates':['QQQ'],'select':{'window':1}}],
                     hibernation={'enabled':True,'window':3})
        strategy.prepare_universe(universe)
        self.assertEqual(strategy._selection.iloc[7], frozenset({'QQQ'}))

    def test_disabled_is_backward_compatible_and_missing_symbol_is_clear(self):
        universe = {'TQQQ':bars('TQQQ', [10, 20, 30])}
        strategy = TacticalAllocationStrategy(states=[{'name':'hold','candidates':['TQQQ'],'select':{'window':1}}])
        strategy.prepare_universe(universe)
        self.assertTrue(all(x == frozenset({'TQQQ'}) for x in strategy._selection.iloc[1:]))
        strategy = TacticalAllocationStrategy(states=[{'name':'hold','candidates':['TQQQ'],'select':{'window':1}}],hibernation={'enabled':True})
        with self.assertRaisesRegex(ValueError,'must be in the backtest universe'):
            strategy.prepare_universe(universe)

    def test_invalid_parameters_are_rejected(self):
        for settings in [{'window':0}, {'window':2.5}, {'threshold_percent':0},
                         {'threshold_percent':float('nan')}, {'threshold_percent':float('inf')}, {'symbol':''}]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                SMAHibernation(**settings)

    def test_web_round_trip_and_disable(self):
        values = FormData({'hibernation_enabled':'on','hibernation_symbol':'qqq',
                          'hibernation_window':'200','hibernation_threshold_percent':'40'})
        converted = parse_params(values)
        self.assertNotIn('hibernation', converted)
        self.assertEqual(converted['states'][0]['name'], 'Overheating')
        self.assertEqual(len(converted['states'][0]['release']), 2)
        self.assertNotIn('hibernation', parse_params(FormData()))
        with self.assertRaises(ValueError):
            parse_params(FormData({'hibernation_enabled':'on','hibernation_threshold_percent':'0'}))

    def test_engine_executes_cash_exit_and_report_explains_rule(self):
        from praxfolio.backtest import BacktestEngine, ZeroCommission
        from praxfolio.charts.equity import _strategy_config_row_html, _allocation_pipeline_html
        universe = {'QQQ': bars('QQQ', [100, 100, 100, 400, 350, 330, 320, 340]),
                    'TQQQ': bars('TQQQ', [10] * 8)}
        strategy = TacticalAllocationStrategy(states=[{'name':'hold','candidates':['TQQQ'],'select':{'window':1}}],
                     hibernation={'enabled':True,'symbol':'QQQ','window':3,'threshold_percent':40})
        result = BacktestEngine(strategy,'tactical-allocation',ZeroCommission(),'Zero',
                                include_regulatory_fees=False).run(universe,initial_capital=10000)
        self.assertEqual(len(result.trades), 2)
        self.assertEqual(result.trades[0].exit_date, universe['QQQ'].df.index[3])
        self.assertIn('Overheating', result.trades[0].exit_explanation)
        self.assertEqual(result.trades[1].entry_date, universe['QQQ'].df.index[7])
        self.assertNotIn('Hibernation', _strategy_config_row_html(strategy))
        self.assertIn('Overheating', _allocation_pipeline_html(strategy))
        self.assertIn('Remains active until release', _allocation_pipeline_html(strategy))
        self.assertNotIn('overrides', _allocation_pipeline_html(strategy))
