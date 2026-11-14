"""Regressions for values submitted by the strategy editor."""
import unittest
from starlette.datastructures import FormData
from praxfolio.web.routes.builder.sma_threshold import parse_params


class SMAEditorParametersTest(unittest.TestCase):
    def test_zero_thresholds_are_preserved(self):
        params = parse_params(FormData({
            'buy_threshold_percent': '0', 'sell_threshold_percent': '0',
        }))
        self.assertEqual(params['buy_threshold_percent'], 0)
        self.assertEqual(params['sell_threshold_percent'], 0)

    def test_missing_thresholds_keep_existing_defaults(self):
        params = parse_params(FormData())
        self.assertEqual(params['buy_threshold_percent'], 2)
        self.assertEqual(params['sell_threshold_percent'], 2)
