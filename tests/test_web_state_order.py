import unittest

from starlette.datastructures import FormData
from praxfolio.web.routes.builder.tactical_allocation import parse_params


class StateOrderTests(unittest.TestCase):
    def form(self, order=None):
        fields = []
        for index, name in [(0, 'Trend'), (2, 'Defensive'), (5, 'Fallback')]:
            fields.extend([(f'states[{index}][name]', name),
                           (f'states[{index}][candidates]', 'QQQ')])
        if order is not None:
            fields.append(('state_order', order))
        return FormData(fields)

    def test_reordered_sparse_indices_preserve_priority(self):
        result = parse_params(self.form('2,0,5'))
        self.assertEqual([s['name'] for s in result['states']],
                         ['Defensive', 'Trend', 'Fallback'])

    def test_legacy_form_keeps_numeric_order(self):
        result = parse_params(self.form())
        self.assertEqual([s['name'] for s in result['states']],
                         ['Trend', 'Defensive', 'Fallback'])

    def test_rejects_stale_missing_duplicate_or_unknown_order(self):
        for order in ['0,2', '0,2,2', '0,2,8', '0,2,5,8', '']:
            with self.subTest(order=order), self.assertRaises(ValueError):
                parse_params(self.form(order))

    def test_empty_editor(self):
        self.assertEqual(parse_params(FormData([('state_order', '')]))['states'], [])
