import unittest
from praxfolio.web.report_theme import themed_report_html


class ReportThemeTest(unittest.TestCase):
    def test_retains_runtime_data_and_synchronizes_site_theme(self):
        runtime = '<script>/**\n* plotly.js v3.7.0\n*/ const untouched = "#0b0b0b";</script>'
        original = ('<html><head></head><body>' + runtime
                    + '<script>window.QC_THEME_DATA = {"light":{"chart":{"data":[{"x":[1,2],"y":[100,125],"line":{"color":"#2a78d6"}}]}}};</script>'
                    + '<script>var THEME_KEY = "qc-appearance";</script></body></html>')
        result = themed_report_html(original)
        self.assertIn(runtime, result)
        self.assertIn('"x":[1,2],"y":[100,125]', result)
        self.assertIn('"color":"#98492d"', result)
        self.assertIn('var THEME_KEY = "praxfolio-theme";', result)
        self.assertIn("event.key === 'praxfolio-theme'", result)
        self.assertIn('--page-bg: #f3ede3', result)
        self.assertIn('--page-bg: #111113', result)

    def test_restyles_graphite_reports_in_both_modes(self):
        result = themed_report_html('<html><head></head><body>'
                                   '<script>const colors = ["#176e79","#76c0c8","#202d32"];</script>'
                                   '</body></html>')
        self.assertIn('["#98492d","#d9b477","#1d1e23"]', result)

    def test_restyles_walnut_without_changing_terracotta_light(self):
        result = themed_report_html('<html><head></head><body>'
                                   '<script>const colors = ["#98492d","#211c18","#2c2520","#d49a72"];</script>'
                                   '</body></html>')
        self.assertIn('["#98492d","#111113","#1d1e23","#d9b477"]', result)

    def test_removes_historical_banner_without_removing_report_content(self):
        original = ('<html><head></head><body>'
                    '<div style="position:sticky;top:0;z-index:9999;background:#17171a;">'
                    '<a href="/runs">← Back to praxfolio</a></div>'
                    '<div class="card">Report results</div></body></html>')
        result = themed_report_html(original)
        self.assertNotIn('Back to praxfolio', result)
        self.assertIn('Report results', result)

    def test_restyles_alpha_colors_and_fonts(self):
        result = themed_report_html('<html><head></head><body style="border-color:rgba(11,11,11,0.1)">'
                                   "system-ui, -apple-system, 'Segoe UI', sans-serif</body></html>")
        self.assertIn('rgba(51,40,32,0.1)', result)
        self.assertIn("'IBM Plex Sans', system-ui, sans-serif", result)
