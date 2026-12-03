import asyncio
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from starlette.requests import Request

from praxfolio.web.db import Base
from praxfolio.web.models import BacktestRun, User
from praxfolio.web.routes.backtest import delete_run, list_runs, router


class RunHistoryTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.reports = Path(self.directory.name) / 'reports'
        self.reports.mkdir()
        self.engine = create_engine('sqlite:///:memory:')
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)
        self.user = User(id=1, email='owner@example.com', password_hash='unused', created_at=datetime.now())
        other = User(id=2, email='other@example.com', password_hash='unused', created_at=datetime.now())
        self.db.add_all([self.user, other])
        self.db.commit()
        self.paths = patch('praxfolio.web.routes.backtest.user_reports_dir', return_value=self.reports)
        self.paths.start()
        self.addCleanup(self.paths.stop)

    def run_record(self, **kwargs):
        values = dict(user_id=1, strategy_name_snapshot='tactical_allocation_with_vt', config_json={},
                      status='success', started_at=datetime.now())
        values.update(kwargs)
        run = BacktestRun(**values)
        self.db.add(run)
        self.db.commit()
        return run

    def test_deletes_owned_run_and_its_report(self):
        report = self.reports / 'report.html'
        report.write_text('report')
        other_report = self.reports / 'other.html'
        other_report.write_text('keep')
        run = self.run_record(report_path=report.name)
        run_id = run.id
        result = delete_run(run_id, self.user, self.db)
        self.assertEqual(result.status_code, 303)
        self.assertEqual(result.headers['location'], '/runs')
        self.assertIsNone(self.db.get(BacktestRun, run_id))
        self.assertFalse(report.exists())
        self.assertTrue(other_report.exists())

    def test_failed_run_without_report_and_missing_report_can_be_deleted(self):
        for values in [dict(status='failed', error_message="'VT'"), dict(report_path='missing.html')]:
            run = self.run_record(**values)
            run_id = run.id
            delete_run(run_id, self.user, self.db)
            self.assertIsNone(self.db.get(BacktestRun, run_id))

    def test_other_users_run_and_missing_run_are_not_deletable(self):
        run = self.run_record(user_id=2)
        for run_id in [run.id, 999]:
            with self.assertRaises(HTTPException) as error:
                delete_run(run_id, self.user, self.db)
            self.assertEqual(error.exception.status_code, 404)
        self.assertIsNotNone(self.db.get(BacktestRun, run.id))

    def test_never_removes_a_report_outside_the_users_directory(self):
        outside = Path(self.directory.name) / 'keep.html'
        outside.write_text('keep')
        symlink = self.reports / 'link.html'
        symlink.symlink_to(outside)
        for path in ['../keep.html', str(outside), 'link.html']:
            run = self.run_record(report_path=path)
            delete_run(run.id, self.user, self.db)
            self.assertTrue(outside.exists())
        self.assertTrue(symlink.is_symlink())

    def test_history_keeps_errors_in_their_record_and_escapes_them(self):
        failed = self.run_record(status='failed', error_message="'VT' <script>alert(1)</script>")
        success = self.run_record(total_return=1.25, cagr=0.15, max_drawdown=-0.3)
        request = Request({'type': 'http', 'method': 'GET', 'path': '/runs', 'headers': [], 'query_string': b''})
        html = list_runs(request, self.user, self.db).body.decode()
        self.assertEqual(html.count('<details class="run-details">'), 2)
        self.assertNotIn('run-error-row', html)
        self.assertNotIn('<script>alert(1)</script>', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertIn('tactical allocation with vt', html)
        self.assertIn('125.00%', html)
        for run in [failed, success]:
            self.assertIn(f'action="/runs/{run.id}/delete"', html)
        self.assertIn('return confirm(', html)

    def test_delete_requires_login(self):
        app = FastAPI()
        app.include_router(router)
        messages = []

        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}

        async def send(message):
            messages.append(message)

        asyncio.run(app({'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1',
                         'scheme': 'http', 'method': 'POST', 'path': '/runs/1/delete',
                         'raw_path': b'/runs/1/delete', 'query_string': b'', 'headers': [],
                         'server': ('localhost', 8000), 'client': ('localhost', 1)}, receive, send))
        start = next(message for message in messages if message['type'] == 'http.response.start')
        self.assertEqual(start['status'], 303)
        self.assertTrue(dict(start['headers'])[b'location'].startswith(b'/login?'))
