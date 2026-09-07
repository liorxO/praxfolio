from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from sqlalchemy.orm import Session as DBSession

from praxfolio.charts import IndicatorTrace, PriceChart
from praxfolio.data import DataSourceError, YahooDataSource
from praxfolio.indicators import bollinger_bands
from praxfolio.indicators import sma as compute_sma
from praxfolio.models import Basis, DataRequest, Resolution

from ..db import get_db
from ..dependencies import require_login
from ..models import PriceChartRun, User
from ..paths import user_charts_dir
from ..reports import inject_back_banner
from ..templating import templates
from .builder.shared import get_str

router = APIRouter()


@router.get("/charts")
def list_charts(request: Request, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    charts = (
        db.query(PriceChartRun).filter(PriceChartRun.user_id == user.id).order_by(PriceChartRun.created_at.desc()).all()
    )
    return templates.TemplateResponse(request, "charts/history.html", {"user": user, "charts": charts})


@router.get("/charts/new")
def new_chart(request: Request, user: User = Depends(require_login)):
    return templates.TemplateResponse(request, "charts/show_form.html", {"user": user, "error": None})


@router.post("/charts")
async def create_chart(request: Request, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    form = await request.form()
    symbols = [s.strip().upper() for s in (get_str(form, "symbols") or "").split(",") if s.strip()]
    start_raw = get_str(form, "start")
    end_raw = get_str(form, "end")
    resolution_raw = get_str(form, "resolution", "1d")
    sma_raw = get_str(form, "sma", "") or ""
    bbands_raw = get_str(form, "bbands", "") or ""
    volume = form.get("volume") is not None
    basis_raw = get_str(form, "basis", "price")

    error: str | None = None
    if not symbols:
        error = "At least one symbol is required"
    elif not start_raw:
        error = "Start date is required"

    if error is None:
        try:
            res = Resolution.parse(resolution_raw)
            comparison_basis = Basis.parse(basis_raw)
            start = datetime.fromisoformat(start_raw)
            end = datetime.fromisoformat(end_raw) if end_raw else datetime.now()
            sma_windows = [int(w) for w in sma_raw.split(",") if w.strip()]
            bbands_windows = [int(w) for w in bbands_raw.split(",") if w.strip()]

            if comparison_basis is not Basis.PRICE and len(symbols) == 1:
                raise ValueError(
                    "Basis requires multiple symbols (single-symbol chart shows a candlestick, not a comparison)"
                )
            if (sma_windows or bbands_windows) and len(symbols) > 1:
                raise ValueError("Indicators require a single symbol")

            source = YahooDataSource()
            series = [source.get_bars(DataRequest(symbol=s, start=start, end=end, resolution=res)) for s in symbols]

            indicators: list[IndicatorTrace] = []
            if sma_windows or bbands_windows:
                closes = series[0].closes
                for window in sma_windows:
                    indicators.append(
                        IndicatorTrace(f"SMA({window})", compute_sma(closes, window), group=f"sma{window}")
                    )
                for window in bbands_windows:
                    bands = bollinger_bands(closes, window)
                    group = f"bbands{window}"
                    indicators.append(
                        IndicatorTrace(f"BB({window}) upper", bands.upper, group=group, dash="dot", show_in_legend=False)
                    )
                    indicators.append(IndicatorTrace(f"BB({window})", bands.middle, group=group))
                    indicators.append(
                        IndicatorTrace(f"BB({window}) lower", bands.lower, group=group, dash="dot", show_in_legend=False)
                    )

            chart_run = PriceChartRun(
                user_id=user.id,
                symbols=", ".join(symbols),
                params_json={
                    "symbols": symbols, "start": start_raw, "end": end_raw or None, "resolution": resolution_raw,
                    "sma": sma_windows, "bbands": bbands_windows, "volume": volume, "basis": basis_raw,
                },
                chart_path="",
                created_at=datetime.now(timezone.utc),
            )
            db.add(chart_run)
            db.flush()

            chart_path = user_charts_dir(user.id) / f"{chart_run.id}.html"
            PriceChart(series, indicators=indicators, show_volume=volume, basis=comparison_basis).to_html(
                chart_path, open_browser=False
            )
            inject_back_banner(chart_path, "/charts")
            chart_run.chart_path = chart_path.name
            db.commit()
            return RedirectResponse(url=f"/charts/{chart_run.id}", status_code=303)
        except (ValueError, DataSourceError) as exc:
            error = str(exc)

    return templates.TemplateResponse(request, "charts/show_form.html", {"user": user, "error": error}, status_code=400)


@router.get("/charts/{chart_id}")
def view_chart(chart_id: int, user: User = Depends(require_login), db: DBSession = Depends(get_db)):
    chart = db.query(PriceChartRun).filter(PriceChartRun.id == chart_id, PriceChartRun.user_id == user.id).first()
    if chart is None:
        raise HTTPException(status_code=404)
    path = user_charts_dir(user.id) / chart.chart_path
    if not path.exists():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="text/html")
