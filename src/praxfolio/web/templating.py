from __future__ import annotations

import json
from pathlib import Path

from fastapi.templating import Jinja2Templates

TEMPLATES_DIR = Path(__file__).parent / "templates"
STATIC_DIR = Path(__file__).parent / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
# Not a Flask app (which registers this automatically) -- plain Jinja2 has
# no tojson filter of its own, but strategies/edit.html's read-only
# unsupported-params view needs one to show the raw saved config.
templates.env.filters["tojson"] = lambda obj, indent=None: json.dumps(obj, indent=indent)


def tactical_state_rows(params):
    from praxfolio.strategies.tactical_allocation import TacticalAllocationStrategy
    if not params.get("states") and not params.get("hibernation", {}).get("enabled"):
        return []
    strategy = TacticalAllocationStrategy(**params)
    return [{'name': state.name,
             'condition': ''.join(text for text, _ in state.condition_parts()),
             'allocation': ', '.join(state.candidates) + state.pick_description()}
            for state in strategy._states]


templates.env.filters['tactical_state_rows'] = tactical_state_rows
