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
