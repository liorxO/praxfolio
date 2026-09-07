from __future__ import annotations

import uvicorn


def run(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    uvicorn.run("praxfolio.web.app:create_app", factory=True, host=host, port=port, reload=reload)
