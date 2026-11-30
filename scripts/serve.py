"""Start the VCMR API server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from vcmr.config import settings


def main():
    import os
    reload = os.getenv("VCMR_DEV", "").lower() in ("1", "true", "yes")
    uvicorn.run(
        "vcmr.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=reload,
    )


if __name__ == "__main__":
    main()
