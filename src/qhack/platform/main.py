"""ASGI entry point:  uvicorn qhack.platform.main:app"""

import os

from . import logs
from .app import create_app

logs.setup(os.environ.get("LOG_LEVEL", "INFO"))
app = create_app()
