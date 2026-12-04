"""python -m cipher            -> start the web app
python -m cipher --regen    -> rebuild the synthetic database first
"""

import os
import sys

import uvicorn

from . import data
from .server import DB_PATH, create_app

if "--regen" in sys.argv:
    print("Rebuilding", DB_PATH, data.build_database(DB_PATH))

port = int(os.environ.get("PORT", "8000"))
uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=port)
