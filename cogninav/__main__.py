import argparse

import uvicorn

from .server import create_app

if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="python -m cogninav")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")
