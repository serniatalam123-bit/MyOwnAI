"""PyWebView desktop launcher that reuses the local FastAPI app."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

import uvicorn

from app.api import ModelService, create_app, default_checkpoint


def find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the OS for an unused local port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_server(url: str, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(0.1)
    return False


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the MyOwnAI desktop app.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=0, help="0 selects a free port automatically"
    )
    args = parser.parse_args(argv)

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("Refusing to start: the desktop app binds to localhost only.")
        return 2

    port = args.port or find_free_port(args.host)
    service = ModelService(args.checkpoint or default_checkpoint(), args.device)
    service.load()
    if not service.loaded:
        print(f"Warning: model not loaded ({service.load_error})")
        print("The window will open, but generation will return an error until a checkpoint is provided.")

    application = create_app(service, autoload=False)
    config = uvicorn.Config(
        application, host=args.host, port=port, log_level="warning", access_log=False
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="myownai-server", daemon=True)
    thread.start()

    base_url = f"http://{args.host}:{port}"
    if not wait_for_server(f"{base_url}/api/health"):
        print("ERROR: the local server did not become ready in time.")
        server.should_exit = True
        thread.join(timeout=5)
        return 2

    try:
        import webview
    except ImportError:
        print("ERROR: pywebview is not installed. Run: python -m pip install pywebview")
        server.should_exit = True
        thread.join(timeout=5)
        return 2

    print(f"MyOwnAI desktop window opening at {base_url}")
    try:
        webview.create_window(
            "MyOwnAI",
            base_url,
            width=1100,
            height=820,
            min_size=(820, 600),
        )
        webview.start()
    except Exception as exc:  # e.g. missing WebView2 runtime
        print(f"ERROR: could not open the desktop window: {exc}")
        print(
            "On Windows, install the Microsoft Edge WebView2 Runtime, or use the web "
            "app instead: python -m app.api --checkpoint PATH"
        )
        return 2
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
