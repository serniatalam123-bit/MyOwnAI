from __future__ import annotations

import socket
import threading
import urllib.request

import uvicorn

from app.api import ModelService, create_app
from app.desktop import find_free_port, wait_for_server


def test_find_free_port_is_usable():
    port = find_free_port()
    assert 1024 < port < 65536
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", port))


def test_wait_for_server_times_out_quickly():
    port = find_free_port()
    assert wait_for_server(f"http://127.0.0.1:{port}/api/health", timeout=0.3) is False


def test_server_lifecycle_in_thread(checkpoint_path):
    """The desktop launcher's server pattern: start in a thread, then shut down."""
    port = find_free_port()
    service = ModelService(str(checkpoint_path), device="cpu")
    service.load()
    application = create_app(service, autoload=False)
    server = uvicorn.Server(
        uvicorn.Config(
            application,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        assert wait_for_server(f"http://127.0.0.1:{port}/api/health", timeout=15)
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/health", timeout=3
        ) as response:
            assert response.status == 200
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    assert not thread.is_alive()
