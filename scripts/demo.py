"""Start the demo with one command: server plus browser. start_demo.bat calls this module."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Iterable, NamedTuple

import uvicorn

HOST = "127.0.0.1"
PORTS = range(8000, 8011)
SERVICE = "georgian-biolegal-nlp"
_local = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never send local requests through a proxy


class PortChoice(NamedTuple):
    port: int
    already_running: bool


def demo_is_running(port: int) -> bool:
    """True when this project's server answers on the port and serves the demo page."""
    try:
        with _local.open(f"http://{HOST}:{port}/health", timeout=1) as response:
            if json.load(response).get("service") != SERVICE:
                return False
        with _local.open(f"http://{HOST}:{port}/", timeout=1) as response:
            return response.status == 200
    except (OSError, ValueError, AttributeError, urllib.error.URLError):  # FAILURE: nothing or a foreign program answers → not ours
        return False


def port_is_free(port: int) -> bool:
    """True when nothing listens on the port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind((HOST, port))
        except OSError:  # FAILURE: port taken → the caller tries the next one
            return False
    return True


def choose_port(ports: Iterable[int]) -> PortChoice:
    """First port that is free or already serves the demo; RuntimeError when there is none."""
    for port in ports:
        if port_is_free(port):
            return PortChoice(port, False)
        if demo_is_running(port):
            return PortChoice(port, True)
    raise RuntimeError("თავისუფალი პორტი ვერ მოიძებნა. დახურეთ სხვა სერვერები და სცადეთ თავიდან.")


def open_when_ready(port: int, timeout: float = 60.0) -> bool:
    """Open the browser once the server answers; False when it does not answer in time."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if demo_is_running(port):
            print(f"დემო მზადაა: http://{HOST}:{port}/\nამ ფანჯარას ნუ დახურავთ, სანამ დემოს აჩვენებთ.", flush=True)
            webbrowser.open(f"http://{HOST}:{port}/")
            return True
        time.sleep(0.3)
    print("სერვერი დროულად ვერ ჩაირთო.", flush=True)  # FAILURE: slow or failed start → tell the user
    return False


def main() -> int:
    """Start the server, or only open the browser when the demo already runs. Returns the exit code."""
    try:
        choice = choose_port(PORTS)
    except RuntimeError as exc:  # FAILURE: no usable port → message and stop
        print(exc)
        return 1
    if choice.already_running:
        return 0 if open_when_ready(choice.port) else 1
    print("დემო ირთვება, დაელოდეთ რამდენიმე წამი...", flush=True)
    threading.Thread(target=open_when_ready, args=(choice.port,), daemon=True).start()
    uvicorn.run("api.main:app", host=HOST, port=choice.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
