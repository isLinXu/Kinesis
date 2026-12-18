#!/usr/bin/env python3
"""Kinesis launcher: starts the 4-layer embodied RUA runtime & interactive 3D studio."""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
import webbrowser

from rua.config import load_config
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


async def _serve(host: str, port: int, open_browser: bool) -> None:
    cfg = load_config()
    cfg.server.host = host
    cfg.server.port = port

    runtime = RUARuntime(cfg)
    server = RUAWebServer(runtime)
    bound_host, bound_port = await server.start()
    url = f"http://{bound_host}:{bound_port}"

    print("=" * 72)
    print("  Kinesis  |  Franka 7-DOF × Real DINOv2/Grounding-DINO/Earlybird-29M/Whisper × Sim2Real")
    print("=" * 72)
    print(f"  3D Studio UI : {url}")
    print(f"  WebSocket    : ws://{bound_host}:{bound_port}/ws")
    print(f"  Config API   : {url}/v1/config    (GET / POST hot-swap)")
    print(f"  Model Hub    : {url}/v1/models    (torch={runtime.models.device} | DINOv2 + Kinesis-JEPA v2 + Grounding-DINO + Earlybird-29M + Whisper)")
    print(f"  Hardware API : {url}/v1/hardware  (Arm + DexHand [Inspire/LEAP/Dex3] + Desktop [NVIDIA Microduck/Reachy])")
    print(f"  LLM Mode     : {cfg.llm.mode} ({cfg.llm.model})")
    print(f"  JEPA World   : {cfg.jepa.latent_dim}D + 384D DINOv2 | CEM {cfg.jepa.cem_samples}x{cfg.jepa.horizon}")
    print("  Press Ctrl+C to stop.")
    print("=" * 72, flush=True)

    if open_browser:
        webbrowser.open(url)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await stop_event.wait()
    print("\nShutting down Kinesis...", flush=True)
    await server.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kinesis Embodied Agent Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8790, help="HTTP/WS port (default: 8790)")
    parser.add_argument("--open", action="store_true", help="Open the 3D Studio in your default browser")
    args = parser.parse_args()

    try:
        asyncio.run(_serve(args.host, args.port, args.open))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
