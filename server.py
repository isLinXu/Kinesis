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


async def _serve(host: str, port: int, open_browser: bool, physics="tabletop", lift_bank=None, transition_bank=None, object_world=None, contact_world=None, lift_horizon=None) -> None:
    cfg = load_config()
    cfg.server.host = host
    cfg.server.port = port

    runtime = RUARuntime(cfg, physics=physics)
    if lift_bank:
        from rua.tactile import LiftBank
        runtime.env.lift_thresholds = LiftBank.load(lift_bank).thresholds()
    server = RUAWebServer(runtime)
    if transition_bank:
        from rua.transition_bank import TransitionBank
        server.transition_weights = TransitionBank.load(transition_bank).weights()
    if object_world:
        from rua.object_world import ObjectWorld
        server.object_world = ObjectWorld.load(object_world)
    if contact_world:
        from rua.contact_world import ContactModel
        server.contact_world = ContactModel.load(contact_world)
    if lift_horizon:
        from rua.contact_horizon import LiftHorizon
        server.lift_horizon = LiftHorizon.load(lift_horizon)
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
    parser.add_argument("--physics", choices=("tabletop", "mujoco"), default="tabletop")
    parser.add_argument("--lift-bank", help="Frozen Panda simulation contact bank")
    parser.add_argument("--transition-bank", help="Optional visual pick JEPA calibration")
    parser.add_argument("--object-world", help="Optional four-object risk MPC checkpoint")
    parser.add_argument("--contact-world",help="Optional Panda pad-based lift policy")
    parser.add_argument("--lift-horizon",help="Five-step contact skill for simulated stack retrieval")
    args = parser.parse_args()
    if args.lift_horizon and not args.object_world:
        parser.error("--lift-horizon requires --object-world")
    if args.contact_world and not args.object_world:
        parser.error("--contact-world requires --object-world")
    if args.object_world and not args.transition_bank:
        parser.error("--object-world requires --transition-bank")
    if args.lift_bank and args.physics != "mujoco":
        parser.error("--lift-bank requires --physics mujoco")

    try:
        asyncio.run(_serve(args.host, args.port, args.open, args.physics, args.lift_bank, args.transition_bank, args.object_world, args.contact_world, args.lift_horizon))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
