"""Loopback browser acceptance test using synthetic frames. No webcam or model access."""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

from playwright.async_api import async_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_phase4 import fixture
from rua.config import RUAConfig
from rua.episode import replay
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


async def main(output,physics="tabletop"):
    output.mkdir(parents=True, exist_ok=False)
    cfg = RUAConfig()
    cfg.server.port = 0
    cfg.omni.tts_enabled = False
    rt = RUARuntime(cfg,physics=physics)
    raw = fixture()
    rt.cameras.slots["exo"] = dict(mode="opencv", source="synthetic")
    rt.cameras.timed_frame = lambda cam: (raw, time.monotonic())
    server = RUAWebServer(rt)
    host, port = await server.start(preload_models=False)
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel="chrome", headless=True, args=["--mute-audio"])
            page = await browser.new_page(viewport=dict(width=1360, height=800))
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.set_default_timeout(90000)
            await page.goto(f"http://{host}:{port}/mission.html")
            await page.wait_for_selector('#peer:has-text("未连接")')
            await page.wait_for_selector('#trialEnd:has-text("连续 5 帧对齐")')
            assert await page.is_disabled("#observe")
            assert (await page.request.get(f"http://{host}:{port}/checkerboard.svg")).ok
            await page.click("#scan")
            if physics=="mujoco":
                await page.wait_for_selector("#tracks span")
                assert "MuJoCo" in await page.inner_text("#backend")
            else:
                await page.wait_for_selector('#scanInfo:has-text("请选择")')
            await page.click("#occlusion")
            await page.wait_for_selector('#trialEnd:has-text("已停止")')
            await page.click("#shift")
            await page.wait_for_selector('#diagnosis:has-text("首次抓放成功")')
            await page.click("#reverseSet")
            await page.wait_for_selector('#diagnosis:has-text("重抓成功")')
            assert await page.locator("#contactPlot polyline").count() == 2
            await page.click("#rgbd")
            await page.wait_for_selector('#rgbdState:has-text("请选择"), #rgbdState:has-text("请先选择")')
            await page.click("#enable")
            await page.wait_for_selector('#vision:has-text("5 / 5")')
            await page.click("#rehearse")
            await page.wait_for_selector("#save:visible")
            assert "已完成" in await page.inner_text("#report")
            assert rt.mission.status == "idle"
            async with page.expect_download() as download:
                await page.click("#save")
            data = json.loads((await (await download.value).path()).read_bytes())
            assert data["physics_version"] == (3 if physics=="mujoco" else 2)
            result = await asyncio.to_thread(replay, data)
            assert result["missions"][0]["stable"] and not result["metrics"]["false_successes"]
            await page.click("#run")
            await page.wait_for_selector('#status:has-text("执行中")')
            await page.wait_for_selector('#vision:has-text("5 / 5")')
            await page.screenshot(path=output/"desktop.png", full_page=True)
            await page.click("#cancel")
            await page.wait_for_selector('#status:has-text("已取消")')
            await page.set_viewport_size(dict(width=390, height=820))
            await page.screenshot(path=output/"mobile.png", full_page=True)
            assert await page.evaluate("document.documentElement.scrollWidth") == 390
            assert not errors, errors
            print(await page.inner_text("#report"), result["missions"])
            await browser.close()
    finally:
        await server.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--physics",choices=("tabletop","mujoco"),default="tabletop")
    args=parser.parse_args()
    asyncio.run(main(args.output,args.physics))
