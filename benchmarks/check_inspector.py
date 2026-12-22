"""Opt-in Chrome/WebGL smoke test against a fresh loopback-only Studio."""
import argparse
import asyncio
from pathlib import Path
import sys

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rua.config import RUAConfig
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


async def check(page, url, output):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    assert "open-inspector" in await (await page.request.get(url + "/")).text()
    await page.goto(url + "/inspector.html?example")
    await page.wait_for_selector("#events button.selected")
    assert "BLOCKED" in await page.inner_text("#reason")
    await page.wait_for_selector("#stage[width]")
    stage = page.locator("#stage")
    first = await stage.screenshot()
    await page.locator("#time").press("Home")
    assert await stage.screenshot() != first
    await page.click("#jump")
    await page.screenshot(path=output / "baseline.png", full_page=True)
    await page.click("#loop")
    await page.wait_for_selector("#switch:visible")
    assert "PUSH_RELOCALIZED" in await page.inner_text("#reason")
    assert "闭环 持续达标" in await page.inner_text("#comparison")
    print(await page.inner_text("#comparison"))
    await page.click("#next")
    await page.click("#prev")
    await page.click("#home")
    await page.screenshot(path=output / "fork.png", full_page=True)
    async with page.expect_download() as download:
        await page.click("#download")
    assert (await download.value).suggested_filename.endswith(".json")
    await page.click("#switch")
    await page.click("#plan")
    await page.click("#branch")
    await page.wait_for_selector('#comparison:has-text("1 → 0")')
    await page.click("#jump")
    await page.click("#spatial")
    await page.set_viewport_size(dict(width=390, height=800))
    await page.screenshot(path=output / "mobile.png", full_page=True)
    assert await page.evaluate("document.documentElement.scrollWidth") == 390
    await page.set_input_files("#file", ROOT / "benchmarks/results/phase1/blue_cube_25hz_12cm.json")
    await page.wait_for_selector('#name:has-text("blue_cube")')
    assert await page.is_disabled("#spatial")
    await page.click("#audit")
    await page.wait_for_selector('#message:has-text("已核对")')
    assert "1/1" in await page.inner_text("#summary")
    await page.click("#live")
    await page.wait_for_selector('#name:has-text("工作台快照")')
    await page.click("#play")
    await page.click("#prev")
    assert not errors, errors


async def main(output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = RUAConfig()
    cfg.server.port = 0
    cfg.omni.tts_enabled = False
    srv = RUAWebServer(RUARuntime(cfg))
    host, port = await srv.start(preload_models=False)
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel="chrome", headless=True,
                                              args=["--enable-unsafe-swiftshader", "--mute-audio"])
            page = await browser.new_page(viewport=dict(width=1360, height=800))
            page.set_default_timeout(60000)
            await check(page, f"http://{host}:{port}", output)
            await browser.close()
    finally:
        await srv.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(main(parser.parse_args().output))
