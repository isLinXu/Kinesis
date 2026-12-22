"""Exercise selection, independent control, download and 3D evidence audit in Chrome."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.config import RUAConfig
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer
from rua.transition_bank import TransitionBank


async def main(output,clutter=False,risk=False,contact=False,seed=876,stack=False,graph=False,spatial=False,semantic=False,vla=False,foundation=False,multitask=False,sequence=False,direct=False,volume=False,unified=False,aligned=False,detail=False,shift=False,consensus=False):
    shift = shift or consensus
    detail = detail or shift
    aligned = aligned or detail
    unified = unified or aligned
    volume = volume or unified
    direct = direct or volume
    sequence = sequence or direct
    multitask = multitask or sequence
    foundation = multitask or foundation
    vla = vla or foundation
    semantic = semantic or vla
    spatial = spatial or semantic
    graph = graph or spatial
    stack = stack or graph
    risk = risk or contact
    clutter = clutter or risk
    output.mkdir(parents=True,exist_ok=False)
    cfg = RUAConfig()
    cfg.server.port = 0
    cfg.omni.tts_enabled = False
    rt = RUARuntime(cfg)
    srv = RUAWebServer(rt)
    bank = "phase9/next" if clutter or stack else "phase8"
    srv.transition_weights = TransitionBank.load(ROOT/"benchmarks/results"/bank/"bank.json").weights()
    if risk or stack:
        from rua.object_world import ObjectWorld
        srv.object_world = ObjectWorld.load(ROOT/"benchmarks/results/phase10/calibrated/world.json")
    if contact:
        from rua.contact_world import ContactModel
        srv.contact_world = ContactModel.load(ROOT/"benchmarks/results/phase11/fit/contact.json")
    if stack:
        from rua.contact_horizon import LiftHorizon
        srv.lift_horizon = LiftHorizon.load(ROOT/"benchmarks/results/phase12"/("course/candidate.json" if graph else "fit/lift.json"))
    host,port = await srv.start(preload_models=False)
    url = f"http://{host}:{port}"
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(channel="chrome",headless=True,
                                               args=["--enable-unsafe-swiftshader","--mute-audio"])
            page = await browser.new_page(viewport=dict(width=1360,height=960))
            page.set_default_timeout(150000)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            await page.goto(url+"/mission.html")
            assert await page.is_disabled("#pickRun")
            await page.fill("#pickSeed",str(seed))
            if stack:
                await page.select_option("#pickLayout","consensus" if consensus else "shift" if shift else "detail" if detail else "aligned" if aligned else "unified" if unified else "volume" if volume else "direct" if direct else "sequence" if sequence else "multitask" if multitask else "foundation" if foundation else "vla" if vla else "semantic" if semantic else "spatial" if spatial else "graph" if graph else "stack")
            elif clutter:
                await page.select_option("#pickLayout","dense" if contact else "clutter")
            await page.click("#pickPreview")
            if semantic:
                await page.wait_for_selector("#pickPreview:enabled")
                assert "已识别" in await page.inner_text("#pickResult"),(await page.inner_text("#pickResult"),errors)
                await page.select_option("#sequenceFault" if sequence else "#vlaFault" if vla else "#semanticFault","combo" if detail else "miss" if sequence else "obstacle" if foundation else "combined" if vla else "twice")
            else:
                await page.wait_for_selector("#pickInput button")
                await page.locator("#pickInput button").first.click()
            if semantic:
                assert not await page.is_disabled("#pickRun")
            elif spatial:
                await page.select_option("#spatialFault","shift")
            elif stack:
                await page.select_option("#stackFault","double_drop" if graph else "drop")
            else:
                await page.select_option("#pickFault","late_shift")
                await page.select_option("#pickPolicy","contact" if contact else "risk" if risk else "mpc" if clutter else "calibrated")
            await page.click("#pickRun")
            if semantic:
                await page.wait_for_selector("#pickPreview:enabled")
                assert "成功" in await page.inner_text("#pickResult"),(await page.inner_text("#pickResult"),errors)
            await page.wait_for_selector("#pickSave:visible")
            print(await page.inner_text("#pickResult"),flush=True)
            assert "成功" in await page.inner_text("#pickResult")
            assert await page.inner_text("#pickRelock")==("1" if sequence else "0" if foundation else "2" if not vla and (semantic or graph and not spatial) else "1")
            assert rt.mission.status=="idle" and not rt.env.held_object_id
            await page.locator("#pickPanel").screenshot(path=output/"pick.png")
            async with page.expect_download() as dl:
                await page.click("#pickSave")
            episode=output/"visual.json"
            await (await dl.value).save_as(episode)
            data=json.loads(episode.read_text())
            assert data["physics_version"]==(21 if consensus else 20 if shift else 19 if detail else 18 if aligned else 17 if unified else 16 if volume else 15 if direct else 14 if sequence else 13 if multitask else 12 if foundation else 11 if vla else 10 if semantic else 9 if spatial else 8 if graph else 7 if stack else 6 if contact else 5 if clutter else 4)
            if detail:
                last = data["events"][-1]
                assert last["resurveys"]==(2 if shift else 1) and last["checks"]>=6 and last["reoriented"]>=1
            if clutter:
                assert len(data["events"][-1]["views"][0]["tracks"])==(6 if contact else 4)
                assert len(data["events"][0]["world"]["prediction"]["path"])==5
                assert "主动观测 1 次" in await page.inner_text("#pickResult")
            if risk:
                assert "风险调整" in await page.inner_text("#pickResult")
                assert any("side" in f for f in data["events"][-1]["views"])
                assert len(data["events"][0]["world"]["prediction"]["objects"][4])==(6 if contact else 4)
            if contact:
                assert "起提上限" in await page.inner_text("#pickResult")
                assert any("interaction" in e.get("world",{}).get("prediction",{}) for e in data["events"])
            if sequence:
                assert data["events"][-1]["completed"]==3
                assert any(p["task"]=="rescan" for p in data["events"][-1]["plan"])
            elif vla:
                assert any(p["task"]=="overpass" for p in data["events"][-1]["plan"])
            elif semantic:
                assert data["events"][-1]["plan"][0]["support"]["contacts"]==2
            elif spatial:
                assert data["events"][-1]["plan"][1]["changed"]==["L1"]
            elif stack:
                assert data["events"][-1]["plan"][-2]["task"]=="resume_retrieval"
            await page.set_viewport_size(dict(width=390,height=840))
            assert await page.evaluate("document.documentElement.scrollWidth")==390
            await page.locator("#pickPanel").screenshot(path=output/"mobile.png")
            await page.set_viewport_size(dict(width=1360,height=960))
            await page.goto(url+"/inspector.html?example")
            await page.wait_for_selector("#events button.selected")
            await page.set_input_files("#file",episode)
            await page.wait_for_selector('#name:has-text("visual.json")')
            await page.wait_for_selector("#stage[width]")
            await page.click("#audit")
            await page.wait_for_selector('#summary:has-text("放置已确认")')
            await page.locator("#time").press("Home")
            await page.locator("#time").press("PageUp")
            if stack and not vla:
                await page.locator("#events button").filter(has_text="起提").first.click()
                assert "五步失抓评分" in await page.inner_text("#phase")
            await page.screenshot(path=output/"review.png",full_page=True)
            print(await page.inner_text("#summary"))
            assert not errors,errors
            await browser.close()
    finally:
        await srv.stop()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--clutter",action="store_true")
    parser.add_argument("--risk",action="store_true")
    parser.add_argument("--contact",action="store_true")
    parser.add_argument("--seed",type=int,default=876)
    parser.add_argument("--consensus",action="store_true")
    parser.add_argument("--shift",action="store_true")
    parser.add_argument("--detail",action="store_true")
    parser.add_argument("--aligned",action="store_true")
    parser.add_argument("--unified",action="store_true")
    parser.add_argument("--volume",action="store_true")
    parser.add_argument("--direct",action="store_true")
    parser.add_argument("--sequence",action="store_true")
    parser.add_argument("--multitask",action="store_true")
    parser.add_argument("--foundation",action="store_true")
    parser.add_argument("--vla",action="store_true")
    parser.add_argument("--semantic",action="store_true")
    parser.add_argument("--spatial",action="store_true")
    parser.add_argument("--graph",action="store_true")
    parser.add_argument("--stack",action="store_true")
    args=parser.parse_args()
    asyncio.run(main(args.out,args.clutter,args.risk,args.contact,args.seed,args.stack,args.graph,args.spatial,args.semantic,args.vla,args.foundation,args.multitask,args.sequence,args.direct,args.volume,args.unified,args.aligned,args.detail,args.shift,args.consensus))
