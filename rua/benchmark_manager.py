"""Live Official MuJoCo Benchmark Manager for Kinesis Online Workbench.

Orchestrates real-time visual execution of ANY of the 99 official MuJoCo
embodied benchmarks (LIBERO 40, robosuite 4, Meta-World MT50, Gymnasium-Robotics 5)
via the isolated `.venv-bench` worker (`benchmarks/official/live_runner.py`),
streams per-step Dual-View JPEG frames + 3D trajectory telemetry over WebSocket,
and serves cached replayable trajectories for interactive timeline scrubbing.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

EVENT_PREFIX = "@@KINESIS_EVENT@@"


def safe_task_key(suite: str, task: str) -> str:
    raw = f"{suite}__{task}"
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", raw)


class LiveBenchmarkManager:
    """Async manager for live visual MuJoCo benchmark runs and trajectory replays."""

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = root_dir or Path(__file__).resolve().parent.parent
        self.bench_json = self.root_dir / "benchmarks" / "results" / "official_benchmarks.json"
        self.traj_dir = self.root_dir / "benchmarks" / "results" / "trajectories"
        self.runner_script = self.root_dir / "benchmarks" / "official" / "live_runner.py"
        venv_py = self.root_dir / ".venv-bench" / "bin" / "python"
        self.bench_python = str(venv_py) if venv_py.exists() else sys.executable

        self._broadcast: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._task: Optional[asyncio.Task] = None
        self._stop_flag: bool = False

        self.running: bool = False
        self.active_suite: str = ""
        self.active_task: str = ""
        self.active_key: str = ""
        self.batch_total: int = 0
        self.batch_done: int = 0
        self.last_error: str = ""
        self._live_summaries: Dict[str, Dict[str, Any]] = {}

        # Load any pre-existing trajectory metadata summaries on startup
        self._scan_existing_trajectories()

    def set_broadcaster(self, fn: Callable[[Dict[str, Any]], Awaitable[None]]) -> None:
        self._broadcast = fn

    async def _emit(self, payload: Dict[str, Any]) -> None:
        if self._broadcast is not None:
            try:
                await self._broadcast(payload)
            except Exception:
                pass

    def _scan_existing_trajectories(self) -> None:
        if not self.traj_dir.is_dir():
            return
        for fp in self.traj_dir.glob("*.json"):
            try:
                # Read only metadata quickly when possible
                raw = json.loads(fp.read_text(encoding="utf-8"))
                meta = raw.get("meta")
                if isinstance(meta, dict) and meta.get("key"):
                    self._live_summaries[str(meta["key"])] = meta
            except Exception:
                continue

    def status_dict(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "active_suite": self.active_suite,
            "active_task": self.active_task,
            "active_key": self.active_key,
            "batch_total": self.batch_total,
            "batch_done": self.batch_done,
            "bench_python_ready": Path(self.bench_python).exists(),
            "last_error": self.last_error,
        }

    def get_catalog(self) -> Dict[str, Any]:
        """Return unified 99-task official MuJoCo benchmark catalog with live cache badges."""
        items: List[Dict[str, Any]] = []
        suite_stats: Dict[str, Dict[str, Any]] = {}

        if self.bench_json.is_file():
            data = json.loads(self.bench_json.read_text(encoding="utf-8"))
            suites = data.get("suites", {})

            # 1. Official LIBERO (40 BDDL tasks)
            lib = suites.get("libero_40", {})
            for t in lib.get("tasks", []):
                sname = t.get("suite", "libero_spatial")
                tid = int(t.get("task_id", 0))
                task_spec = f"{sname}:{tid}"
                key = safe_task_key("libero", task_spec)
                sr = float(t.get("success_rate_pct", 0.0))
                items.append({
                    "key": key,
                    "suite": "libero",
                    "subsuite": sname,
                    "task": task_spec,
                    "label": f"{sname} #{tid:02d}",
                    "language": t.get("language", t.get("name", task_spec)),
                    "robot": "Franka Panda 7-DOF",
                    "sr_pct": sr,
                    "successes": int(t.get("successes", 0)),
                    "episodes": int(t.get("episodes", 1)),
                    "subgoals": int(t.get("subgoals", 1)),
                    "jepa_ms": float(t.get("jepa_mean_plan_ms", 0.0)),
                    "status": "PASS" if sr > 0 else "FAIL",
                })
            suite_stats["libero"] = {
                "name": "LIBERO (4 Suites · 40 Tasks)",
                "total": int(lib.get("total_tasks", 40)),
                "sr_pct": float(lib.get("overall_success_rate_pct", 0.0)),
                "by_suite": lib.get("by_suite", {}),
            }

            # 2. robosuite 1.4.1 Franka Panda (4 tasks)
            robo = suites.get("robosuite_panda", {})
            robo_lang = {
                "Lift": "Grasp the red cube and lift it above the table",
                "Stack": "Pick up cube A and stack it stably onto cube B",
                "PickPlaceCan": "Pick the soda can and drop it inside the target bin",
                "Door": "Grasp door handle, turn latch, and pull the door open",
            }
            for t in robo.get("tasks", []):
                tname = str(t.get("task", ""))
                key = safe_task_key("robosuite", tname)
                sr = float(t.get("success_rate_pct", 0.0))
                items.append({
                    "key": key,
                    "suite": "robosuite",
                    "subsuite": "Panda OSC_POSE",
                    "task": tname,
                    "label": f"robosuite / {tname}",
                    "language": robo_lang.get(tname, f"robosuite Franka Panda: {tname}"),
                    "robot": "Franka Panda 7-DOF",
                    "sr_pct": sr,
                    "successes": int(t.get("successes", 0)),
                    "episodes": int(t.get("episodes", 3)),
                    "subgoals": 1,
                    "jepa_ms": float(t.get("jepa_mean_plan_ms", 0.0)),
                    "status": "PASS" if sr > 0 else "FAIL",
                })
            suite_stats["robosuite"] = {
                "name": "robosuite v1.4.1 (Franka Panda)",
                "total": len(robo.get("tasks", [])),
                "sr_pct": float(robo.get("mean_success_rate_pct", 0.0)),
            }

            # 3. Meta-World MT50 (50 tasks)
            mw = suites.get("metaworld_mt50", {})
            for t in mw.get("tasks", []):
                tname = str(t.get("task", ""))
                key = safe_task_key("metaworld", tname)
                sr = float(t.get("success_rate_pct", 0.0))
                in_mt10 = bool(t.get("in_mt10", False))
                items.append({
                    "key": key,
                    "suite": "metaworld",
                    "subsuite": "MT10" if in_mt10 else "MT50",
                    "task": tname,
                    "label": tname,
                    "language": f"Meta-World {'MT10' if in_mt10 else 'MT50'} Sawyer manipulation: {tname}",
                    "robot": "Sawyer 7-DOF",
                    "sr_pct": sr,
                    "successes": int(t.get("successes", 0)),
                    "episodes": int(t.get("episodes", 3)),
                    "subgoals": 1,
                    "jepa_ms": float(mw.get("jepa_mean_plan_ms", 0.0)),
                    "status": "PASS" if sr > 0 else "FAIL",
                })
            suite_stats["metaworld"] = {
                "name": "Meta-World MT50 (50 Tasks)",
                "total": int(mw.get("total_tasks", 50)),
                "sr_pct": float(mw.get("overall_mean_success_rate_pct", 0.0)),
                "mt10_sr_pct": float(mw.get("mt10_mean_success_rate_pct", 0.0)),
                "solved": int(mw.get("tasks_with_success", 0)),
            }

            # 4. Gymnasium-Robotics (Fetch x4 + FrankaKitchen-v1)
            gr = suites.get("gymnasium_robotics", {})
            gr_lang = {
                "FetchReach-v4": "Move Fetch 7-DOF end-effector to the 3D red target sphere",
                "FetchPush-v4": "Push the block across the table surface onto the red goal",
                "FetchPickAndPlace-v4": "Grasp the block, lift it, and carry it to the 3D goal",
                "FetchSlide-v4": "Strike the puck with calibrated velocity onto the distant goal",
            }
            for t in gr.get("fetch_tasks", []):
                eid = str(t.get("env_id", ""))
                key = safe_task_key("gymnasium_robotics", eid)
                sr = float(t.get("success_rate_pct", 0.0))
                items.append({
                    "key": key,
                    "suite": "gymnasium_robotics",
                    "subsuite": "Fetch",
                    "task": eid,
                    "label": eid,
                    "language": gr_lang.get(eid, eid),
                    "robot": "Fetch 7-DOF",
                    "sr_pct": sr,
                    "successes": int(t.get("successes", 0)),
                    "episodes": int(t.get("episodes", 10)),
                    "subgoals": 1,
                    "jepa_ms": float(t.get("jepa_plan_ms", 0.0)),
                    "status": "PASS" if sr > 0 else "FAIL",
                })
            fk = gr.get("franka_kitchen")
            if isinstance(fk, dict):
                eid = str(fk.get("env_id", "FrankaKitchen-v1"))
                key = safe_task_key("gymnasium_robotics", eid)
                sr = float(fk.get("success_rate_pct", 0.0))
                mean_sub = fk.get("mean_subtasks_completed", 0)
                items.append({
                    "key": key,
                    "suite": "gymnasium_robotics",
                    "subsuite": f"Kitchen {mean_sub}/4",
                    "task": eid,
                    "label": eid,
                    "language": f"Multi-task Franka Kitchen ({mean_sub}/4 subtasks): microwave, kettle, light switch, slide cabinet",
                    "robot": "Franka Panda 7-DOF",
                    "sr_pct": sr,
                    "successes": int(round(sr / 100.0 * int(fk.get("episodes", 5)))),
                    "episodes": int(fk.get("episodes", 5)),
                    "subgoals": 4,
                    "jepa_ms": 0.42,
                    "status": "PASS" if sr > 0 else "FAIL",
                })
            suite_stats["gymnasium_robotics"] = {
                "name": "Gymnasium-Robotics (5 Tasks)",
                "total": len(gr.get("fetch_tasks", [])) + (1 if fk else 0),
                "sr_pct": float(gr.get("fetch_mean_success_rate_pct", 0.0)),
            }

        # Annotate every item with cached trajectory replay availability + latest live run result
        for it in items:
            key = it["key"]
            traj_file = self.traj_dir / f"{key}.json"
            it["has_trajectory"] = traj_file.is_file()
            if it["has_trajectory"] and key not in self._live_summaries:
                try:
                    meta = json.loads(traj_file.read_text(encoding="utf-8")).get("meta")
                    if isinstance(meta, dict):
                        self._live_summaries[key] = meta
                except Exception:
                    pass
            live = self._live_summaries.get(key)
            if live:
                it["live_last"] = {
                    "success": bool(live.get("success", False)),
                    "total_steps": int(live.get("total_steps", 0)),
                    "wall_s": float(live.get("wall_s", 0.0)),
                    "final_dist_mm": float(live.get("final_dist_mm", 0.0)),
                    "timestamp": live.get("timestamp", ""),
                }

        return {
            "total_tasks": len(items),
            "cached_trajectories": sum(1 for it in items if it["has_trajectory"]),
            "suite_stats": suite_stats,
            "runner": self.status_dict(),
            "tasks": items,
        }

    def load_trajectory(self, key: str) -> Optional[Dict[str, Any]]:
        """Load a saved complete replayable trajectory bundle by sanitized task key."""
        clean = re.sub(r"[^a-zA-Z0-9._-]+", "_", key)
        fp = (self.traj_dir / f"{clean}.json").resolve()
        if not str(fp).startswith(str(self.traj_dir.resolve())) or not fp.is_file():
            return None
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return None

    async def stop(self) -> Dict[str, Any]:
        """Abort any active single or batch MuJoCo benchmark run immediately."""
        self._stop_flag = True
        if self._proc is not None and self._proc.returncode is None:
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._proc = None
        self._task = None
        self.running = False
        self.active_suite = ""
        self.active_task = ""
        self.active_key = ""
        self.batch_total = 0
        self.batch_done = 0
        await self._emit({"type": "bench_status", "runner": self.status_dict()})
        return {"ok": True, "runner": self.status_dict()}

    async def start_single(
        self,
        suite: str,
        task: str,
        episode: int = 0,
        size: int = 256,
        frame_stride: int = 2,
        pace_ms: int = 25,
    ) -> Dict[str, Any]:
        """Start streaming execution of a single official MuJoCo benchmark task."""
        return await self.start_batch(
            [{"suite": suite, "task": task, "episode": episode}],
            size=size,
            frame_stride=frame_stride,
            pace_ms=pace_ms,
        )

    async def start_batch(
        self,
        items: List[Dict[str, Any]],
        size: int = 256,
        frame_stride: int = 2,
        pace_ms: int = 25,
    ) -> Dict[str, Any]:
        """Start sequential live visual execution of 1 or more official benchmark tasks."""
        if not items:
            return {"ok": False, "error": "No tasks specified"}
        await self.stop()

        self._stop_flag = False
        self.running = True
        self.last_error = ""
        self.batch_total = len(items)
        self.batch_done = 0
        first = items[0]
        self.active_suite = str(first.get("suite", ""))
        self.active_task = str(first.get("task", ""))
        self.active_key = safe_task_key(self.active_suite, self.active_task)

        self._task = asyncio.create_task(self._run_queue(items, size, frame_stride, pace_ms))
        await self._emit({"type": "bench_status", "runner": self.status_dict()})
        return {"ok": True, "queued": len(items), "runner": self.status_dict()}

    async def _run_queue(
        self,
        items: List[Dict[str, Any]],
        size: int,
        frame_stride: int,
        pace_ms: int,
    ) -> None:
        try:
            for idx, item in enumerate(items):
                if self._stop_flag:
                    break
                suite = str(item.get("suite", ""))
                task = str(item.get("task", ""))
                episode = int(item.get("episode", 0))
                self.active_suite = suite
                self.active_task = task
                self.active_key = safe_task_key(suite, task)
                self.batch_done = idx

                await self._emit({
                    "type": "bench_batch_progress",
                    "index": idx,
                    "total": len(items),
                    "suite": suite,
                    "task": task,
                    "key": self.active_key,
                })

                cmd = [
                    self.bench_python,
                    str(self.runner_script),
                    "--suite", suite,
                    "--task", task,
                    "--episode", str(episode),
                    "--size", str(size),
                    "--frame-stride", str(frame_stride),
                    "--pace-ms", str(pace_ms),
                ]
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    limit=16 * 1024 * 1024,
                )
                self._proc = proc
                assert proc.stdout is not None

                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith(EVENT_PREFIX):
                        continue
                    try:
                        ev = json.loads(line[len(EVENT_PREFIX):])
                    except ValueError:
                        continue
                    if ev.get("type") == "bench_done" and isinstance(ev.get("summary"), dict):
                        self._live_summaries[str(ev.get("key", self.active_key))] = ev["summary"]
                    elif ev.get("type") == "bench_error":
                        self.last_error = str(ev.get("error", ""))
                    await self._emit(ev)

                await proc.wait()
                if proc.returncode not in (0, None) and not self._stop_flag:
                    err_txt = ""
                    if proc.stderr is not None:
                        try:
                            err_txt = (await proc.stderr.read()).decode("utf-8", errors="replace")[-400:]
                        except Exception:
                            pass
                    if not self.last_error:
                        self.last_error = err_txt or f"Worker exited with code {proc.returncode}"
                        await self._emit({
                            "type": "bench_error",
                            "suite": suite,
                            "task": task,
                            "key": self.active_key,
                            "error": self.last_error,
                        })

                self.batch_done = idx + 1
                self._proc = None
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.last_error = str(exc)
            await self._emit({"type": "bench_error", "error": self.last_error})
        finally:
            self.running = False
            self.active_suite = ""
            self.active_task = ""
            self.active_key = ""
            await self._emit({"type": "bench_status", "runner": self.status_dict()})
