"""Embodied Semantic, Spatial, Anaphoric, Property & Negation Grounder for Kinesis RUA.

Bridges natural human language (Chinese & English) with the live 3D tabletop scene graph,
EmbodiedMemory discourse/disturbance state, multi-embodiment targets, and optional
Grounding-DINO open-vocabulary visual detections.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple


# Negation / exclusion clause patterns ("但别动X", "不要碰X", "除了X", "except X", "don't touch X")
_EXCLUSION_SPLIT_PATTERNS = [
    r"(?:但是|但|不过)?\s*(?:别动|不要动|别碰|不要碰|别拿|不要拿|别管|忽略|跳过)\s*([^，,。;；]+)",
    r"(?:除了|除开|不包含|不包括)\s*([^，,。;；以外之外]+?)(?:以外|之外)?",
    r"(?:except|excluding|but\s+don'?t\s+(?:touch|move)|leave)\s+([a-zA-Z0-9_\s]+?)(?:\s+alone|$|,|;)",
]

_NEAREST_PATTERNS = [
    "最靠近", "离", "旁边", "附近", "最近", "邻近",
    "nearest to", "closest to", "next to", "beside", "near the",
]

_DISTURBED_ANAPHORA = [
    "刚才被移动", "刚才移动", "被移动的", "移动过的", "刚动过的", "刚滑落的",
    "moved object", "that moved", "shifted object", "just moved",
]

_HELD_ANAPHORA = [
    "手里", "手中", "抓着的", "拿着的", "夹着的", "当前抓的",
    "held object", "in hand", "holding", "what you're holding",
]

_DISCOURSE_ANAPHORA = [
    "把它", "将它", "把这", "把那", "刚才那个", "刚才的", "上一个", "之前那个",
    "那个物体", "这个物体", "那个东西", "这个东西", "这个杯子", "那个杯子",
    "put it", "place it", "move it", "pick it", "grab it", "that one", "that object",
]

_EMPTY_ZONE_MARKERS = [
    "空区域", "空着的区域", "空的区域", "没放东西", "没有东西", "没被占用",
    "空闲区域", "空闲的区", "空位", "empty zone", "unoccupied", "free zone", "vacant zone",
]

_FRAGILE_MARKERS = ["易碎", "脆弱", "容易碎", "fragile", "delicate"]
_DRINKWARE_MARKERS = ["杯子", "杯", "cup", "cups", "mug", "glass", "drinkware"]
_ALL_QUANTIFIERS = ["所有", "全部", "每个", "都", "all ", "every "]


class EmbodiedGrounder:
    """Zero-dependency + visual-fused embodied reference resolver."""

    @staticmethod
    def _match_objects_ordered(text: str, env: Any) -> List[str]:
        """Match explicit object aliases in appearance order, preferring longer specific aliases."""
        low = text.lower()
        # Collect (start_idx, -alias_len, obj_id) so longer aliases win at the same span
        candidates: List[Tuple[int, int, int, str]] = []
        for oid, obj in env.objects.items():
            for alias in obj.aliases:
                al = alias.lower()
                idx = low.find(al)
                if idx != -1:
                    candidates.append((idx, idx + len(al), -len(al), oid))

        # Sort by longest match first, resolve non-overlapping spans, then sort by appearance order
        candidates.sort(key=lambda x: (x[2], x[0]))
        claimed_spans: List[Tuple[int, int]] = []
        selected: List[Tuple[int, str]] = []
        seen_oids = set()
        for start, end, _neg_len, oid in candidates:
            if oid in seen_oids:
                continue
            overlaps = any(not (end <= s or start >= e) for s, e in claimed_spans)
            if overlaps:
                continue
            claimed_spans.append((start, end))
            selected.append((start, oid))
            seen_oids.add(oid)

        selected.sort(key=lambda x: x[0])
        return [oid for _, oid in selected]

    @classmethod
    def extract_exclusions(cls, text: str, env: Any) -> Tuple[str, List[str]]:
        """Extract excluded object IDs from negation clauses and strip exclusion text."""
        excluded: List[str] = []
        cleaned = text
        for pat in _EXCLUSION_SPLIT_PATTERNS:
            for m in re.finditer(pat, cleaned, flags=re.IGNORECASE):
                seg = m.group(1)
                matched = cls._match_objects_ordered(seg, env)
                if matched:
                    for oid in matched:
                        if oid not in excluded:
                            excluded.append(oid)
                    cleaned = cleaned.replace(m.group(0), " ")
        return re.sub(r"\s+", " ", cleaned).strip(), excluded

    @classmethod
    def resolve_objects(
        cls,
        clause: str,
        env: Any,
        memory: Any = None,
        models: Any = None,
        excluded: Optional[List[str]] = None,
    ) -> Tuple[List[str], str]:
        """Resolve one or more target object IDs using spatial, memory, property, and alias cues."""
        excl = set(excluded or [])
        low = clause.lower().strip()
        objs = env.objects

        def _filter(ids: List[str]) -> List[str]:
            return [oid for oid in ids if oid in objs and oid not in excl]

        # 1. Spatial Relation: "最靠近 X 的物体" / "nearest to X" / "X 旁边的物体"
        if any(m in low for m in _NEAREST_PATTERNS):
            # Look for anchor object inside clause
            anchor_ids = cls._match_objects_ordered(low, env)
            if anchor_ids:
                anchor_id = anchor_ids[0]
                anchor_pos = objs[anchor_id].pos
                best_oid = None
                best_d = 1e9
                for oid, obj in objs.items():
                    if oid == anchor_id or oid in excl:
                        continue
                    d = math.hypot(obj.pos[0] - anchor_pos[0], obj.pos[1] - anchor_pos[1])
                    if d < best_d:
                        best_d = d
                        best_oid = oid
                if best_oid:
                    return [best_oid], f"spatial_nearest(anchor={anchor_id}, d={best_d:.3f}m)"

        # 2. Spatial Extrema: leftmost / rightmost / frontmost / backmost
        if any(k in low for k in ["最左边", "最左的", "leftmost"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = min(cand, key=lambda o: o.pos[0])
                return [pick.obj_id], "spatial_leftmost"
        if any(k in low for k in ["最右边", "最右的", "rightmost"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = max(cand, key=lambda o: o.pos[0])
                return [pick.obj_id], "spatial_rightmost"
        if any(k in low for k in ["最前面", "最靠前", "frontmost"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = min(cand, key=lambda o: o.pos[1])
                return [pick.obj_id], "spatial_frontmost"
        if any(k in low for k in ["最后面", "最靠后", "backmost"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = max(cand, key=lambda o: o.pos[1])
                return [pick.obj_id], "spatial_backmost"

        # 3. Objects currently inside a source zone ("把A区里的东西移到C区")
        if any(k in low for k in ["里的东西", "里的物体", "里面的", "区里", "in tray", "in coaster", "in bin"]):
            for zid, z in env.zones.items():
                if any(al in low for al in z.aliases):
                    # Ensure this zone appears as the source (before "移到/放到/to")
                    in_zone = _filter([oid for oid, o in objs.items() if o.zone == zid])
                    if in_zone:
                        return in_zone, f"spatial_in_zone({zid})"

        # 4. Episodic Memory Disturbance Anaphora ("刚才被移动的那个物体")
        if any(m in low for m in _DISTURBED_ANAPHORA):
            if memory is not None:
                dist_oid = getattr(memory, "last_disturbed_obj_id", None)
                if dist_oid and dist_oid in objs and dist_oid not in excl:
                    return [dist_oid], f"memory_disturbed({dist_oid})"
                # Fallback: most recently moved object in ledger
                ledger = getattr(memory, "object_ledger", {})
                moved = [
                    (e.get("last_moved_sim_time", -1.0), oid)
                    for oid, e in ledger.items()
                    if e.get("move_count", 0) > 0 and oid not in excl
                ]
                if moved:
                    moved.sort(reverse=True)
                    return [moved[0][1]], f"memory_ledger_moved({moved[0][1]})"

        # 5. Property & Superlative Sets ("所有易碎的杯子", "非易碎最轻的", "最重的物体")
        # Polarity guard: filter negated fragility ("非易碎", "不是易碎", "non-fragile", "not fragile") FIRST!
        _NON_FRAGILE_PAT = r"(?:非易碎|不是易碎品?|不易碎|不怕摔|non[-\s]?fragile|not\s+fragile|sturdy)"
        want_non_fragile = bool(re.search(_NON_FRAGILE_PAT, low, flags=re.IGNORECASE))
        low_no_neg_frag = re.sub(_NON_FRAGILE_PAT, " ", low, flags=re.IGNORECASE)
        want_fragile = (not want_non_fragile) and any(m in low_no_neg_frag for m in _FRAGILE_MARKERS)

        if want_non_fragile or want_fragile:
            pool_ids = _filter([oid for oid, o in objs.items() if (not o.fragile if want_non_fragile else o.fragile)])
            if pool_ids:
                # Chain with superlatives when both polarity & comparative are present ("最轻的非易碎物品", "离中心最近的")
                if any(k in low for k in ["最轻", "lightest"]):
                    pick = min((objs[oid] for oid in pool_ids), key=lambda o: o.mass)
                    return [pick.obj_id], f"property_{'non_fragile' if want_non_fragile else 'fragile'}+lightest({pick.mass}kg)"
                if any(k in low for k in ["最重", "heaviest"]):
                    pick = max((objs[oid] for oid in pool_ids), key=lambda o: o.mass)
                    return [pick.obj_id], f"property_{'non_fragile' if want_non_fragile else 'fragile'}+heaviest({pick.mass}kg)"
                if any(k in low for k in ["离中心最近", "最靠近中心", "closest to center", "nearest center"]):
                    pick = min((objs[oid] for oid in pool_ids), key=lambda o: math.hypot(o.pos[0], o.pos[1]))
                    return [pick.obj_id], f"property_{'non_fragile' if want_non_fragile else 'fragile'}+nearest_center"
                if want_fragile:
                    explicit = _filter(cls._match_objects_ordered(low, env))
                    has_specific_color = any(
                        any(c in low for c in [objs[oid].color_name, "红", "黄", "蓝", "绿", "橙"])
                        for oid in explicit
                    )
                    if has_specific_color and explicit:
                        return explicit, "property+color_explicit"
                    if any(q in low for q in _ALL_QUANTIFIERS) or any(d in low for d in _DRINKWARE_MARKERS) or "易碎品" in low or "fragile" in low:
                        return pool_ids, f"property_fragile_set({len(pool_ids)})"
                    return [pool_ids[0]], "property_fragile_single"
                # Non-fragile explicit alias intersection or full non-fragile set
                explicit = [oid for oid in _filter(cls._match_objects_ordered(low, env)) if oid in pool_ids]
                if explicit:
                    return explicit, f"property_non_fragile_explicit({len(explicit)})"
                if any(q in low for q in _ALL_QUANTIFIERS):
                    return pool_ids, f"property_non_fragile_set({len(pool_ids)})"
                return [pool_ids[0]], "property_non_fragile_single"

        if any(k in low for k in ["最轻", "lightest"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = min(cand, key=lambda o: o.mass)
                return [pick.obj_id], f"property_lightest({pick.mass}kg)"
        if any(k in low for k in ["最重", "heaviest"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = max(cand, key=lambda o: o.mass)
                return [pick.obj_id], f"property_heaviest({pick.mass}kg)"
        if any(k in low for k in ["最高", "tallest"]):
            cand = [o for oid, o in objs.items() if oid not in excl]
            if cand:
                pick = max(cand, key=lambda o: o.height)
                return [pick.obj_id], f"property_tallest({pick.height}m)"

        # 6. Explicit object aliases (longest-match first, appearance order)
        explicit = _filter(cls._match_objects_ordered(low, env))
        if explicit:
            tag = "scene_alias"
            # Attach Grounding-DINO open-vocab corroboration if fresh detections exist
            if models is not None and getattr(models, "latest_detections", None):
                dets = models.latest_detections.get("exo") or []
                if dets:
                    tag = f"scene_alias+gdino({len(dets)})"
            return explicit, tag

        # 7. Held-object Anaphora ("手里的", "正在抓的")
        if any(m in low for m in _HELD_ANAPHORA):
            held = env.held_object_id
            if held and held in objs and held not in excl:
                return [held], f"anaphora_held({held})"

        # 8. Discourse Coreference ("把它", "刚才那个", "put it")
        if any(m in low for m in _DISCOURSE_ANAPHORA) or re.search(r"\b(it|that)\b", low):
            if env.held_object_id and env.held_object_id not in excl:
                return [env.held_object_id], f"anaphora_held({env.held_object_id})"
            if memory is not None:
                last_oid = getattr(memory, "last_mentioned_obj_id", None)
                if last_oid and last_oid in objs and last_oid not in excl:
                    return [last_oid], f"anaphora_discourse({last_oid})"
                dist_oid = getattr(memory, "last_disturbed_obj_id", None)
                if dist_oid and dist_oid in objs and dist_oid not in excl:
                    return [dist_oid], f"anaphora_disturbed({dist_oid})"

        return [], "none"

    @classmethod
    def resolve_zone(cls, clause: str, env: Any, memory: Any = None) -> Tuple[Optional[str], str]:
        """Resolve destination zone via explicit alias, unoccupied/empty query, or discourse memory."""
        low = clause.lower().strip()

        # 1. Dynamic unoccupied/empty zone ("没放东西的空区域", "empty zone")
        if any(m in low for m in _EMPTY_ZONE_MARKERS):
            counts: Dict[str, int] = {zid: 0 for zid in env.zones}
            for obj in env.objects.values():
                if not obj.grasped and obj.zone in counts:
                    counts[obj.zone] += 1
            # Prefer genuinely empty zone (count == 0), deterministic tie-break
            best_zid = min(counts.keys(), key=lambda z: (counts[z], z))
            return best_zid, f"dynamic_empty_zone({best_zid}, occupancy={counts[best_zid]})"

        # 2. Explicit alias match (prefer destination after "放到/移到/放进/to/into" if two zones appear)
        search_text = low
        for prep in ["放到", "移到", "放进", "搬到", "拿去", "改放", "放入", " to ", " into ", " onto "]:
            if prep in low:
                idx = low.rfind(prep)
                tail = low[idx:]
                if env.resolve_zone(tail) is not None:
                    search_text = tail
                    break

        z = env.resolve_zone(search_text)
        if z is not None:
            return z.zone_id, f"zone_alias({z.zone_id})"

        # 3. Discourse zone coreference ("刚才那个区域", "same zone")
        if any(k in low for k in ["同一个区", "刚才那个区", "那里", "same zone", "there"]):
            if memory is not None and getattr(memory, "last_mentioned_zone_id", None):
                zid = memory.last_mentioned_zone_id
                if zid in env.zones:
                    return zid, f"anaphora_zone({zid})"

        return None, "none"

    @staticmethod
    def parse_nudge_delta(text: str) -> Tuple[List[float], str]:
        """Parse nuanced directional nudges with optional magnitude or metric distances."""
        low = text.lower()
        step = 0.09
        mag_tag = "standard"

        # Explicit metric distance e.g. "5厘米", "10cm", "0.06米"
        m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:厘米|公分|cm)", low)
        m_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:米|m\b)", low)
        if m_cm:
            step = max(0.02, min(0.22, float(m_cm.group(1)) / 100.0))
            mag_tag = f"{step * 100:.0f}cm"
        elif m_m:
            step = max(0.02, min(0.22, float(m_m.group(1))))
            mag_tag = f"{step:.2f}m"
        elif any(k in low for k in ["一点", "微微", "稍微", "轻", "微调", "slightly", "a bit", "little", "gently"]):
            step = 0.055
            mag_tag = "fine"
        elif any(k in low for k in ["大幅", "多一点", "远一点", "很多", "far", "a lot", "more"]):
            step = 0.14
            mag_tag = "large"

        dx = dy = dz = 0.0
        if any(k in low for k in ["左", "left"]):
            dx -= step
        if any(k in low for k in ["右", "right"]):
            dx += step
        if any(k in low for k in ["前", "远", "forward", "advance", "push"]):
            dy += step
        if any(k in low for k in ["后", "近", "back", "retract", "pull"]):
            dy -= step
        if any(k in low for k in ["高", "上", "抬", "升", "up", "lift", "ascend", "rise", "elevate"]):
            dz += step
        if any(k in low for k in ["低", "下", "降", "落", "down", "lower", "descend"]):
            dz -= step

        return [dx, dy, dz], mag_tag
