"""Runtime configuration loader and live hot-swap manager for Kinesis."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8790
    control_hz: int = 25


@dataclass
class LLMConfig:
    mode: str = "local"  # "local" | "openai_compatible"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: str = ""
    api_key_env: str = "RUA_API_KEY"
    timeout_sec: float = 12.0
    multimodal_vision: bool = True

    def resolved_api_key(self) -> str:
        override = str(getattr(self, "api_key_override", "") or "")
        if override:
            return override
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            val = os.environ.get(self.api_key_env, "")
            if val:
                return val
        if "deepseek" in self.base_url.lower():
            return os.environ.get("DEEPSEEK_API_KEY", "")
        return ""


@dataclass
class OmniConfig:
    full_duplex: bool = True
    act_before_finish: bool = True
    barge_in_enabled: bool = True
    tts_enabled: bool = True
    vad_sensitivity: float = 0.65
    echo_suppression_enabled: bool = True
    smart_endpointing: bool = True
    server_tts_enabled: bool = False
    tts_rate: float = 1.12
    vad_silence_ms: int = 850
    vad_fast_silence_ms: int = 560


@dataclass
class JEPAConfig:
    latent_dim: int = 32
    cem_samples: int = 64
    cem_elites: int = 12
    cem_iterations: int = 3
    horizon: int = 8
    surprise_threshold: float = 0.22
    online_learning_rate: float = 0.015
    obstacle_weight: float = 4.5
    smoothness_weight: float = 0.08
    visual_mpc_weight: float = 0.0
    shadow_mode: bool = False


@dataclass
class AgentConfig:
    execution_mode: str = "planning"  # "fast" | "planning"
    reflection_enabled: bool = True
    memory_max_keyframes: int = 400


@dataclass
class RUAConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    omni: OmniConfig = field(default_factory=OmniConfig)
    jepa: JEPAConfig = field(default_factory=JEPAConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    def to_public_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # Mask API key for safe display over HTTP/WS
        raw_key = self.llm.resolved_api_key()
        if raw_key:
            data["llm"]["api_key_configured"] = True
            data["llm"]["api_key"] = raw_key[:4] + "..." + raw_key[-4:] if len(raw_key) > 8 else "****"
        else:
            data["llm"]["api_key_configured"] = False
            data["llm"]["api_key"] = ""
        return data

    def apply_patch(self, patch: Dict[str, Any]) -> None:
        """Hot-update config sections from /v1/config without restarting."""
        section_map = {
            "server": self.server,
            "llm": self.llm,
            "omni": self.omni,
            "jepa": self.jepa,
            "agent": self.agent,
        }
        for sec_name, values in patch.items():
            if sec_name not in section_map or not isinstance(values, dict):
                continue
            target = section_map[sec_name]
            for key, val in values.items():
                if not hasattr(target, key):
                    continue
                if sec_name == "llm" and key == "api_key" and isinstance(val, str) and ("..." in val or val == "****"):
                    continue  # Ignore masked placeholder
                current = getattr(target, key)
                try:
                    if key == "shadow_mode" and not isinstance(val, bool):
                        continue
                    if isinstance(current, bool):
                        cast_val = bool(val)
                    elif isinstance(current, int):
                        cast_val = int(val)
                    elif isinstance(current, float):
                        cast_val = float(val)
                    else:
                        cast_val = str(val)
                    if key == "visual_mpc_weight" and not 0 <= cast_val <= 1:
                        continue
                    setattr(target, key, cast_val)
                except (ValueError, TypeError):
                    continue


def _parse_simple_toml(text: str) -> Dict[str, Dict[str, Any]]:
    """Minimal dependency-free TOML parser for Python 3.9 compatibility."""
    result: Dict[str, Dict[str, Any]] = {}
    section = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # Strip inline comments outside quotes
        if "#" in line:
            in_quotes = False
            cleaned = []
            for ch in line:
                if ch == '"':
                    in_quotes = not in_quotes
                if ch == "#" and not in_quotes:
                    break
                cleaned.append(ch)
            line = "".join(cleaned).strip()
        sec_match = re.match(r"^\[([A-Za-z0-9_]+)\]$", line)
        if sec_match:
            section = sec_match.group(1)
            result.setdefault(section, {})
            continue
        if "=" in line and section:
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if v.startswith('"') and v.endswith('"'):
                parsed: Any = v[1:-1]
            elif v.lower() in ("true", "false"):
                parsed = v.lower() == "true"
            else:
                try:
                    parsed = float(v) if "." in v else int(v)
                except ValueError:
                    parsed = v
            result[section][k] = parsed
    return result


def load_config(path: Path | None = None) -> RUAConfig:
    cfg = RUAConfig()
    if path is None:
        path = Path(__file__).resolve().parent.parent / "config.toml"
    if path.exists():
        parsed = _parse_simple_toml(path.read_text(encoding="utf-8"))
        cfg.apply_patch(parsed)

    # Environment overrides
    if os.environ.get("RUA_API_BASE_URL"):
        cfg.llm.base_url = os.environ["RUA_API_BASE_URL"]
    if os.environ.get("RUA_MODEL"):
        cfg.llm.model = os.environ["RUA_MODEL"]
    if os.environ.get("RUA_API_KEY"):
        cfg.llm.api_key = os.environ["RUA_API_KEY"]
    if os.environ.get("RUA_LLM_MODE") in ("local", "openai_compatible"):
        cfg.llm.mode = os.environ["RUA_LLM_MODE"]
    return cfg
