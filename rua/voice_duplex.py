"""Full-Duplex Voice Signal Processing, Echo Suppression, Speech Chunking & Local TTS for Kinesis RUA.

Provides production-grade, zero-extra-dependency building blocks for both directions of
full-duplex human-robot voice interaction:

  Input Path (Human -> RUA):
    - `AdaptiveVoiceVAD`: Dynamic noise-floor + ZCR Voice Activity Detector with a 320 ms
      pre-roll PCM ring buffer (eliminating word-onset clipping), double-talk hysteresis
      while robot TTS is playing, and adaptive smart endpointing.
    - `EmbodiedASRNormalizer`: General Traditional->Simplified Chinese & robotics spoken-form
      normalizer + domain `initial_prompt` for Faster-Whisper.
    - `build_confidence_gated_partial`: Negation-preserving calibrated confidence gate for
      Earlybird-29M & streaming ASR partials (never drops "don't"/"not"/"别" before "stop").
    - `SelfEchoSuppressor`: Rolling semantic/bigram acoustic feedback suppressor that stops
      the robot from triggering E-Stop or tasks on its own speaker bleed.

  Output Path (RUA -> Human):
    - `SpeechOutputPlanner`: Spoken-style text normalizer (strips UI tags & converts telemetry
      symbols into natural speech), automatic ZH/EN language detection, low-latency streaming
      clause chunking (`gen_id`, `chunk_idx`, `is_final`), and priority/politeness arbitration.
    - `LocalTTSSynthesizer`: Offline-first 16 kHz mono WAV local speech synthesizer (macOS
      native `say` with Tingting/Samantha voices + LRU cache + safe browser-TTS fallback).
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np


# ==============================================================================
# Embodied ASR Domain Prompt, Normalization & Negation-Safe Partial Gating
# ==============================================================================

WHISPER_INITIAL_PROMPT_ZH = (
    "以下是具身智能机器人桌面操控语音指令，请使用简体中文自然标点输出。"
    "请把红色马克杯放到B区杯垫，把蓝色方块放到C区回收盒，把绿色饮料瓶放到A区托盘，"
    "把黄色玻璃杯和橙色苹果放到空区域。急停，立刻停下来，别停下，继续。"
    "小黄鸭，灵巧手，宇树机器狗，台阶斜坡，仓库，厨房，你现在抓的是什么，电量多少。"
)

_TRAD_TO_SIMP_SRC = "紅藍綠黃區點墊馬克盤塊續靈巧鴨臺階這什麼現剛請幫給動張開鬆撿揀擺歸還轉讓問説話語圖視電量檢測障礙態暫停機恢復處於"
_TRAD_TO_SIMP_DST = "红蓝绿黄区点垫马克盘块续灵巧鸭台阶这什么现刚请帮给动张开松捡拣摆归还转让问说话语图视电量检测障碍态暂停机恢复处于"
# Ensure equal length before building translation table
_MIN_T2S = min(len(_TRAD_TO_SIMP_SRC), len(_TRAD_TO_SIMP_DST))
_TRAD_TO_SIMP_TABLE = str.maketrans(_TRAD_TO_SIMP_SRC[:_MIN_T2S], _TRAD_TO_SIMP_DST[:_MIN_T2S])

# General Mandarin ASR homophone / spacing repairs for tabletop zones & common manipulation nouns
_ASR_PHONETIC_REPAIRS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"马克\s*[飞非杯盃]"), "马克杯"),
    (re.compile(r"杯\s*[点电垫]"), "杯垫"),
    (re.compile(r"飞\s*[点电垫]"), "杯垫"),
    (re.compile(r"托\s*盘"), "托盘"),
    (re.compile(r"回收\s*[盒和合]"), "回收盒"),
    (re.compile(r"[急集即]\s*停"), "急停"),
    (re.compile(r"(?:^|(?<=[\s到在去往把、，,]))[aA][\s、，,]*区"), "A区"),
    (re.compile(r"(?:^|(?<=[\s到在去往把、，,]))(?:[bB]|逼|比|币)[\s、，,]*[区去]"), "B区"),
    (re.compile(r"(?:^|(?<=[\s到在去往把、，,]))(?:[cC]|西|希)[\s、，,]*[区去]"), "C区"),
    (re.compile(r"放到[、，,\s]+([A-C]区)"), r"放到\1"),
    (re.compile(r"([A-C]区)[、，,\s]+(托盘|杯垫|回收盒)"), r"\1\2"),
    (re.compile(r"\bcoaster\s+(?:be|bee|v|ve|d)\b", re.IGNORECASE), "coaster B"),
    (re.compile(r"\bzone\s+(?:be|bee|v)\b", re.IGNORECASE), "zone B"),
    (re.compile(r"\bzone\s+see\b", re.IGNORECASE), "zone C"),
    (re.compile(r"\btray\s+(?:eh|hey)\b", re.IGNORECASE), "tray A"),
]

_STOP_WORDS_EN = {"stop", "halt", "freeze", "pause", "estop"}
_STOP_WORDS_ZH = {"急停", "停下", "停止", "暂停", "别动", "等等"}
_NEGATION_WORDS_EN = {"dont", "don't", "do", "not", "never", "without", "no"}
_NEGATION_WORDS_ZH = {"别", "不要", "不用", "不必", "无需", "千万别", "千万不要", "勿", "不"}

_RAW_NEG_STOP_RE = re.compile(
    r"(?:(?:别|不要|不用|不必|无需|千万别|千万不要|勿|不)\s*(?:停下|停止|暂停|中止|中断|打断|停))"
    r"|(?:\b(?:don'?t|do\s+not|never|without|not|no)\s+(?:stop|stopping|halt|halting|pause|pausing|freeze)\b)",
    flags=re.IGNORECASE,
)


def _clean_asr_token(word: str) -> str:
    return re.sub(r"[^a-zA-Z0-9'\u4e00-\u9fff]+", "", word).lower()


class EmbodiedASRNormalizer:
    """General ASR text normalizer (Traditional->Simplified + spoken zone/object canonicalization)."""

    @classmethod
    def normalize(cls, text: str, source: str = "asr") -> str:
        s = (text or "").strip()
        if not s:
            return ""
        # Convert common Traditional Chinese characters produced by multilingual Whisper
        s = s.translate(_TRAD_TO_SIMP_TABLE)
        # Apply general phonetic/spacing repairs only for ASR/voice sources
        if source in ("asr", "faster_whisper", "earlybird_29m", "hybrid_bilingual", "mic", "voice", "local_asr"):
            for pat, repl in _ASR_PHONETIC_REPAIRS:
                s = pat.sub(repl, s)
        # Collapse extra whitespace between CJK characters introduced by Whisper tokenization
        s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", s)
        s = re.sub(r"([\u4e00-\u9fff])\s+([A-Ca-c]区)", r"\1\2", s)
        s = re.sub(r"\s{2,}", " ", s).strip()
        return s


def build_confidence_gated_partial(update: Dict[str, Any]) -> str:
    """Negation-preserving confidence gate for incremental streaming ASR partials.

    Fixes a subtle full-duplex bug: if a user says "don't stop" and the ASR scores
    "don't" at 0.25 and "stop" at 0.90, naively filtering words by conf>=0.45 would
    drop "don't" and emit bare "stop" -> false E-Stop!

    Rules:
      1. Never drop negation tokens (don't/not/never/without/别/不要/不用) with conf >= 0.12
         when a stop word appears in the next 2 tokens.
      2. Stop keywords require conf >= 0.72 from actually-heard words (never from lookahead
         `guess`), AND if the raw un-dropped partial matches a negated-stop pattern, preserve
         the negation cue explicitly.
      3. Normal heard words require conf >= 0.42; non-stop lookahead guesses require conf >= 0.35.
    """
    words = update.get("words") or []
    raw_text = str(update.get("text") or "").strip()
    if not words and raw_text:
        return EmbodiedASRNormalizer.normalize(raw_text, source="asr")

    norms = [_clean_asr_token(str(item.get("word", ""))) for item in words]
    raw_has_neg_stop = bool(_RAW_NEG_STOP_RE.search(raw_text))

    tokens: List[str] = []
    for idx, item in enumerate(words):
        w = str(item.get("word", "")).strip()
        conf = float(item.get("conf", 0.0))
        norm = norms[idx]
        if not norm:
            continue

        # Look ahead 2 tokens to see if this token negates an upcoming stop keyword
        near_stop = any(
            (norms[j] in _STOP_WORDS_EN or norms[j] in _STOP_WORDS_ZH)
            for j in range(idx + 1, min(len(norms), idx + 3))
        )
        is_neg = (norm in _NEGATION_WORDS_EN) or (norm in _NEGATION_WORDS_ZH)
        is_stop = (norm in _STOP_WORDS_EN) or (norm in _STOP_WORDS_ZH)

        if is_neg and (near_stop or raw_has_neg_stop):
            if conf >= 0.12:
                tokens.append(w)
            continue

        if is_stop:
            # If raw text already proves this stop is negated, only keep if negation was preserved
            if conf >= 0.72:
                if raw_has_neg_stop and not any(_clean_asr_token(t) in (_NEGATION_WORDS_EN | _NEGATION_WORDS_ZH) for t in tokens[-2:]):
                    tokens.append("don't")
                tokens.append(w)
        elif conf >= 0.42:
            tokens.append(w)

    for item in update.get("guess") or []:
        w = str(item.get("word", "")).strip()
        conf = float(item.get("conf", 0.0))
        norm = _clean_asr_token(w)
        if not norm or norm in _STOP_WORDS_EN or norm in _STOP_WORDS_ZH:
            continue
        if conf >= 0.35:
            tokens.append(w)

    joined = " ".join(tokens).strip()
    return EmbodiedASRNormalizer.normalize(joined, source="asr")


# ==============================================================================
# Adaptive Voice Activity Detector with 320 ms Pre-Roll & Double-Talk Guard
# ==============================================================================

@dataclass
class VADEvent:
    kind: str  # "silence" | "speech_start" | "speech_continue" | "speech_end"
    rms: float
    rms_db: float
    noise_floor_db: float
    snr_db: float
    zcr: float
    speaking: bool
    utterance_ms: float = 0.0
    silence_ms: float = 0.0
    reason: str = ""
    audio_samples: Optional[np.ndarray] = None  # includes pre-roll on speech_start!


class AdaptiveVoiceVAD:
    """Server & headless-robot adaptive VAD with 320 ms pre-roll ring buffer.

    Eliminates clipped first syllables (e.g. 'stop' -> 'top'), adapts dynamically to
    ambient noise floors (quiet lab vs noisy fan), applies double-talk hysteresis when
    robot TTS is playing, and endpoints crisp short commands faster than long sentences.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        sensitivity: float = 0.65,
        pre_roll_ms: float = 320.0,
        silence_ms: float = 850.0,
        fast_silence_ms: float = 560.0,
        max_utterance_ms: float = 15000.0,
    ) -> None:
        self.sr = int(sample_rate)
        self.sensitivity = float(np.clip(sensitivity, 0.1, 0.98))
        self.pre_roll_samples = max(160, int(round(self.sr * pre_roll_ms / 1000.0)))
        self.silence_ms = float(silence_ms)
        self.fast_silence_ms = float(fast_silence_ms)
        self.max_utterance_ms = float(max_utterance_ms)
        self.reset()

    def reset(self) -> None:
        self.noise_floor_rms: float = 0.006
        self._pre_roll: Deque[np.ndarray] = deque()
        self._pre_roll_len: int = 0
        self.speaking: bool = False
        self._onset_streak: int = 0
        self._pending_onset_chunks: List[np.ndarray] = []
        self.utterance_ms: float = 0.0
        self.silence_ms_acc: float = 0.0
        self.last_rms: float = 0.0
        self.last_rms_db: float = -60.0
        self.last_noise_db: float = -44.4
        self.last_snr_db: float = 0.0
        self.last_zcr: float = 0.0
        self.utterances_detected: int = 0
        self.double_talk_rejections: int = 0

    def _push_preroll(self, samples: np.ndarray) -> None:
        self._pre_roll.append(samples)
        self._pre_roll_len += len(samples)
        while self._pre_roll_len > self.pre_roll_samples and len(self._pre_roll) > 1:
            old = self._pre_roll.popleft()
            self._pre_roll_len -= len(old)

    def _drain_preroll(self) -> np.ndarray:
        if not self._pre_roll:
            return np.zeros(0, dtype=np.float32)
        merged = np.concatenate(list(self._pre_roll))
        self._pre_roll.clear()
        self._pre_roll_len = 0
        if len(merged) > self.pre_roll_samples:
            merged = merged[-self.pre_roll_samples :]
        return merged

    def process_frame(
        self,
        samples: np.ndarray,
        tts_active: bool = False,
        short_command_hint: bool = False,
    ) -> VADEvent:
        """Process one 16 kHz mono float32 frame (~30–100 ms) and emit a VADEvent."""
        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(x) == 0:
            return VADEvent("silence", 0.0, -60.0, self.last_noise_db, 0.0, 0.0, self.speaking)

        frame_ms = (len(x) / float(self.sr)) * 1000.0
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        # Zero-crossing rate (helps distinguish speech from DC hum or high-freq hiss)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x))))) if len(x) > 1 else 0.0

        # Dynamic noise floor adaptation (tracks background noise ONLY when not speaking)
        if not self.speaking and not tts_active:
            alpha = 0.14 if rms < self.noise_floor_rms else 0.035
            self.noise_floor_rms = float(
                np.clip((1.0 - alpha) * self.noise_floor_rms + alpha * rms, 0.0022, 0.085)
            )

        rms_db = 20.0 * math.log10(max(rms, 1e-5))
        noise_db = 20.0 * math.log10(max(self.noise_floor_rms, 1e-5))
        snr_db = rms_db - noise_db

        # Sensitivity maps to adaptive threshold above noise floor
        onset_mult = max(1.85, 4.30 - 2.55 * self.sensitivity)
        min_floor = max(0.0075, 0.021 - 0.0135 * self.sensitivity)
        onset_thresh = max(min_floor, self.noise_floor_rms * onset_mult)
        release_thresh = max(min_floor * 0.62, self.noise_floor_rms * (onset_mult * 0.62))

        # Double-talk protection while robot TTS is playing: require stronger voice & 2-frame hold
        if tts_active and not self.speaking:
            onset_thresh *= 1.45

        speech_zcr_ok = (0.008 <= zcr <= 0.48) or (rms > onset_thresh * 2.2)
        active_now = (rms >= (release_thresh if self.speaking else onset_thresh)) and speech_zcr_ok

        self.last_rms = rms
        self.last_rms_db = round(rms_db, 1)
        self.last_noise_db = round(noise_db, 1)
        self.last_snr_db = round(snr_db, 1)
        self.last_zcr = round(zcr, 3)

        if not self.speaking:
            req_frames = 2 if (tts_active or frame_ms <= 55.0) else 1
            if active_now:
                self._onset_streak += 1
                self._pending_onset_chunks.append(x)
                if self._onset_streak >= req_frames:
                    # Speech confirmed! Prepend pre-roll ring buffer so first syllable is intact!
                    pre = self._drain_preroll()
                    burst = np.concatenate([pre] + self._pending_onset_chunks) if len(pre) else np.concatenate(self._pending_onset_chunks)
                    self._pending_onset_chunks.clear()
                    self._onset_streak = 0
                    self.speaking = True
                    self.utterance_ms = (len(burst) / float(self.sr)) * 1000.0
                    self.silence_ms_acc = 0.0
                    self.utterances_detected += 1
                    return VADEvent(
                        kind="speech_start",
                        rms=rms,
                        rms_db=self.last_rms_db,
                        noise_floor_db=self.last_noise_db,
                        snr_db=self.last_snr_db,
                        zcr=self.last_zcr,
                        speaking=True,
                        utterance_ms=round(self.utterance_ms, 1),
                        audio_samples=burst,
                    )
                return VADEvent(
                    kind="silence",
                    rms=rms,
                    rms_db=self.last_rms_db,
                    noise_floor_db=self.last_noise_db,
                    snr_db=self.last_snr_db,
                    zcr=self.last_zcr,
                    speaking=False,
                )
            else:
                if self._onset_streak > 0:
                    if tts_active:
                        self.double_talk_rejections += 1
                    for pc in self._pending_onset_chunks:
                        self._push_preroll(pc)
                    self._pending_onset_chunks.clear()
                    self._onset_streak = 0
                self._push_preroll(x)
                return VADEvent(
                    kind="silence",
                    rms=rms,
                    rms_db=self.last_rms_db,
                    noise_floor_db=self.last_noise_db,
                    snr_db=self.last_snr_db,
                    zcr=self.last_zcr,
                    speaking=False,
                )

        # Already inside an active utterance
        self.utterance_ms += frame_ms
        if active_now:
            self.silence_ms_acc = 0.0
        else:
            self.silence_ms_acc += frame_ms

        target_silence = self.fast_silence_ms if short_command_hint else self.silence_ms
        if self.silence_ms_acc >= target_silence:
            dur = self.utterance_ms
            sil = self.silence_ms_acc
            self.speaking = False
            self.utterance_ms = 0.0
            self.silence_ms_acc = 0.0
            return VADEvent(
                kind="speech_end",
                rms=rms,
                rms_db=self.last_rms_db,
                noise_floor_db=self.last_noise_db,
                snr_db=self.last_snr_db,
                zcr=self.last_zcr,
                speaking=False,
                utterance_ms=round(dur, 1),
                silence_ms=round(sil, 1),
                reason="silence_fast" if short_command_hint else "silence_normal",
                audio_samples=x,
            )

        if self.utterance_ms >= self.max_utterance_ms:
            dur = self.utterance_ms
            self.speaking = False
            self.utterance_ms = 0.0
            self.silence_ms_acc = 0.0
            return VADEvent(
                kind="speech_end",
                rms=rms,
                rms_db=self.last_rms_db,
                noise_floor_db=self.last_noise_db,
                snr_db=self.last_snr_db,
                zcr=self.last_zcr,
                speaking=False,
                utterance_ms=round(dur, 1),
                reason="max_duration",
                audio_samples=x,
            )

        return VADEvent(
            kind="speech_continue",
            rms=rms,
            rms_db=self.last_rms_db,
            noise_floor_db=self.last_noise_db,
            snr_db=self.last_snr_db,
            zcr=self.last_zcr,
            speaking=True,
            utterance_ms=round(self.utterance_ms, 1),
            silence_ms=round(self.silence_ms_acc, 1),
            audio_samples=x,
        )

    def telemetry(self) -> Dict[str, Any]:
        return {
            "speaking": self.speaking,
            "rms_db": self.last_rms_db,
            "noise_floor_db": self.last_noise_db,
            "snr_db": self.last_snr_db,
            "zcr": self.last_zcr,
            "utterance_ms": round(self.utterance_ms, 1),
            "utterances_detected": self.utterances_detected,
            "double_talk_rejections": self.double_talk_rejections,
        }


# ==============================================================================
# Semantic Self-Echo Suppressor (Full-Duplex Speaker-to-Mic Feedback Guard)
# ==============================================================================

def _normalize_echo_text(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", s)
    return s


def _char_bigrams(s: str) -> set[str]:
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _word_tokens(text: str) -> set[str]:
    s = re.sub(r"\[[^\]]*\]", " ", (text or "").lower())
    return {t for t in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", s) if t}


class SelfEchoSuppressor:
    """Suppresses ASR transcripts that echo the robot's own active or just-finished TTS."""

    def __init__(self, active_window_s: float = 6.0, tail_window_s: float = 2.0) -> None:
        self.active_window_s = float(active_window_s)
        self.tail_window_s = float(tail_window_s)
        self._records: Deque[Dict[str, Any]] = deque(maxlen=16)
        self.suppressed_count: int = 0

    def reset(self) -> None:
        self._records.clear()
        self.suppressed_count = 0

    def record_tts(self, gen_id: int, spoken_text: str, now: Optional[float] = None) -> None:
        norm = _normalize_echo_text(spoken_text)
        if len(norm) < 2:
            return
        t = time.monotonic() if now is None else float(now)
        self._records.append(
            {
                "gen_id": int(gen_id),
                "ts_start": t,
                "ts_end": None,
                "norm": norm,
                "bigrams": _char_bigrams(norm),
                "tokens": _word_tokens(spoken_text),
            }
        )

    def mark_finished(self, gen_id: Optional[int] = None, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else float(now)
        for rec in self._records:
            if rec["ts_end"] is None and (gen_id is None or rec["gen_id"] <= int(gen_id)):
                rec["ts_end"] = t

    def check_echo(
        self,
        incoming_text: str,
        tts_speaking: bool = False,
        source: str = "voice",
        now: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Return `(is_echo, overlap_score)`. Only applies to acoustic/voice sources."""
        # Typed UI/button/API inputs are never acoustic echoes
        if source in ("text", "ui", "button", "api", "bench", "test", "demo"):
            return False, 0.0
        norm_in = _normalize_echo_text(incoming_text)
        if len(norm_in) < 2:
            return False, 0.0

        t = time.monotonic() if now is None else float(now)
        in_bg = _char_bigrams(norm_in)
        in_tok = _word_tokens(incoming_text)
        best_score = 0.0

        for rec in reversed(self._records):
            age_start = t - rec["ts_start"]
            if rec["ts_end"] is None:
                if age_start > self.active_window_s:
                    continue
            else:
                if (t - rec["ts_end"]) > self.tail_window_s:
                    continue

            ref_norm = rec["norm"]
            # Exact substring match of >= 4 chars inside robot's own active/recent sentence
            if len(norm_in) >= 4 and norm_in in ref_norm:
                score = 1.0
            else:
                bg_ov = len(in_bg & rec["bigrams"]) / float(max(1, len(in_bg)))
                tok_ov = len(in_tok & rec["tokens"]) / float(max(1, len(in_tok)))
                score = 0.65 * bg_ov + 0.35 * tok_ov

            if score > best_score:
                best_score = score

        thresh = 0.64 if tts_speaking else 0.76
        if best_score >= thresh and len(norm_in) >= 3:
            self.suppressed_count += 1
            return True, round(best_score, 3)
        return False, round(best_score, 3)


# ==============================================================================
# Spoken-Style TTS Output Normalizer, Streaming Clause Chunker & Arbiter
# ==============================================================================

PRIORITY_RANK = {
    "critical": 3,
    "high": 2,
    "normal": 1,
    "ambient": 0,
}


def detect_speech_lang(text: str) -> str:
    """Detect whether spoken output should use Mandarin Chinese (zh-CN) or English (en-US)."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if cjk >= 2 or (cjk >= 1 and cjk >= latin):
        return "zh-CN"
    return "en-US"


def normalize_text_for_speech(text: str) -> str:
    """Convert rich UI/telemetry strings into crisp, natural spoken text."""
    s = (text or "").strip()
    if not s:
        return ""
    # Strip bracketed UI metadata prefixes & emoji badges
    s = re.sub(r"^\s*\[[^\]]{1,24}\]\s*", "", s)
    s = re.sub(r"[⚡✓⚠⛔🎯🚀🦆🐕🖐🪜🔬🪨🏭🏠🌿🌍🦾🔍❓🕒🚫▶↺]", "", s)
    s = s.replace("「", "").replace("」", "").replace("**", "").replace("`", "")

    lang = detect_speech_lang(s)
    if lang == "zh-CN":
        s = re.sub(r"Roll\s*=\s*(-?\d+(?:\.\d+)?)°?", r"横滚 \1 度", s, flags=re.IGNORECASE)
        s = re.sub(r"Pitch\s*=\s*(-?\d+(?:\.\d+)?)°?", r"俯仰 \1 度", s, flags=re.IGNORECASE)
        s = re.sub(r"Yaw\s*=\s*(-?\d+(?:\.\d+)?)°?", r"偏航 \1 度", s, flags=re.IGNORECASE)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*m/s\b", r"\1 米每秒", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*cm\b", r"\1 厘米", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*mm\b", r"\1 毫米", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*m\b", r"\1 米", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*N\b", r"\1 牛顿", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*V\b", r"\1 伏", s)
        s = s.replace("->", "到").replace("→", "到")
        s = re.sub(r"\s*/\s*", "，", s)
    else:
        s = re.sub(r"Roll\s*=\s*(-?\d+(?:\.\d+)?)°?", r"roll \1 degrees", s, flags=re.IGNORECASE)
        s = re.sub(r"Pitch\s*=\s*(-?\d+(?:\.\d+)?)°?", r"pitch \1 degrees", s, flags=re.IGNORECASE)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*m/s\b", r"\1 meters per second", s)
        s = s.replace("->", " to ").replace("→", " to ")

    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def split_streaming_speech_chunks(spoken_text: str, first_chunk_max: int = 26, max_chunk_chars: int = 44) -> List[str]:
    """Split spoken reply into low-TTFA streaming chunks (short first clause, natural pauses)."""
    s = (spoken_text or "").strip()
    if not s:
        return []
    if len(s) <= first_chunk_max:
        return [s]

    # Split primarily on sentence terminators while keeping punctuation attached
    raw_sents = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", s) if p.strip()]
    clauses: List[str] = []
    for sent in raw_sents:
        limit = first_chunk_max if not clauses else max_chunk_chars
        if len(sent) <= limit:
            clauses.append(sent)
            continue
        # Sub-split long sentences on commas / pauses
        sub_parts = [p.strip() for p in re.split(r"(?<=[，,])", sent) if p.strip()]
        buf = ""
        for sp in sub_parts:
            cur_lim = first_chunk_max if not clauses else max_chunk_chars
            if buf and len(buf) + len(sp) > cur_lim:
                clauses.append(buf.strip())
                buf = sp
            else:
                buf = (buf + " " + sp).strip() if (buf and buf[-1].isascii() and sp[0].isascii()) else (buf + sp)
        if buf.strip():
            clauses.append(buf.strip())

    # Merge tiny trailing fragments (< 5 chars) into previous chunk for smooth prosody
    merged: List[str] = []
    for c in clauses:
        if merged and len(c) < 5:
            merged[-1] = merged[-1] + c
        else:
            merged.append(c)
    return merged


class SpeechOutputPlanner:
    """Formats, chunks, and prioritizes full-duplex streaming TTS output."""

    @classmethod
    def plan_utterance(
        cls,
        raw_text: str,
        gen_id: int,
        tag: str = "RUA",
        priority: str = "normal",
        speak: bool = True,
        rate: float = 1.12,
    ) -> List[Dict[str, Any]]:
        spoken = normalize_text_for_speech(raw_text)
        if not spoken:
            return []
        lang = detect_speech_lang(spoken)
        chunks = split_streaming_speech_chunks(spoken)
        pr = priority if priority in PRIORITY_RANK else "normal"
        pr_rank = PRIORITY_RANK[pr]
        out: List[Dict[str, Any]] = []
        total = len(chunks)
        for idx, chunk in enumerate(chunks):
            out.append(
                {
                    "gen_id": int(gen_id),
                    "chunk_idx": idx,
                    "chunk_count": total,
                    "is_final": idx == total - 1,
                    "text": chunk,
                    "raw_text": raw_text if idx == 0 else "",
                    "lang": lang,
                    "tag": tag,
                    "priority": pr,
                    "priority_rank": pr_rank,
                    "interruptible": pr != "critical",
                    "rate": round(float(rate), 2),
                    "speak": bool(speak),
                }
            )
        return out


# ==============================================================================
# Offline Local TTS Audio Synthesizer (16 kHz Mono WAV via macOS `say` + Cache)
# ==============================================================================

class LocalTTSSynthesizer:
    """Zero-network local 16 kHz PCM16 WAV synthesizer for real robot audio & acoustic tests."""

    def __init__(self, max_cache: int = 64) -> None:
        self._say_bin = shutil.which("say")
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, Tuple[bytes, float]]" = OrderedDict()
        self._max_cache = int(max_cache)
        self._zh_voice = "Tingting"
        self._en_voice = "Samantha"
        self.available: bool = bool(self._say_bin)
        self.synth_count: int = 0
        self.cache_hits: int = 0
        self.last_synth_ms: float = 0.0

    def _select_voice(self, lang: str) -> str:
        return self._zh_voice if (lang or "").lower().startswith("zh") else self._en_voice

    def get_cached_wav_b64(
        self,
        text: str,
        lang: Optional[str] = None,
        rate: float = 1.12,
        voice: Optional[str] = None,
        pad_ms: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Non-blocking <0.05 ms LRU cache lookup for zero-stall inline WS audio delivery."""
        spoken = normalize_text_for_speech(text)
        if not spoken:
            return None
        resolved_lang = lang or detect_speech_lang(spoken)
        resolved_voice = voice or self._select_voice(resolved_lang)
        wpm = int(np.clip(round(185 * float(rate)), 120, 290))
        cache_key = hashlib.sha1(f"{resolved_voice}|{wpm}|{pad_ms}|{spoken}".encode("utf-8")).hexdigest()
        with self._lock:
            hit = self._cache.get(cache_key)
            if hit is None:
                return None
            self._cache.move_to_end(cache_key)
            self.cache_hits += 1
            wav_bytes, dur_s = hit
        return {
            "audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "sample_rate": 16000,
            "duration_s": dur_s,
            "synth_ms": 0.01,
            "tts_engine": "macos_say_16k",
            "cached": True,
        }

    def synthesize_wav(
        self,
        text: str,
        lang: Optional[str] = None,
        rate: float = 1.12,
        voice: Optional[str] = None,
        pad_ms: int = 0,
    ) -> Dict[str, Any]:
        """Synthesize spoken text into 16 kHz mono Int16 WAV bytes with LRU caching."""
        spoken = normalize_text_for_speech(text)
        if not spoken:
            return {"ok": False, "error": "Empty text", "wav_bytes": b"", "fallback": "browser_speech_synthesis"}
        resolved_lang = lang or detect_speech_lang(spoken)
        resolved_voice = voice or self._select_voice(resolved_lang)
        wpm = int(np.clip(round(185 * float(rate)), 120, 290))

        cache_key = hashlib.sha1(f"{resolved_voice}|{wpm}|{pad_ms}|{spoken}".encode("utf-8")).hexdigest()
        t0 = time.perf_counter()
        with self._lock:
            if cache_key in self._cache:
                wav_bytes, dur_s = self._cache[cache_key]
                self._cache.move_to_end(cache_key)
                self.cache_hits += 1
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self.last_synth_ms = ms
                return {
                    "ok": True,
                    "engine": "macos_say_16k",
                    "voice": resolved_voice,
                    "lang": resolved_lang,
                    "text": spoken,
                    "cached": True,
                    "duration_s": dur_s,
                    "synth_ms": ms,
                    "sample_rate": 16000,
                    "wav_bytes": wav_bytes,
                }

        if not self._say_bin:
            return {
                "ok": False,
                "engine": "none",
                "error": "Local TTS binary not available",
                "fallback": "browser_speech_synthesis",
                "wav_bytes": b"",
            }

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            cmd = [
                self._say_bin,
                "-v",
                resolved_voice,
                "-r",
                str(wpm),
                "--data-format=LEI16@16000",
                "-o",
                tmp_path,
                spoken,
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=25.0, check=False)
            if proc.returncode != 0 or not os.path.isfile(tmp_path):
                return {
                    "ok": False,
                    "engine": "macos_say_16k",
                    "error": (proc.stderr.decode("utf-8", errors="replace") or f"rc={proc.returncode}")[:160],
                    "fallback": "browser_speech_synthesis",
                    "wav_bytes": b"",
                }

            raw_wav = open(tmp_path, "rb").read()
            # Validate non-empty PCM frames (guards against sandboxed zero-frame WAV output!)
            with wave.open(io.BytesIO(raw_wav), "rb") as wf:
                n_frames = wf.getnframes()
                sr = wf.getframerate()
                ch = wf.getnchannels()
                pcm = wf.readframes(n_frames)
            if n_frames < 320 or not pcm:
                return {
                    "ok": False,
                    "engine": "macos_say_16k",
                    "error": "Synthesizer returned zero audio frames (sandboxed or audio daemon unavailable)",
                    "fallback": "browser_speech_synthesis",
                    "wav_bytes": b"",
                }

            arr = np.frombuffer(pcm, dtype="<i2")
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1).astype("<i2")
            if pad_ms > 0:
                pad_n = int(round(sr * pad_ms / 1000.0))
                z = np.zeros(pad_n, dtype="<i2")
                arr = np.concatenate([z, arr, z])

            # Rewrite clean canonical 16 kHz mono WAV
            out_buf = io.BytesIO()
            with wave.open(out_buf, "wb") as owf:
                owf.setnchannels(1)
                owf.setsampwidth(2)
                owf.setframerate(sr)
                owf.writeframes(arr.tobytes())
            wav_bytes = out_buf.getvalue()
            dur_s = round(len(arr) / float(max(1, sr)), 3)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)

            with self._lock:
                self._cache[cache_key] = (wav_bytes, dur_s)
                if len(self._cache) > self._max_cache:
                    self._cache.popitem(last=False)
                self.synth_count += 1
                self.last_synth_ms = ms

            return {
                "ok": True,
                "engine": "macos_say_16k",
                "voice": resolved_voice,
                "lang": resolved_lang,
                "text": spoken,
                "cached": False,
                "duration_s": dur_s,
                "synth_ms": ms,
                "sample_rate": sr,
                "wav_bytes": wav_bytes,
            }
        except Exception as exc:
            return {
                "ok": False,
                "engine": "macos_say_16k",
                "error": str(exc)[:160],
                "fallback": "browser_speech_synthesis",
                "wav_bytes": b"",
            }
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def synthesize_wav_b64(
        self,
        text: str,
        lang: Optional[str] = None,
        rate: float = 1.12,
        voice: Optional[str] = None,
        pad_ms: int = 0,
    ) -> Dict[str, Any]:
        res = self.synthesize_wav(text, lang=lang, rate=rate, voice=voice, pad_ms=pad_ms)
        wb = res.pop("wav_bytes", b"")
        if res.get("ok") and wb:
            res["audio_wav_b64"] = base64.b64encode(wb).decode("ascii")
            res["bytes"] = len(wb)
        return res

    def snapshot(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "engine": "macos_say_16k" if self.available else "browser_speech_synthesis",
            "zh_voice": self._zh_voice,
            "en_voice": self._en_voice,
            "synth_count": self.synth_count,
            "cache_hits": self.cache_hits,
            "cache_size": len(self._cache),
            "last_synth_ms": self.last_synth_ms,
        }
