/**
 * Kinesis Frontend Controller (ES Module):
 * - Photoreal WebGL2 Franka Emika Panda 7-DOF + Sim2Real Dual-View (Exo ZED 2i + Wrist D435i)
 * - Bidirectional WebSocket telemetry (25Hz)
 * - Omni Full-Duplex Browser Voice (Web Speech API streaming ASR + interruptible Web Speech TTS)
 * - Live JEPA 2D Latent Manifold & Surprise Waveform charts
 * - Dual-Loop Fast/Slow trace, Embodied Memory Ledger, and /v1/config Hot-Swap Modal
 */

import { PhotorealEmbodiedRenderer } from '/renderer3d.js';
import { BenchmarkLabController } from '/benchmark_lab.js';

const $ = (id) => document.getElementById(id);

let ws = null;
let latestState = null;
let currentConfig = null;
let lastDialogueSig = '';
let lastTraceSig = '';
let lastMemorySig = '';
let lastModelsSig = '';
let obstacleActive = false;
let visionStreamTimer = null;
const webcamStreams = { exo: null, wrist: null };
const webcamVideos = { exo: null, wrist: null };
const cvPollTimers = { exo: null, wrist: null };

// Voice / Local Streaming ASR state (Hybrid Bilingual / Earlybird-29M / Faster-Whisper / Web Speech)
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let micRunning = false;
let localMicCtx = null;
let localMicStream = null;
let localMicSource = null;
let localMicProcessor = null;
let localMicGain = null;
let localMicEngine = 'hybrid_bilingual';
let localMicUtteranceOpen = false;
let localMicSpeechHeard = false;
let localMicSilenceMs = 0;
let localMicUtteranceMs = 0;
let localMicOnsetStreak = 0;
let localMicNoiseFloor = 0.008;
let localMicPreRoll = [];
let localMicPreRollSamples = 0;
let localMicPcmQueue = [];
let localMicPcmSamples = 0;
let localMicLastPartialText = '';
let pendingAsrUploadEngine = 'earlybird_29m';

// Full-Duplex Interruptible TTS Playback Engine (WebAudio + gen_id-guarded SpeechSynthesis fallback)
let activeTtsGenId = 0;
let ttsPlayingActive = false;
let ttsPlaybackQueue = [];
let ttsAudioCtx = null;
let ttsActiveSource = null;
let ttsActiveGain = null;

function sendWS(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

const benchLab = new BenchmarkLabController(sendWS);

// Initialize Photoreal WebGL2 PBR Franka Panda + Sim2Real Dual-View Renderer
const renderer = new PhotorealEmbodiedRenderer(
  $('canvas-3d'),
  $('canvas-exo'),
  $('canvas-wrist'),
  (objId, x, y) => {
    sendWS({ type: 'disturbance', kind: 'move_object', payload: { obj_id: objId, x, y } });
  }
);
window.__kinesisRenderer = renderer;

function renderLoop() {
  renderer.render();
  requestAnimationFrame(renderLoop);
}
requestAnimationFrame(renderLoop);

// ------------------------------------------------------------------
// WebSocket Connection & Real-Time Frame Dispatch
// ------------------------------------------------------------------
function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws`);

  ws.onopen = () => {
    $('pill-conn').textContent = 'WS LIVE';
    $('pill-conn').className = 'pill pill-ok';
  };

  ws.onclose = () => {
    $('pill-conn').textContent = 'WS 重连中...';
    $('pill-conn').className = 'pill pill-warn';
    setTimeout(connectWS, 1200);
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type && msg.type.startsWith('bench_')) {
      benchLab.handleWSMessage(msg);
      return;
    }
    if (msg.type === 'hello') {
      currentConfig = msg.config;
      populateConfigForm(currentConfig);
      renderSkills(msg.skills || []);
      return;
    }
    if (msg.type === 'config') {
      currentConfig = msg.config;
      populateConfigForm(currentConfig);
      $('cfg-save-msg').textContent = '✓ 已实时热更新（无需重启）';
      return;
    }
    if (msg.type === 'state') {
      latestState = msg;
      renderer.setState(msg);
      if (msg.models) renderer.setRealVisionOutputs(msg.models);
      handleAudioOut(msg.audio_out);
      updateHUD(msg);
      drawJEPACharts(msg.jepa);
    }
    if (msg.type === 'tts_cancel') {
      cancelAllTTSOutput(Number(msg.cancel_gen_id || 0));
      return;
    }
    if (msg.type === 'tts_audio_chunk') {
      handleAudioOut({ tts_items: [msg] });
      return;
    }
    if (msg.type === 'asr_stream_update') {
      localMicLastPartialText = msg.final ? '' : String(msg.text || '');
      renderEarlybirdStrip(msg);
      return;
    }
    if (msg.type === 'asr_stream_status') {
      if (msg.error) {
        const strip = $('earlybird-live-strip');
        if (strip) {
          strip.classList.remove('hidden');
          $('eb-engine-badge').textContent = `⚠ ${msg.engine}`;
          $('eb-tokens').innerHTML = `<span class="eb-word conf-mid">${escapeHtml(msg.error)}</span>`;
        }
      }
      return;
    }
    if (msg.type === 'grounding_result') {
      const r = msg.result || {};
      if (r.ok) {
        const summary = (r.detections || []).slice(0, 5).map((d) => `${d.label}(${Math.round(d.score * 100)}%)`).join(', ') || '未检测到匹配目标';
        $('gd-result-line').textContent = `✓ Grounding-DINO (${r.inference_ms}ms): ${summary}`;
      } else {
        $('gd-result-line').textContent = `⚠ ${r.error || '检测未就绪'}`;
      }
    }
    if (msg.type === 'hardware_event') {
      const r = msg.result || {};
      if (msg.channel === 'dexhand') {
        if ($('dexhand-hw-status')) {
          $('dexhand-hw-status').textContent = r.ok
            ? `✓ 灵巧手就绪: ${r.mode || r.gesture || 'OK'} ${r.driver?.last_rtt_ms ? `(${r.driver.last_rtt_ms}ms)` : ''}`
            : `⚠ 灵巧手: ${r.error || '操作失败'}`;
        }
      } else if (msg.channel === 'desktop_robot') {
        if ($('desktop-hw-status')) {
          $('desktop-hw-status').textContent = r.ok
            ? `✓ ${r.note || r.mode || '桌面机器人指令已下发'} ${r.driver?.last_rtt_ms ? `(${r.driver.last_rtt_ms}ms)` : ''}`
            : `⚠ 桌面机器人: ${r.error || '连接失败'}`;
        }
      } else if (r.mode || r.driver) {
        $('robot-hw-status').textContent = r.ok
          ? `✓ 已连接真机驱动: ${r.mode} (${r.driver?.last_rtt_ms ?? 0} ms)`
          : `⚠ ${r.error || '连接失败'}`;
      } else if (r.slot) {
        $('cam-hw-status').textContent = `摄像头状态: ${r.slot.mode} (${r.slot.status})`;
      }
    }
  };
}

// ------------------------------------------------------------------
// Full-Duplex Interruptible TTS Output (WebAudio clickless <15ms cancel + gen_id guard)
// ------------------------------------------------------------------
function base64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function cancelAllTTSOutput(cancelGenId = 0) {
  if (cancelGenId > activeTtsGenId) activeTtsGenId = cancelGenId;
  else activeTtsGenId += 1;
  ttsPlaybackQueue = [];
  ttsPlayingActive = false;

  if (ttsActiveSource) {
    try {
      if (ttsActiveGain && ttsAudioCtx) {
        const now = ttsAudioCtx.currentTime;
        ttsActiveGain.gain.cancelScheduledValues(now);
        ttsActiveGain.gain.setValueAtTime(ttsActiveGain.gain.value, now);
        ttsActiveGain.gain.linearRampToValueAtTime(0.0001, now + 0.012);
        ttsActiveSource.stop(now + 0.015);
      } else {
        ttsActiveSource.stop();
      }
    } catch (_) {}
    ttsActiveSource = null;
    ttsActiveGain = null;
  }
  if ('speechSynthesis' in window) {
    try { window.speechSynthesis.cancel(); } catch (_) {}
  }
}

async function pumpTTSQueue() {
  if (ttsPlayingActive || ttsPlaybackQueue.length === 0) return;
  const item = ttsPlaybackQueue.shift();
  if (!item || !item.speak || !item.text) {
    pumpTTSQueue();
    return;
  }
  const genId = Number(item.gen_id || 0);
  if (genId > 0 && genId < activeTtsGenId) {
    pumpTTSQueue();
    return;
  }
  if (genId > activeTtsGenId) activeTtsGenId = genId;
  ttsPlayingActive = true;
  sendWS({ type: 'tts_started', gen_id: genId, chunk_idx: item.chunk_idx || 0 });

  const finishChunk = () => {
    ttsActiveSource = null;
    ttsActiveGain = null;
    ttsPlayingActive = false;
    // Ignore stale callbacks after a newer barge-in cancellation
    if (genId > 0 && genId < activeTtsGenId) return;
    if (ttsPlaybackQueue.length > 0) {
      pumpTTSQueue();
    } else if (item.is_final !== false) {
      sendWS({ type: 'tts_finished', gen_id: genId, chunk_idx: item.chunk_idx || 0 });
    }
  };

  // Path 1: High-fidelity local 16kHz WAV streaming via WebAudio (clickless 12ms fade-out cancel!)
  if (item.audio_wav_b64 && (window.AudioContext || window.webkitAudioContext)) {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!ttsAudioCtx) ttsAudioCtx = new AudioCtx();
      if (ttsAudioCtx.state === 'suspended') await ttsAudioCtx.resume();
      const buf = await ttsAudioCtx.decodeAudioData(base64ToArrayBuffer(item.audio_wav_b64));
      if (genId > 0 && genId < activeTtsGenId) {
        ttsPlayingActive = false;
        return;
      }
      const src = ttsAudioCtx.createBufferSource();
      const gain = ttsAudioCtx.createGain();
      src.buffer = buf;
      gain.gain.value = 1.0;
      src.connect(gain);
      gain.connect(ttsAudioCtx.destination);
      ttsActiveSource = src;
      ttsActiveGain = gain;
      src.onended = finishChunk;
      src.start(0);
      return;
    } catch (_) {
      // Fall through cleanly to browser SpeechSynthesis
    }
  }

  // Path 2: Browser Web Speech API fallback (auto ZH/EN lang + gen_id guard)
  if (!('speechSynthesis' in window)) {
    finishChunk();
    return;
  }
  const utter = new SpeechSynthesisUtterance(item.text);
  utter.lang = item.lang || 'zh-CN';
  utter.rate = Number(item.rate || 1.12);
  utter.onend = finishChunk;
  utter.onerror = finishChunk;
  window.speechSynthesis.speak(utter);
}

function handleAudioOut(audioOut) {
  if (!audioOut) return;
  if (audioOut.cancel_tts) {
    cancelAllTTSOutput(Number(audioOut.cancel_gen_id || 0));
  }
  const items = audioOut.tts_items || [];
  for (const item of items) {
    if (!item.speak || !item.text) continue;
    const pr = String(item.priority || 'normal');
    if (pr === 'critical' || pr === 'high') {
      cancelAllTTSOutput(Math.max(0, Number(item.gen_id || 1) - 1));
    }
    ttsPlaybackQueue.push(item);
  }
  if (ttsPlaybackQueue.length > 0 && !ttsPlayingActive) {
    pumpTTSQueue();
  }
}

// ------------------------------------------------------------------
// Real Full-Duplex Microphone: Hybrid Bilingual / Earlybird-29M / Faster-Whisper / Web Speech
// ------------------------------------------------------------------
function getSelectedAsrEngine() {
  return $('sel-asr-engine')?.value || 'hybrid_bilingual';
}

function renderEarlybirdStrip(upd) {
  const strip = $('earlybird-live-strip');
  if (!strip) return;
  const eng = upd.engine || 'earlybird_29m';
  const badge = $('eb-engine-badge');
  const tokEl = $('eb-tokens');
  const trigEl = $('eb-trigger-badge');

  const hasContent = Boolean((upd.text && upd.text.trim()) || (upd.guess && upd.guess.length) || upd.error);
  if (!hasContent && !micRunning) {
    strip.classList.add('hidden');
    return;
  }
  strip.classList.remove('hidden');

  const engLabel = eng.includes('hybrid')
    ? `🔀 ${eng}`
    : eng === 'earlybird_29m'
      ? '⚡ Earlybird-29M'
      : '🎙 Faster-Whisper';
  const stepMs = Number(upd.step_ms || 0).toFixed(1);
  const audioS = Number(upd.audio_s || 0).toFixed(2);
  badge.textContent = upd.final
    ? `${engLabel} · FINAL (${stepMs}ms · ${audioS}s)`
    : `${engLabel} · ${stepMs}ms/80ms · ${audioS}s`;

  if (upd.error) {
    tokEl.innerHTML = `<span class="eb-word conf-mid">${escapeHtml(upd.error)}</span>`;
  } else if (Array.isArray(upd.words) && upd.words.length > 0) {
    const wordHtml = upd.words
      .map((item) => {
        const p = Number(item.conf || 0);
        const cls = p >= 0.78 ? 'conf-hi' : p >= 0.48 ? 'conf-mid' : 'conf-lo';
        return `<span class="eb-word ${cls}">${escapeHtml(item.word)}<sub class="eb-conf">${Math.round(p * 100)}%</sub></span>`;
      })
      .join(' ');
    const guessHtml = (upd.guess || [])
      .map((g) => `<span class="eb-guess" title="Earlybird 预测下一词 (${Math.round((g.conf || 0) * 100)}%)">${escapeHtml(g.word)}</span>`)
      .join(' ');
    tokEl.innerHTML = wordHtml + (guessHtml ? ` <span class="mono-dim">→</span> ${guessHtml}` : '');
  } else if (upd.text) {
    tokEl.innerHTML = `<span class="eb-word conf-hi">${escapeHtml(upd.text)}</span>`;
  } else {
    tokEl.innerHTML = `<span class="mono-dim">正在实时监听 16 kHz PCM 音频流...</span>`;
  }

  if (upd.trigger) {
    trigEl.classList.remove('hidden');
    const isStop = String(upd.trigger).includes('STOP');
    trigEl.className = isStop ? 'eb-trig stop' : 'eb-trig';
    trigEl.textContent = isStop ? `⛔ ${upd.trigger}` : `⚡ ${upd.trigger}`;
  } else if (upd.final && upd.omni && upd.omni.intent) {
    trigEl.classList.remove('hidden');
    trigEl.className = 'eb-trig';
    trigEl.textContent = `✓ ${upd.omni.intent}`;
  } else {
    trigEl.classList.add('hidden');
  }
}

function downsampleToInt16(floatSamples, inRate, outRate = 16000) {
  if (!floatSamples || floatSamples.length === 0) return new Int16Array(0);
  if (inRate === outRate) {
    const out = new Int16Array(floatSamples.length);
    for (let i = 0; i < floatSamples.length; i++) {
      const s = Math.max(-1, Math.min(1, floatSamples[i]));
      out[i] = s < 0 ? s * 32768 : s * 32767;
    }
    return out;
  }
  const ratio = inRate / outRate;
  const newLen = Math.max(1, Math.floor(floatSamples.length / ratio));
  const out = new Int16Array(newLen);
  let offset = 0;
  for (let i = 0; i < newLen; i++) {
    const nextOffset = Math.min(floatSamples.length, Math.round((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = offset; j < nextOffset; j++) {
      sum += floatSamples[j];
      count++;
    }
    const s = Math.max(-1, Math.min(1, count > 0 ? sum / count : floatSamples[Math.min(offset, floatSamples.length - 1)]));
    out[i] = s < 0 ? s * 32768 : s * 32767;
    offset = nextOffset;
  }
  return out;
}

function int16ToBase64(int16Arr) {
  const bytes = new Uint8Array(int16Arr.buffer, int16Arr.byteOffset, int16Arr.byteLength);
  let bin = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

function pushPreRollPcm(pcm16) {
  if (!pcm16 || pcm16.length === 0) return;
  localMicPreRoll.push(pcm16);
  localMicPreRollSamples += pcm16.length;
  // Keep rolling 320 ms (5120 samples @ 16kHz) so first syllables are never clipped!
  while (localMicPreRollSamples > 5120 && localMicPreRoll.length > 1) {
    const old = localMicPreRoll.shift();
    localMicPreRollSamples -= old.length;
  }
}

function flushLocalPcmQueue(force = false, vadMeta = null) {
  // Send in ~1600-sample (100 ms) chunks so Earlybird emits smooth 80 ms streaming updates
  if (!force && localMicPcmSamples < 1280) return;
  if (localMicPcmSamples === 0) return;
  const merged = new Int16Array(localMicPcmSamples);
  let pos = 0;
  for (const chunk of localMicPcmQueue) {
    merged.set(chunk, pos);
    pos += chunk.length;
  }
  localMicPcmQueue = [];
  localMicPcmSamples = 0;
  const payload = {
    type: 'asr_stream_chunk',
    pcm16_b64: int16ToBase64(merged),
    sample_rate: 16000,
  };
  if (vadMeta) {
    payload.rms_db = vadMeta.rms_db;
    payload.noise_floor_db = vadMeta.noise_floor_db;
    payload.snr_db = vadMeta.snr_db;
  }
  sendWS(payload);
}

function stopLocalPcmMic(dispatchPending = true) {
  if (localMicUtteranceOpen) {
    flushLocalPcmQueue(true);
    sendWS({ type: 'asr_stream_end', dispatch: dispatchPending && localMicSpeechHeard });
    localMicUtteranceOpen = false;
  }
  localMicSpeechHeard = false;
  localMicSilenceMs = 0;
  localMicUtteranceMs = 0;
  localMicOnsetStreak = 0;
  localMicPreRoll = [];
  localMicPreRollSamples = 0;
  localMicPcmQueue = [];
  localMicPcmSamples = 0;
  localMicLastPartialText = '';

  try { if (localMicProcessor) localMicProcessor.disconnect(); } catch (_) {}
  try { if (localMicSource) localMicSource.disconnect(); } catch (_) {}
  try { if (localMicGain) localMicGain.disconnect(); } catch (_) {}
  try { if (localMicCtx) localMicCtx.close(); } catch (_) {}
  if (localMicStream) {
    localMicStream.getTracks().forEach((t) => t.stop());
  }
  localMicProcessor = null;
  localMicSource = null;
  localMicGain = null;
  localMicCtx = null;
  localMicStream = null;
}

async function startLocalPcmMic(engine) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert('当前浏览器不支持麦克风音频采集（getUserMedia）。请使用 localhost 或 HTTPS 访问，或使用下方音频文件测试。');
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    if (ctx.state === 'suspended') await ctx.resume();
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(2048, 1, 1);
    const silentGain = ctx.createGain();
    silentGain.gain.value = 0.0;

    localMicEngine = engine;
    localMicStream = stream;
    localMicCtx = ctx;
    localMicSource = source;
    localMicProcessor = processor;
    localMicGain = silentGain;
    localMicUtteranceOpen = false;
    localMicSpeechHeard = false;
    localMicSilenceMs = 0;
    localMicUtteranceMs = 0;
    localMicOnsetStreak = 0;
    localMicNoiseFloor = 0.008;
    localMicPreRoll = [];
    localMicPreRollSamples = 0;
    localMicPcmQueue = [];
    localMicPcmSamples = 0;
    localMicLastPartialText = '';
    micRunning = true;

    $('btn-mic').classList.add('listening');
    $('mic-label').textContent = engine === 'hybrid_bilingual'
      ? '混合流式聆听中...'
      : engine === 'earlybird_29m'
        ? 'Earlybird 聆听中...'
        : 'Whisper 聆听中...';
    sendWS({ type: 'mic_state', active: true });
    renderEarlybirdStrip({ engine, text: '', words: [], guess: [], step_ms: 0, audio_s: 0, final: false });

    const chunkMs = (2048 / ctx.sampleRate) * 1000.0;
    processor.onaudioprocess = (ev) => {
      if (!micRunning) return;
      const input = ev.inputBuffer.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
      const rms = Math.sqrt(sumSq / input.length);
      const pcm16 = downsampleToInt16(input, ctx.sampleRate, 16000);

      // Adaptive noise-floor tracking (updates only during non-speech, non-TTS intervals)
      if (!localMicUtteranceOpen && !ttsPlayingActive) {
        const alpha = rms < localMicNoiseFloor ? 0.14 : 0.035;
        localMicNoiseFloor = Math.max(0.003, Math.min(0.075, (1 - alpha) * localMicNoiseFloor + alpha * rms));
      }

      const sens = Number(currentConfig?.omni?.vad_sensitivity ?? 0.65);
      const onsetMult = Math.max(1.85, 4.30 - 2.55 * sens);
      const minFloor = Math.max(0.008, 0.021 - 0.013 * sens);
      let onsetThresh = Math.max(minFloor, localMicNoiseFloor * onsetMult);
      const releaseThresh = Math.max(minFloor * 0.62, localMicNoiseFloor * (onsetMult * 0.62));
      // Double-talk guard: require stronger voice & 2 consecutive frames while robot TTS is playing
      if (ttsPlayingActive && !localMicUtteranceOpen) {
        onsetThresh *= 1.45;
      }

      const rmsDb = Math.round(20 * Math.log10(Math.max(rms, 1e-5)) * 10) / 10;
      const noiseDb = Math.round(20 * Math.log10(Math.max(localMicNoiseFloor, 1e-5)) * 10) / 10;
      const snrDb = Math.round((rmsDb - noiseDb) * 10) / 10;
      const vadMeta = { rms_db: rmsDb, noise_floor_db: noiseDb, snr_db: snrDb };

      const speechActive = rms >= (localMicUtteranceOpen ? releaseThresh : onsetThresh);
      if (speechActive) {
        if (!localMicUtteranceOpen) {
          localMicOnsetStreak += 1;
          pushPreRollPcm(pcm16);
          const needFrames = ttsPlayingActive ? 2 : 1;
          if (localMicOnsetStreak >= needFrames) {
            cancelAllTTSOutput(0);
            localMicUtteranceOpen = true;
            localMicSpeechHeard = true;
            localMicSilenceMs = 0;
            localMicUtteranceMs = 0;
            localMicOnsetStreak = 0;
            sendWS({ type: 'asr_stream_start', engine: localMicEngine, sample_rate: 16000, guess: 2 });
            // Prepend 320 ms pre-roll ring buffer so first syllables are never clipped!
            for (const pre of localMicPreRoll) {
              localMicPcmQueue.push(pre);
              localMicPcmSamples += pre.length;
            }
            localMicPreRoll = [];
            localMicPreRollSamples = 0;
            flushLocalPcmQueue(false, vadMeta);
          }
          return;
        }
        localMicSpeechHeard = true;
        localMicSilenceMs = 0;
      } else if (localMicUtteranceOpen) {
        localMicSilenceMs += chunkMs;
      } else {
        localMicOnsetStreak = 0;
        pushPreRollPcm(pcm16);
      }

      if (localMicUtteranceOpen) {
        localMicUtteranceMs += chunkMs;
        if (pcm16.length > 0) {
          localMicPcmQueue.push(pcm16);
          localMicPcmSamples += pcm16.length;
          flushLocalPcmQueue(false, vadMeta);
        }
        // Smart adaptive endpointing: crisp short commands flush faster (580ms) than long sentences (880ms)
        const smartEp = currentConfig?.omni?.smart_endpointing !== false;
        const fastMs = Number(currentConfig?.omni?.vad_fast_silence_ms ?? 560);
        const normMs = Number(currentConfig?.omni?.vad_silence_ms ?? 850);
        const isShortCmd = smartEp && localMicLastPartialText.trim().length > 0 && localMicLastPartialText.trim().length <= 18;
        const silenceLimit = isShortCmd ? fastMs : normMs;
        if ((localMicSpeechHeard && localMicSilenceMs >= silenceLimit) || localMicUtteranceMs >= 15000) {
          flushLocalPcmQueue(true, vadMeta);
          sendWS({ type: 'asr_stream_end', dispatch: true });
          localMicUtteranceOpen = false;
          localMicSpeechHeard = false;
          localMicSilenceMs = 0;
          localMicUtteranceMs = 0;
          localMicLastPartialText = '';
        }
      }
    };

    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(ctx.destination);
  } catch (err) {
    micRunning = false;
    stopLocalPcmMic(false);
    $('btn-mic').classList.remove('listening');
    $('mic-label').textContent = '本地流式语音';
    alert(`无法打开麦克风：${err.message || err}`);
  }
}

function toggleMic() {
  const engine = getSelectedAsrEngine();
  if (micRunning) {
    micRunning = false;
    stopLocalPcmMic(true);
    try { if (recognition) recognition.stop(); } catch (_) {}
    $('btn-mic').classList.remove('listening');
    $('mic-label').textContent = '本地流式语音';
    sendWS({ type: 'mic_state', active: false });
    return;
  }

  if (engine === 'hybrid_bilingual' || engine === 'earlybird_29m' || engine === 'faster_whisper') {
    startLocalPcmMic(engine);
    return;
  }

  // Fallback: Browser Web Speech API
  if (!SpeechRecognition) {
    alert('当前浏览器不支持 Web Speech API，请切换至 Earlybird-29M 或 Faster-Whisper 本地引擎！');
    return;
  }

  recognition = new SpeechRecognition();
  recognition.lang = 'zh-CN';
  recognition.continuous = true;
  recognition.interimResults = true;

  recognition.onstart = () => {
    micRunning = true;
    $('btn-mic').classList.add('listening');
    $('mic-label').textContent = '正在聆听...';
    sendWS({ type: 'mic_state', active: true });
  };

  recognition.onspeechstart = () => {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    sendWS({ type: 'vad_start' });
  };

  recognition.onspeechend = () => {
    sendWS({ type: 'vad_end' });
  };

  recognition.onresult = (event) => {
    let interim = '';
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const txt = event.results[i][0].transcript;
      if (event.results[i].isFinal) {
        sendWS({ type: 'final_transcript', text: txt, source: 'mic' });
      } else {
        interim += txt;
      }
    }
    if (interim) {
      if ('speechSynthesis' in window) window.speechSynthesis.cancel();
      sendWS({ type: 'partial_transcript', text: interim });
    }
  };

  recognition.onerror = () => {
    micRunning = false;
    $('btn-mic').classList.remove('listening');
    $('mic-label').textContent = '本地流式语音';
    sendWS({ type: 'mic_state', active: false });
  };

  recognition.onend = () => {
    if (micRunning) {
      try { recognition.start(); } catch (_) {}
    }
  };

  recognition.start();
}

// ------------------------------------------------------------------
// HUD, Dialogue, Memory & Telemetry Updates
// ------------------------------------------------------------------
function updateHUD(st) {
  const emb = st.embodiment;
  const jepa = st.jepa;
  const agent = st.agent;
  const omni = st.omni;
  const mem = st.memory;

  const hzPill = $('pill-hz');
  hzPill.textContent = `${st.control_hz.toFixed(1)} Hz`;
  const timing = st.control_timing;
  if (timing) {
    const describe = s => s ? [s.p50, s.p95, s.p99, s.p100].join(' / ') + ' ms' : '采样中';
    hzPill.title = [
      `目标 ${timing.target_hz} Hz · 预算 ${timing.budget_ms} ms`,
      'P50 / P95 / P99 / 最大值',
      '实际周期 ' + describe(timing.period_ms),
      '工作耗时 ' + describe(timing.work_ms),
      `工作超时 ${timing.work_overruns} / ${timing.samples} 次`,
    ].join('\n');
  }
  const episode = st.episode;
  if (episode) {
    const link = $('episode-export');
    link.textContent = '下载当前回合 · ' + episode.ticks + ' 步' +
      (episode.dropped ? '（已截断）' : !episode.simulation ? '（仅记录）' : '');
    link.download = 'kinesis-' + episode.episode_id + '.json';
  }
  const assist = jepa.visual_mpc;
  $('pill-jepa').title = assist?.applied
    ? `上次规划 · ${assist.model} · 比较 ${assist.candidates} 条轨迹 · ${assist.changed ? '已改选' : '保留原轨迹'} · 观测年龄 ${assist.age_ms} ms`
    : '上次规划未使用视觉辅助排序';
  $('pill-jepa').textContent = `JEPA 分: ${jepa.trajectory_score.toFixed(0)}`;

  if (episode?.shadow?.latent_rmse != null) {
    $('pill-jepa').textContent = 'JEPA 旁路';
    $('pill-jepa').title = '单步潜变量 RMSE ' + episode.shadow.latent_rmse.toFixed(4) +
      ' · 视觉建议改选 ' + episode.visual_changes + ' 次 · 未干预控制';
  }

  // Real local PyTorch MPS Models Pill + Hardware Pill
  if (st.models && st.models.models) {
    const ms = st.models.models;
    const totalCount = Object.keys(ms).length;
    const readyCount = Object.values(ms).filter((m) => m.status === 'ready').length;
    const dino = ms.dinov2_jepa;
    const pMod = $('pill-models');
    const sync = st.models.vision_sync;
    const pair = sync?.last_pair;
    pMod.title = pair ? [
      `JEPA 双视角 · ${sync.fresh ? '有效' : '已过期'} · 控制帧 #${pair.seq}`,
      `本体来源 ${pair.source} · 状态年龄 ${pair.age_ms} ms`,
      `视角时差 ${pair.view_skew_ms} ms · 状态时差 ${pair.state_lag_ms} ms`,
      `指令至状态 ${pair.command_to_state_ms} ms · 动作回放 ${pair.steps} 步`,
      pair.clocks.join(' / '),
    ].join('\n') : 'JEPA 等待同步观测 · ' + (sync?.status || '初始化');
    if (readyCount > 0) {
      pMod.textContent = `真实模型 ${readyCount}/${totalCount} (${dino.device.toUpperCase()} ${dino.inference_ms || 0}ms)`;
      pMod.className = 'pill pill-ok';
    } else if (Object.values(ms).some((m) => m.status === 'loading')) {
      pMod.textContent = `真实模型加载中 (${st.models.device.toUpperCase()})...`;
      pMod.className = 'pill pill-purple';
    } else {
      pMod.textContent = `模型: ${st.models.torch_available ? '待加载' : '轻量模式'}`;
      pMod.className = 'pill pill-neutral';
    }
    renderRealModelsPanel(st.models);
  }

  if (st.hardware && st.hardware.robot) {
    const hw = st.hardware.robot;
    const pHw = $('pill-robot-hw');
    if (hw.fault) {
      pHw.textContent = 'HW: 保护锁定';
      pHw.className = 'pill pill-warn';
      $('robot-hw-status').textContent = '已禁止发送运动指令 · ' + hw.fault + ' · 请检查设备，复位网桥后重新连接';
    } else if (hw.active_mode === 'sim_franka') {
      if (pHw.classList.contains('pill-warn')) $('robot-hw-status').textContent = '仿真模式';
      pHw.textContent = 'HW: SIM-Franka';
      pHw.className = 'pill pill-neutral';
    } else {
      const fb = hw.driver?.feedback;
      const label = {fresh: '反馈正常', stale: '反馈过期', offline: '离线', waiting: '等待反馈', unverified: '序号未验证'};
      const status = !hw.connected ? '离线' : (label[fb?.state] || '已连接');
      pHw.textContent = `HW: ${hw.active_mode} · ${status}`;
      pHw.className = hw.connected && (!fb || fb.state === 'fresh') ? 'pill pill-ok' : 'pill pill-warn';
      const source = emb.robot.state_source === 'franka_feedback' ? '网桥反馈' : '仿真状态';
      const parts = [status, source, '最近 RTT ' + hw.driver?.last_rtt_ms + ' ms', '已发包 ' + hw.driver?.commands_sent,
        '限速 ' + hw.safety_max_speed_mps + ' m/s'];
      if (emb.robot.estop) parts.unshift('已暂停，确认后继续');
      if (fb) {
        if (fb.age_ms != null) parts.push('距上次反馈 ' + fb.age_ms + ' ms');
        if (fb.max_joint_error_rad != null) parts.push('最近最大关节偏差 ' + fb.max_joint_error_rad + ' rad');
        parts.push('连续丢失 ' + fb.consecutive_misses, '累计超时 ' + fb.timeouts);
      }
      $('robot-hw-status').textContent = parts.join(' | ');
    }
  }

  // Update Dexterous Hand live telemetry & mount button state
  if (emb.dexhand) {
    const dh = emb.dexhand;
    const btnMount = $('btn-toggle-dexhand-mount');
    if (btnMount) {
      btnMount.classList.toggle('active', Boolean(dh.mounted_on_arm));
      btnMount.textContent = dh.mounted_on_arm ? '🖐 灵巧手已挂载 (切回夹爪)' : '🖐 挂载灵巧手到法兰';
    }
    const dhEl = $('dexhand-hw-status');
    if (dhEl) {
      const dhHw = st.hardware?.dexhand;
      const rtt = dhHw?.driver?.last_rtt_ms ? ` · RTT ${dhHw.driver.last_rtt_ms}ms` : '';
      dhEl.textContent = `${dh.driver} | ${dh.mounted_on_arm ? '已挂载法兰' : '待机'} | 手势: ${dh.gesture_zh} | 总握力: ${dh.total_force_n}N${rtt}`;
    }
  }

  // Update NVIDIA Microduck / Desktop Robot live telemetry
  if (emb.desktop_robot) {
    const dr = emb.desktop_robot;
    const drEl = $('desktop-hw-status');
    if (drEl) {
      const drHw = st.hardware?.desktop_robot;
      const rtt = drHw?.driver?.last_rtt_ms ? ` · RTT ${drHw.driver.last_rtt_ms}ms` : '';
      const fc = `${dr.foot_contacts?.left ? 'L✓' : 'L↑'}/${dr.foot_contacts?.right ? 'R✓' : 'R↑'}`;
      drEl.textContent = `${dr.driver} | ${dr.gait_state}/${dr.emotion} | 电量 ${dr.battery_pct}% | ToF ${dr.tof_front_m}m | 足触 ${fc} | IMU R${dr.imu?.roll_deg ?? 0}° P${dr.imu?.pitch_deg ?? 0}°${rtt}`;
    }
    if (dr.colorway) {
      document.querySelectorAll('.duck-color-btn').forEach((b) => {
        b.classList.toggle('active', b.dataset.colorway === dr.colorway);
      });
    }
  }

  // Update Active Multi-Terrain Environment switcher highlight
  if (emb.environment?.active_env) {
    document.querySelectorAll('[data-env]').forEach((b) => {
      b.classList.toggle('active', b.dataset.env === emb.environment.active_env);
    });
  }

  // Update Unitree Go2 / B2 Quadruped live telemetry
  if (emb.quadruped) {
    const qd = emb.quadruped;
    const qEl = $('quad-hw-status');
    if (qEl) {
      const qHw = st.hardware?.quadruped;
      const rtt = qHw?.driver?.last_rtt_ms ? ` · RTT ${qHw.driver.last_rtt_ms}ms` : '';
      const fc = ['FL', 'FR', 'RL', 'RR'].map((k) => `${k}${qd.foot_contacts?.[k] ? '✓' : '↑'}`).join(' ');
      qEl.textContent = `${qd.driver} | ${qd.gait_mode} | 电量 ${qd.battery_pct}% (${qd.voltage_v}V) | 4D LiDAR ${qd.lidar_front_m}m | ${fc} | IMU R${qd.imu?.roll_deg ?? 0}° P${qd.imu?.pitch_deg ?? 0}°${rtt}`;
    }
  }

  const dup = omni.duplex_state || 'IDLE';
  const pDup = $('pill-duplex');
  pDup.textContent = `DUPLEX: ${dup}`;
  if (dup === 'SAFETY_HALT') pDup.className = 'pill pill-danger';
  else if (dup.includes('SPEAKING') || dup.includes('LISTEN_ACT')) pDup.className = 'pill pill-purple';
  else if (dup === 'ACTING') pDup.className = 'pill pill-ok';
  else if (dup === 'BARGE_IN_HOLD') pDup.className = 'pill pill-warn';
  else pDup.className = 'pill pill-idle';

  const demoBadge = $('active-demo-badge');
  if (st.active_demo) {
    demoBadge.textContent = `▶ 演示运行中: ${st.active_demo}`;
    demoBadge.classList.remove('hidden');
  } else {
    demoBadge.classList.add('hidden');
  }
  document.querySelectorAll('.btn-demo').forEach((b) => {
    b.classList.toggle('active', b.dataset.demo === st.active_demo);
  });

  if (agent.active_task) {
    $('hud-task').textContent = `${agent.active_task.description} [${agent.active_task.phase}]`;
  } else if (agent.suspended_task) {
    $('hud-task').textContent = `⏸ 已挂起：${agent.suspended_task.description}（可点「断点继续」）`;
  } else {
    $('hud-task').textContent = '待命中（支持全双工语音、打字流式指令或鼠标直接拖拽桌面物体）';
  }

  // 7-DOF Franka Joint Telemetry
  const q = emb.robot.joint_angles || [];
  const widthMm = Math.round((emb.robot.finger_slide || 0.04) * 2000);
  if (q.length >= 7) {
    $('hud-joints').textContent = `q=[${q.slice(0, 7).map((v) => v.toFixed(2)).join(', ')}] · W=${widthMm}mm`;
  }

  const preEl = $('hud-preattend');
  if (agent.pre_attend) {
    preEl.textContent = `⚡ Act-Before-Finish 预瞄中：「${agent.pre_attend}」`;
    preEl.classList.remove('hidden');
  } else {
    preEl.classList.add('hidden');
  }

  $('hud-surprise-alert').classList.toggle('hidden', !jepa.surprise_spike);
  $('pip-grip').textContent = emb.robot.held_object
    ? `HOLD: ${emb.objects[emb.robot.held_object]?.name_zh || ''} (${widthMm}mm)`
    : `GRIP ${widthMm}mm`;

  obstacleActive = Boolean(emb.obstacle && emb.obstacle.active);
  $('btn-toggle-obstacle').textContent = obstacleActive ? '移除人手障碍' : '注入人手障碍';

  // Omni flags
  const fMic = $('flag-mic');
  fMic.textContent = omni.mic_active ? 'MIC LIVE' : 'MIC OFF';
  fMic.className = 'mini-badge' + (omni.mic_active ? ' on' : '');

  const fVad = $('flag-vad');
  fVad.textContent = omni.vad_speaking ? 'VAD SPEAKING' : 'VAD IDLE';
  fVad.className = 'mini-badge' + (omni.vad_speaking ? ' hot' : '');

  const fTts = $('flag-tts');
  fTts.textContent = omni.tts_speaking ? 'TTS SPEAKING' : (omni.tts_enabled ? 'TTS READY' : 'TTS MUTE');
  fTts.className = 'mini-badge' + (omni.tts_speaking ? ' blue' : '');

  $('flag-barge').textContent = `BARGE-IN: ${omni.barge_in_count}`;
  $('flag-qa').textContent = `并发QA: ${omni.concurrent_qa_count}`;
  const fEcho = $('flag-echo');
  if (fEcho) {
    const snr = omni.vad_metrics?.snr_db;
    fEcho.textContent = snr !== undefined && omni.mic_active
      ? `ECHO: ${omni.echo_suppressed_count || 0} · SNR ${Number(snr).toFixed(0)}dB`
      : `ECHO: ${omni.echo_suppressed_count || 0}`;
  }

  const partEl = $('partial-preview');
  if (omni.partial_transcript) {
    partEl.textContent = `流式识别: ${omni.partial_transcript}`;
    partEl.classList.remove('hidden');
  } else {
    partEl.classList.add('hidden');
  }

  // JEPA numerical telemetry
  $('jepa-ms').textContent = `MPC ${jepa.planning_ms.toFixed(1)}ms | ‖z‖=${jepa.latent_norm.toFixed(2)}`;
  const mSur = $('m-surprise');
  mSur.textContent = jepa.surprise.toFixed(3);
  mSur.className = 'm-val ' + (jepa.surprise_spike ? 'val-red' : jepa.surprise > 0.12 ? 'val-amber' : 'val-green');

  const mScore = $('m-score');
  mScore.textContent = jepa.trajectory_score.toFixed(1);
  mScore.className = 'm-val ' + (jepa.trajectory_score >= 75 ? 'val-green' : jepa.trajectory_score >= 50 ? 'val-amber' : 'val-red');

  const mColl = $('m-coll');
  mColl.textContent = `${Math.round(jepa.collision_risk * 100)}%`;
  mColl.className = 'm-val ' + (jepa.collision_risk > 0.25 ? 'val-red' : 'val-green');

  $('m-steps').textContent = String(jepa.update_steps);

  if (agent && Array.isArray(agent.custom_skills)) {
    renderCustomSkills(agent.custom_skills);
  }

  // Dialogue list
  const dSig = JSON.stringify(omni.dialogue);
  if (dSig !== lastDialogueSig) {
    lastDialogueSig = dSig;
    const box = $('dialogue-list');
    box.innerHTML = omni.dialogue.length
      ? omni.dialogue
          .map((m) => {
            const tagClass = m.tag.includes('BARGE') ? 'barge' : m.tag.includes('QA') ? 'qa' : '';
            const lat = m.latency_ms > 0 ? ` · ${m.latency_ms}ms` : '';
            return `<div class="msg ${m.role}">
              <div class="msg-meta"><span class="msg-tag ${tagClass}">${m.tag}</span><span>t=${m.sim_time}s${lat}</span></div>
              <div>${escapeHtml(m.text)}</div>
            </div>`;
          })
          .join('')
      : '<div class="mono-dim" style="padding:8px">点击上方「一键演示闭环」或输入/语音下达指令，同步观察 Franka Panda 7-DOF 与 Sim2Real 双视角反馈。</div>';
    box.scrollTop = box.scrollHeight;
  }

  // RUA v2 Cognitive Bar (Safety Gate + Post-Condition Verifier + Active Lessons + Semantic Grounder)
  const sg = agent.safety_gate || {};
  const vf = agent.verification || {};
  const gr = agent.last_grounding || {};
  const cogGate = $('cog-gate');
  if (cogGate) {
    const verdict = sg.last_verdict || 'SAFE';
    cogGate.textContent = `🛡️ 门控: ${verdict}${sg.interventions ? ` (拦截${sg.interventions})` : ''}`;
    cogGate.className = 'cog-pill ' + (verdict === 'BLOCKED' ? 'danger' : verdict === 'CAUTION' ? 'warn' : 'ok');
    cogGate.title = sg.last_note || '';
  }
  const cogVerify = $('cog-verify');
  if (cogVerify) {
    const status = {VERIFY_WAIT: '复核中', UNKNOWN: '证据不足', VERIFIED_OK: '已验证',
      HONEST_FAIL: '失败', VERIFY_FAIL_RECOVERING: '纠偏中'}[vf.last_status] || '校验待命';
    cogVerify.textContent = status + ' · 通过 ' + (vf.passed_checks || 0) +
      ' / 未知 ' + (vf.unknown_checks || 0) + ' / 失败 ' + (vf.honest_failures || 0);
    cogVerify.className = 'cog-pill ' + (vf.last_status === 'HONEST_FAIL' ? 'danger' :
      vf.last_status === 'VERIFIED_OK' ? 'ok' : vf.last_status === 'IDLE' ? '' : 'warn');
    cogVerify.title = vf.last_detail || '';
  }
  const cogLessons = $('cog-lessons');
  if (cogLessons) {
    const lCnt = (mem.lessons || []).length;
    cogLessons.textContent = `🧠 经验: ${lCnt}`;
    cogLessons.className = 'cog-pill ' + (lCnt > 0 ? 'purple' : '');
  }
  const cogGround = $('cog-ground');
  if (cogGround) {
    const gm = gr.method && gr.method !== 'none' ? gr.method : '-';
    cogGround.textContent = `🎯 ${gm.length > 26 ? gm.slice(0, 26) + '…' : gm}`;
    cogGround.title = gm;
  }

  // Fast / Slow Traces
  const tSig = JSON.stringify([agent.fast_traces, agent.slow_traces]);
  if (tSig !== lastTraceSig) {
    lastTraceSig = tSig;
    $('fast-traces').innerHTML = (agent.fast_traces || [])
      .slice()
      .reverse()
      .map(
        (t) =>
          `<div class="trace-item warn"><span class="t-tag">[${t.tag}${t.latency_ms ? ' ' + t.latency_ms + 'ms' : ''}]</span>${escapeHtml(t.msg)}</div>`
      )
      .join('') || '<div class="mono-dim">暂无快通道反射记录</div>';

    $('slow-traces').innerHTML = (agent.slow_traces || [])
      .slice()
      .reverse()
      .map(
        (t) =>
          `<div class="trace-item ${t.tag.includes('REFLECT') ? 'danger' : ''}"><span class="t-tag">[${t.tag}]</span>${escapeHtml(t.msg)}</div>`
      )
      .join('') || '<div class="mono-dim">暂无慢通道规划/反思记录</div>';
  }

  // Embodied Memory tab
  const mSig = `${mem.keyframe_count}|${mem.event_count}|${mem.peak_surprise}|${(mem.lessons || []).length}`;
  if (mSig !== lastMemorySig) {
    lastMemorySig = mSig;
    $('mem-kf').textContent = String(mem.keyframe_count);
    $('mem-ev').textContent = String(mem.event_count);
    const mlCnt = $('mem-lessons-cnt');
    if (mlCnt) mlCnt.textContent = String((mem.lessons || []).length);
    $('mem-peak').textContent = mem.peak_surprise.toFixed(3);

    const mlBox = $('mem-lessons');
    if (mlBox) {
      mlBox.innerHTML = (mem.lessons || []).length
        ? mem.lessons
            .map(
              (l) =>
                `<div class="trace-item warn"><span class="t-tag">[${escapeHtml(l.scope)} · ${escapeHtml(l.rule)} ×${l.count}]</span>${escapeHtml(l.reason)}</div>`
            )
            .join('')
        : '<div class="mono-dim">尚无异常触发经验（滑脱/位移/障碍将自动沉淀策略并反哺后续规划）</div>';
    }

    $('mem-ledger').innerHTML = (mem.object_ledger || [])
      .map((o) => {
        const p = o.current_pos || [0, 0, 0];
        return `<div class="ledger-item">
          <strong>${escapeHtml(o.name_zh)}</strong> <span class="mono-dim">移${o.move_count}次</span><br/>
          <span class="mono-dim">(${p[0].toFixed(2)}, ${p[1].toFixed(2)}, ${p[2].toFixed(2)}) · ${o.current_zone || '桌面'}</span>
        </div>`;
      })
      .join('');

    $('mem-events').innerHTML = (mem.events || [])
      .slice()
      .reverse()
      .map(
        (e) =>
          `<div class="trace-item ${e.kind === 'jepa_surprise' ? 'danger' : e.kind === 'barge_in' ? 'warn' : ''}">
            <span class="t-tag">[t=${e.sim_time}s · ${e.kind}]</span>${escapeHtml(e.summary)}
          </div>`
      )
      .join('');
  }
}

// ------------------------------------------------------------------
// JEPA Latent Manifold 2D Plot + Surprise Sparkline
// ------------------------------------------------------------------
function drawJEPACharts(jepa) {
  const lc = $('canvas-latent');
  const lctx = lc.getContext('2d');
  const w = lc.width, h = lc.height;
  lctx.fillStyle = '#060b16';
  lctx.fillRect(0, 0, w, h);

  lctx.strokeStyle = 'rgba(56,189,248,0.14)';
  lctx.lineWidth = 1;
  lctx.beginPath();
  lctx.moveTo(w / 2, 4); lctx.lineTo(w / 2, h - 4);
  lctx.moveTo(4, h / 2); lctx.lineTo(w - 4, h / 2);
  lctx.stroke();

  const l2d = jepa.latent_2d || { current: [0, 0], goal: [0, 0], rollout: [] };
  const mapPt = (pt) => [
    Math.max(10, Math.min(w - 10, w * 0.5 + pt[0] * 48)),
    Math.max(10, Math.min(h - 10, h * 0.5 - pt[1] * 42)),
  ];

  if (l2d.rollout && l2d.rollout.length > 1) {
    lctx.strokeStyle = '#10b981';
    lctx.lineWidth = 2;
    lctx.beginPath();
    l2d.rollout.forEach((pt, idx) => {
      const [px, py] = mapPt(pt);
      if (idx === 0) lctx.moveTo(px, py);
      else lctx.lineTo(px, py);
    });
    lctx.stroke();
  }

  const [gx, gy] = mapPt(l2d.goal || [0, 0]);
  lctx.strokeStyle = '#38bdf8';
  lctx.lineWidth = 1.6;
  lctx.beginPath();
  lctx.arc(gx, gy, 6.5, 0, Math.PI * 2);
  lctx.stroke();
  lctx.fillStyle = '#7dd3fc';
  lctx.font = '10px monospace';
  lctx.fillText('z*', gx + 8, gy + 3);

  const [cx, cy] = mapPt(l2d.current || [0, 0]);
  lctx.fillStyle = jepa.surprise_spike ? '#ef4444' : '#f59e0b';
  lctx.beginPath();
  lctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
  lctx.fill();
  lctx.fillStyle = '#fde68a';
  lctx.fillText('z_t', cx + 7, cy - 4);

  const sc = $('canvas-surprise');
  const sctx = sc.getContext('2d');
  const sw = sc.width, sh = sc.height;
  sctx.fillStyle = '#060b16';
  sctx.fillRect(0, 0, sw, sh);

  const hist = jepa.surprise_history || [];
  const tau = (currentConfig && currentConfig.jepa && currentConfig.jepa.surprise_threshold) || 0.22;
  const maxY = Math.max(0.55, tau * 2.2, ...hist);

  const ty = sh - 10 - (tau / maxY) * (sh - 20);
  sctx.strokeStyle = 'rgba(239,68,68,0.65)';
  sctx.setLineDash([4, 3]);
  sctx.beginPath(); sctx.moveTo(4, ty); sctx.lineTo(sw - 4, ty); sctx.stroke();
  sctx.setLineDash([]);
  sctx.fillStyle = '#fca5a5';
  sctx.font = '9.5px monospace';
  sctx.fillText(`τ=${tau.toFixed(2)}`, sw - 44, Math.max(11, ty - 3));

  if (hist.length > 1) {
    sctx.strokeStyle = jepa.surprise_spike ? '#ef4444' : '#38bdf8';
    sctx.lineWidth = 1.8;
    sctx.beginPath();
    hist.forEach((v, idx) => {
      const px = 4 + (idx / Math.max(1, hist.length - 1)) * (sw - 8);
      const py = sh - 10 - (Math.min(maxY, v) / maxY) * (sh - 20);
      if (idx === 0) sctx.moveTo(px, py);
      else sctx.lineTo(px, py);
    });
    sctx.stroke();
  }
}

function renderRealModelsPanel(modelsSnap) {
  const sig = JSON.stringify(modelsSnap.models);
  if (sig === lastModelsSig) return;
  lastModelsSig = sig;
  const el = $('real-models-list');
  if (!el) return;
  el.innerHTML = Object.entries(modelsSnap.models)
    .map(([key, m]) => {
      const badgeCls = m.status === 'ready' ? 'badge-ok' : m.status === 'loading' ? 'val-amber' : 'badge-stub';
      const metricStr =
        key === 'dinov2_jepa'
          ? `推演 ${m.inference_ms}ms · 已编码 ${m.frames_encoded} 帧`
          : key === 'kinesis_jepa_v2'
            ? `推演 ${m.inference_ms}ms · Rollout ${m.rollouts || 0}次 · 16步cos ${m.rollout_cos16 || 0} · AUC ${m.surprise_auc || 0}`
            : key === 'grounding_dino'
              ? `检测 ${m.inference_ms}ms · 运行 ${m.runs} 次`
              : key === 'earlybird_29m'
                ? `80ms步 ${m.inference_ms}ms · ${m.steps || 0} 步 · ${m.utterances || 0} 句`
                : `识别 ${m.inference_ms}ms · ${m.utterances} 句`;
      return `<div class="model-card">
        <div>
          <div class="m-name">${escapeHtml(m.model_id)} <span class="mono-dim">(${m.params} · ${m.device})</span></div>
          <div class="m-sub">${escapeHtml(m.role)} · ${metricStr}${m.error ? ' · ' + escapeHtml(m.error) : ''}</div>
        </div>
        <span class="${badgeCls}">${m.status.toUpperCase()}</span>
      </div>`;
    })
    .join('');
}

function renderSkills(skills) {
  $('skills-list').innerHTML = skills
    .map(
      (s) => `<div class="skill-item">
        <div class="skill-name">${escapeHtml(s.name)}(${Object.keys(s.args || {}).join(', ')}) <span class="mono-dim">[${s.loop}]</span></div>
        <div class="skill-desc">${escapeHtml(s.description)}</div>
      </div>`
    )
    .join('');
}

let _lastCustomSkillsSig = '';
function renderCustomSkills(list) {
  const el = $('custom-skills-list');
  if (!el) return;
  const items = Array.isArray(list) ? list : [];
  const sig = JSON.stringify(items.map((x) => [x.id, x.name, (x.skills || []).length]));
  if (sig === _lastCustomSkillsSig) return;
  _lastCustomSkillsSig = sig;
  if (!items.length) {
    el.innerHTML = '<div class="mono-dim" style="font-size:11px;padding:4px 0;">暂无已保存自定义技能——先执行任意动作后点击「保存上次动作」，或直接说出「把刚才的动作保存为 迎宾舞」。</div>';
    return;
  }
  el.innerHTML = items
    .map(
      (sk) => `<div class="skill-item" style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
        <div style="min-width:0;">
          <div class="skill-name">★ ${escapeHtml(sk.name)} <span class="mono-dim">(${(sk.skills || []).length} 步)</span></div>
          <div class="skill-desc">${escapeHtml(sk.description || '')}</div>
        </div>
        <div style="display:flex;gap:4px;flex-shrink:0;">
          <button class="btn btn-primary btn-sm" data-run-custom="${escapeHtml(sk.name)}">▶</button>
          <button class="btn btn-ghost btn-sm" data-del-custom="${escapeHtml(sk.id)}">✕</button>
        </div>
      </div>`
    )
    .join('');
  el.querySelectorAll('[data-run-custom]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const name = btn.getAttribute('data-run-custom');
      sendWS({ type: 'command', text: name, source: 'ui_custom_skill' });
    });
  });
  el.querySelectorAll('[data-del-custom]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const id = btn.getAttribute('data-del-custom');
      const r = await fetch('/v1/skills/custom', {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id }),
      });
      const data = await r.json();
      renderCustomSkills(data.custom_skills || []);
    });
  });
}

async function refreshCustomSkills() {
  try {
    const r = await fetch('/v1/skills/custom');
    if (r.ok) {
      const data = await r.json();
      renderCustomSkills(data.custom_skills || []);
    }
  } catch (_) {}
}

function populateConfigForm(cfg) {
  if (!cfg) return;
  $('cfg-llm-mode').value = cfg.llm.mode;
  $('cfg-llm-url').value = cfg.llm.base_url;
  $('cfg-llm-model').value = cfg.llm.model;
  $('cfg-llm-key').value = '';
  if ($('cfg-llm-vision')) $('cfg-llm-vision').checked = cfg.llm.multimodal_vision !== false;
  $('cfg-shadow').checked = Boolean(cfg.jepa.shadow_mode);
  $('cfg-visual-mpc').value = cfg.jepa.visual_mpc_weight ?? 0;
  $('cfg-jepa-k').value = cfg.jepa.cem_samples;
  $('cfg-jepa-h').value = cfg.jepa.horizon;
  $('cfg-jepa-tau').value = cfg.jepa.surprise_threshold;
  $('cfg-jepa-obs').value = cfg.jepa.obstacle_weight;
  $('cfg-omni-abf').checked = Boolean(cfg.omni.act_before_finish);
  $('cfg-omni-barge').checked = Boolean(cfg.omni.barge_in_enabled);
  $('cfg-omni-tts').checked = Boolean(cfg.omni.tts_enabled);
  if ($('cfg-omni-echo')) $('cfg-omni-echo').checked = cfg.omni.echo_suppression_enabled !== false;
  if ($('cfg-omni-server-tts')) $('cfg-omni-server-tts').checked = Boolean(cfg.omni.server_tts_enabled);
  $('cfg-agent-reflect').checked = Boolean(cfg.agent.reflection_enabled);
}

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

// ------------------------------------------------------------------
// UI & Sim2Real Event Bindings
// ------------------------------------------------------------------
function submitCommand() {
  const input = $('input-command');
  const txt = input.value.trim();
  if (!txt) return;
  cancelAllTTSOutput(0);
  sendWS({ type: 'final_transcript', text: txt, source: 'text' });
  input.value = '';
}

$('btn-send').addEventListener('click', submitCommand);
$('input-command').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') submitCommand();
});
$('input-command').addEventListener('input', (e) => {
  if ($('chk-stream-type').checked) {
    sendWS({ type: 'partial_transcript', text: e.target.value, source: 'text' });
  }
});

$('btn-mic').addEventListener('click', toggleMic);
$('sel-asr-engine')?.addEventListener('change', () => {
  if (micRunning) {
    // Restart mic with newly chosen ASR engine
    toggleMic();
    setTimeout(() => toggleMic(), 120);
  }
});

// Upload WAV/PCM audio file to test local Earlybird-29M / Faster-Whisper via POST /v1/asr
$('btn-asr-upload-eb')?.addEventListener('click', () => {
  pendingAsrUploadEngine = 'earlybird_29m';
  $('input-asr-file')?.click();
});
$('btn-asr-upload-fw')?.addEventListener('click', () => {
  pendingAsrUploadEngine = 'faster_whisper';
  $('input-asr-file')?.click();
});
$('input-asr-file')?.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  e.target.value = '';
  if (!file) return;
  $('asr-test-line').textContent = `⏳ 正在使用 ${pendingAsrUploadEngine} 转写 ${file.name}...`;
  try {
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = '';
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    const resp = await fetch('/v1/asr', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        engine: pendingAsrUploadEngine,
        audio_b64: btoa(bin),
        dispatch: true,
      }),
    });
    const res = await resp.json();
    if (res.ok) {
      $('asr-test-line').textContent = `✓ ${res.engine} (${res.inference_ms}ms): "${res.text}" -> ${res.omni?.intent || 'OK'}`;
      renderEarlybirdStrip({
        engine: res.engine,
        text: res.text,
        words: res.words || [],
        guess: res.guess || [],
        audio_s: res.audio_s || 0,
        step_ms: res.inference_ms || 0,
        final: true,
        omni: res.omni,
      });
    } else {
      $('asr-test-line').textContent = `⚠ ${res.error || '转写失败'}`;
    }
  } catch (err) {
    $('asr-test-line').textContent = `⚠ 请求失败: ${err.message || err}`;
  }
});

// Multi-Terrain Real-World Simulation Environment & Camera Focus Controls
document.querySelectorAll('[data-env]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const envId = btn.dataset.env;
    document.querySelectorAll('[data-env]').forEach((b) => b.classList.toggle('active', b === btn));
    renderer.setEnvironment(envId, true);
    sendWS({ type: 'set_environment', env_id: envId });
  });
});

document.querySelectorAll('[data-focus]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-focus]').forEach((b) => b.classList.toggle('active', b === btn));
    renderer.focusCamera(btn.dataset.focus);
  });
});

document.querySelectorAll('[data-s2rmode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-s2rmode]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    renderer.setSim2RealMode(btn.dataset.s2rmode);
  });
});

$('btn-rand-light').addEventListener('click', () => renderer.randomizeDomainLighting());
$('chk-sensor-noise').addEventListener('change', (e) => renderer.setSensorNoise(e.target.checked));
$('chk-frustum').addEventListener('change', (e) => renderer.setShowFrustum(e.target.checked));

$('btn-toggle-dual-focus').addEventListener('click', (e) => {
  const col = $('stage-col');
  const on = col.classList.toggle('dual-focus');
  e.target.classList.toggle('active', on);
  e.target.textContent = on ? '⊟ 恢复标准布局' : '⊞ 双视角放大';
  setTimeout(() => window.dispatchEvent(new Event('resize')), 40);
});

document.querySelectorAll('.qpill').forEach((btn) => {
  btn.addEventListener('click', () => {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    sendWS({ type: 'final_transcript', text: btn.dataset.cmd, source: 'quick' });
  });
});

document.querySelectorAll('.btn-demo').forEach((btn) => {
  btn.addEventListener('click', () => {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    sendWS({ type: 'demo', scenario: btn.dataset.demo });
  });
});

$('btn-disturb-mug').addEventListener('click', () => {
  const rx = -0.34 + Math.random() * 0.42;
  const ry = -0.14 + Math.random() * 0.34;
  sendWS({ type: 'disturbance', kind: 'move_object', payload: { obj_id: 'red_mug', x: rx, y: ry } });
});

$('btn-toggle-obstacle').addEventListener('click', () => {
  sendWS({
    type: 'disturbance',
    kind: obstacleActive ? 'clear_obstacle' : 'spawn_obstacle',
    payload: { active: !obstacleActive, x: 0.06, y: 0.08, z: 0.18, oscillate: true },
  });
});

$('btn-force-slip').addEventListener('click', () => {
  sendWS({ type: 'disturbance', kind: 'force_slip', payload: {} });
});

$('btn-estop').addEventListener('click', () => {
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  sendWS({ type: 'estop' });
});
$('btn-resume').addEventListener('click', () => sendWS({ type: 'resume' }));
$('btn-reset').addEventListener('click', () => {
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  sendWS({ type: 'reset' });
});

// Tabs
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    $(btn.dataset.tab).classList.add('active');
  });
});

// Config Modal
$('btn-open-config').addEventListener('click', () => {
  $('cfg-save-msg').textContent = '';
  $('config-modal').classList.remove('hidden');
});
$('btn-close-config').addEventListener('click', () => $('config-modal').classList.add('hidden'));
$('modal-close-bg').addEventListener('click', () => $('config-modal').classList.add('hidden'));

$('btn-save-config').addEventListener('click', () => {
  const patch = {
    llm: {
      mode: $('cfg-llm-mode').value,
      base_url: $('cfg-llm-url').value.trim(),
      model: $('cfg-llm-model').value.trim(),
    },
    jepa: {
      shadow_mode: $('cfg-shadow').checked,
      visual_mpc_weight: Math.min(1, Math.max(0, Number($('cfg-visual-mpc').value) || 0)),
      cem_samples: parseInt($('cfg-jepa-k').value, 10) || 64,
      horizon: parseInt($('cfg-jepa-h').value, 10) || 8,
      surprise_threshold: parseFloat($('cfg-jepa-tau').value) || 0.22,
      obstacle_weight: parseFloat($('cfg-jepa-obs').value) || 4.5,
    },
    omni: {
      act_before_finish: $('cfg-omni-abf').checked,
      barge_in_enabled: $('cfg-omni-barge').checked,
      tts_enabled: $('cfg-omni-tts').checked,
      echo_suppression_enabled: $('cfg-omni-echo') ? $('cfg-omni-echo').checked : true,
      server_tts_enabled: $('cfg-omni-server-tts') ? $('cfg-omni-server-tts').checked : false,
    },
    agent: {
      reflection_enabled: $('cfg-agent-reflect').checked,
    },
  };
  const keyVal = $('cfg-llm-key').value.trim();
  if (keyVal) patch.llm.api_key = keyVal;
  if ($('cfg-llm-vision')) patch.llm.multimodal_vision = $('cfg-llm-vision').checked;
  sendWS({ type: 'update_config', patch });
});

$('btn-preset-deepseek')?.addEventListener('click', () => {
  $('cfg-llm-mode').value = 'openai_compatible';
  $('cfg-llm-url').value = 'https://api.deepseek.com/v1';
  $('cfg-llm-model').value = 'deepseek-flash';
  if ($('cfg-llm-vision')) $('cfg-llm-vision').checked = true;
  $('cfg-llm-key')?.focus();
});

$('btn-preset-local')?.addEventListener('click', () => {
  $('cfg-llm-mode').value = 'local';
});

// Periodic live vision frame streaming -> REAL facebook/dinov2-small on M3 Max MPS!
// Planar feedback needs native pixels, without the Studio overlays or JEPA downsampling.
const markerCanvas = document.createElement('canvas');
let lastMarkerTime = -1;
setInterval(() => {
  const video = webcamVideos.exo;
  if (!latestState?.world?.vision?.table?.enabled || !webcamStreams.exo?.active ||
      !video || video.readyState < 2 || video.currentTime === lastMarkerTime ||
      ws?.readyState !== WebSocket.OPEN || ws.bufferedAmount > 256 * 1024) return;
  lastMarkerTime = video.currentTime;
  markerCanvas.width = video.videoWidth;
  markerCanvas.height = video.videoHeight;
  markerCanvas.getContext('2d').drawImage(video, 0, 0);
  sendWS({type:'table_frame', jpeg_b64:markerCanvas.toDataURL('image/jpeg', .88)});
}, 125);

let visionBatch = 0;
function startVisionStreamLoop() {
  if (visionStreamTimer) clearInterval(visionStreamTimer);
  visionStreamTimer = setInterval(() => {
    if (activeWorkspaceMode === 'benchmarks') return;
    if (!ws || ws.readyState !== WebSocket.OPEN || !latestState) return;
    const dinoStatus = latestState.models?.models?.dinov2_jepa?.status;
    if (dinoStatus !== 'ready') return;
    const batch = ++visionBatch;
    const control_seq = renderer.renderedControlSeq;
    if (control_seq == null || ws.bufferedAmount > 256 * 1024) return;
    for (const camId of ['exo', 'wrist']) {
      const jpeg = renderer.captureCameraJpeg(camId, 0.72);
      if (jpeg) sendWS({ type: 'vision_frame', cam_id: camId, jpeg_b64: jpeg, control_seq, batch });
    }
  }, 320);
}

// Trigger REAL IDEA-Research/grounding-dino-tiny detection on Exo camera
function triggerGroundingDetect() {
  const prompt = ($('input-gd-prompt')?.value || 'red mug. blue cube. green bottle. yellow glass. orange apple. hand.').trim();
  const jpeg = renderer.captureCameraJpeg('exo', 0.85);
  if (jpeg) {
    sendWS({ type: 'vision_frame', cam_id: 'exo', jpeg_b64: jpeg });
  }
  $('gd-result-line').textContent = '⏳ 正在运行真实 Grounding-DINO-tiny 推理...';
  setTimeout(() => {
    sendWS({ type: 'run_grounding', cam_id: 'exo', prompt });
  }, 120);
}

// Real Physical Webcam / OpenCV / RealSense switching
function stopRealCam(camId) {
  if (webcamStreams[camId]) {
    webcamStreams[camId].getTracks().forEach((t) => t.stop());
    webcamStreams[camId] = null;
  }
  if (cvPollTimers[camId]) {
    clearInterval(cvPollTimers[camId]);
    cvPollTimers[camId] = null;
  }
  renderer.setExternalMedia(camId, null);
}

async function enableBrowserWebcam(camId) {
  stopRealCam(camId);
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $('cam-hw-status').textContent = '⚠ 当前浏览器不支持 getUserMedia 真实摄像头访问';
    return;
  }
  try {
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    const chosen = camId === 'wrist' && devices.length > 1 ? devices[1] : devices[0];
    const constraints = chosen?.deviceId
      ? { video: { deviceId: { exact: chosen.deviceId }, width: 640, height: 480 } }
      : { video: { width: 640, height: 480 } };
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    const video = document.createElement('video');
    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    webcamStreams[camId] = stream;
    webcamVideos[camId] = video;
    renderer.setExternalMedia(camId, video);
    sendWS({ type: 'configure_camera', cam_id: camId, mode: 'browser_webcam', source: chosen?.label || 'webcam' });
    $('cam-hw-status').textContent = `✓ ${camId.toUpperCase()} 已接入真实摄像头：${chosen?.label || '默认摄像头'}（实时送入 DINOv2-MPS）`;
  } catch (err) {
    $('cam-hw-status').textContent = `⚠ 真实摄像头打开失败：${err.message || err}`;
  }
}

function enableBackendHardwareCam(camId, mode) {
  stopRealCam(camId);
  const src = $('input-cam-src')?.value?.trim() || '0';
  sendWS({ type: 'configure_camera', cam_id: camId, mode, source: src });
  const img = new Image();
  cvPollTimers[camId] = setInterval(() => {
    img.onload = () => renderer.setExternalMedia(camId, img);
    img.src = `/v1/camera/${camId}.jpg?t=${Date.now()}`;
  }, 100);
  $('cam-hw-status').textContent = `⏳ 正在连接后端 ${mode} (${src})...`;
}

$('btn-quick-detect')?.addEventListener('click', triggerGroundingDetect);
$('btn-run-gd')?.addEventListener('click', triggerGroundingDetect);

$('btn-cam-exo-sim')?.addEventListener('click', () => {
  stopRealCam('exo');
  sendWS({ type: 'configure_camera', cam_id: 'exo', mode: 'sim_webgl' });
  $('cam-hw-status').textContent = 'CAM-0 已切回 Sim2Real ZED 2i PBR';
});
$('btn-cam-exo-web')?.addEventListener('click', () => enableBrowserWebcam('exo'));
$('btn-cam-exo-cv')?.addEventListener('click', () => enableBackendHardwareCam('exo', 'opencv'));

$('btn-cam-wrist-sim')?.addEventListener('click', () => {
  stopRealCam('wrist');
  sendWS({ type: 'configure_camera', cam_id: 'wrist', mode: 'sim_webgl' });
  $('cam-hw-status').textContent = 'CAM-1 已切回 Sim2Real D435i PBR';
});
$('btn-cam-wrist-web')?.addEventListener('click', () => enableBrowserWebcam('wrist'));
$('btn-cam-wrist-rs')?.addEventListener('click', () => enableBackendHardwareCam('wrist', 'realsense'));

$('input-robot-speed')?.addEventListener('input', (e) => {
  $('lbl-robot-speed').textContent = `${parseFloat(e.target.value).toFixed(2)} m/s`;
});

$('sel-robot-driver')?.addEventListener('change', (e) => {
  const v = e.target.value;
  if (v === 'franka_udp_bridge') $('input-robot-endpoint').value = '127.0.0.1:9100';
  else if (v === 'lerobot_so100') $('input-robot-endpoint').value = '/dev/cu.usbmodem0001';
  else if (v === 'ur5e_rtde') $('input-robot-endpoint').value = '192.168.1.102:30002';
});

$('btn-scan-hw')?.addEventListener('click', async () => {
  try {
    const data = await (await fetch('/v1/hardware')).json();
    const ports = data.scan_robot?.serial_ports || [];
    const cams = data.scan_cameras?.opencv_camera_indices || [];
    $('robot-hw-status').textContent = `扫描完成：USB串口 [${ports.join(', ') || '无'}] | OpenCV 相机 [${cams.join(', ') || '无'}] | ROS2=${data.scan_robot?.ros2_rclpy_available}`;
    if (ports.length > 0 && $('sel-robot-driver').value === 'lerobot_so100') {
      $('input-robot-endpoint').value = ports[0];
    }
  } catch (err) {
    $('robot-hw-status').textContent = `扫描失败: ${err}`;
  }
});

$('btn-connect-robot')?.addEventListener('click', () => {
  const driver = $('sel-robot-driver').value;
  const endpoint = $('input-robot-endpoint').value.trim();
  const maxSpeed = parseFloat($('input-robot-speed').value) || 0.18;
  const params = { max_speed_mps: maxSpeed };
  if (driver === 'lerobot_so100') {
    params.port = endpoint;
  } else if (endpoint.includes(':')) {
    const [h, p] = endpoint.split(':');
    params.host = h;
    params.port = parseInt(p, 10) || 9100;
  } else {
    params.host = endpoint;
  }
  $('robot-hw-status').textContent = `⏳ 正在连接 ${driver}...`;
  sendWS({ type: 'connect_robot', driver, params });
});

// Dexterous Hand UI bindings (Inspire RH56 / LEAP Hand / Unitree Dex3 / Sim)
$('sel-dexhand-driver')?.addEventListener('change', (e) => {
  const v = e.target.value;
  if (v === 'inspire_rh56') $('input-dexhand-endpoint').value = '127.0.0.1:9205';
  else if (v === 'leap_hand_dxl') $('input-dexhand-endpoint').value = '127.0.0.1:9205';
  else if (v === 'unitree_dex3_udp') $('input-dexhand-endpoint').value = '127.0.0.1:9205';
});

$('btn-toggle-dexhand-mount')?.addEventListener('click', () => {
  const currentlyMounted = Boolean(latestState?.embodiment?.dexhand?.mounted_on_arm);
  sendWS({ type: 'dexhand_command', command: { mounted_on_arm: !currentlyMounted } });
});

$('btn-connect-dexhand')?.addEventListener('click', () => {
  const driver = $('sel-dexhand-driver').value;
  const endpoint = $('input-dexhand-endpoint').value.trim();
  const params = {};
  if (endpoint.startsWith('/dev/')) {
    params.transport = 'serial';
    params.serial_port = endpoint;
  } else if (endpoint.includes(':')) {
    const [h, p] = endpoint.split(':');
    params.transport = 'udp';
    params.host = h;
    params.port = parseInt(p, 10) || 9205;
  } else if (endpoint) {
    params.transport = 'udp';
    params.host = endpoint;
  }
  $('dexhand-hw-status').textContent = `⏳ 正在连接灵巧手 ${driver}...`;
  sendWS({ type: 'connect_dexhand', driver, params });
});

document.querySelectorAll('.dex-gesture-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    sendWS({ type: 'dexhand_command', command: { mounted_on_arm: true, gesture: btn.dataset.gesture } });
  });
});

// NVIDIA Microduck & Desktop Robot UI bindings
$('sel-desktop-driver')?.addEventListener('change', (e) => {
  const v = e.target.value;
  if (v === 'microduck_udp' || v === 'desktop_pet_udp') $('input-desktop-endpoint').value = '127.0.0.1:9200';
  else if (v === 'reachy_mini_udp') $('input-desktop-endpoint').value = '127.0.0.1:9210';
  else if (v === 'microduck_sts_serial') $('input-desktop-endpoint').value = '/dev/cu.usbmodem0002';
});

$('btn-connect-desktop')?.addEventListener('click', () => {
  const driver = $('sel-desktop-driver').value;
  const endpoint = $('input-desktop-endpoint').value.trim();
  const params = {};
  if (driver === 'microduck_sts_serial' || endpoint.startsWith('/dev/')) {
    params.port = endpoint;
  } else if (endpoint.includes(':')) {
    const [h, p] = endpoint.split(':');
    params.host = h;
    params.port = parseInt(p, 10) || 9200;
  } else if (endpoint) {
    params.host = endpoint;
  }
  $('desktop-hw-status').textContent = `⏳ 正在连接桌面机器人 ${driver}...`;
  sendWS({ type: 'connect_desktop_robot', driver, params });
});

document.querySelectorAll('.duck-act-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const command = { action: btn.dataset.action };
    if (btn.dataset.target) command.target = btn.dataset.target;
    sendWS({ type: 'desktop_robot_command', command });
  });
});

document.querySelectorAll('.duck-color-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const cw = btn.dataset.colorway || 'classic';
    document.querySelectorAll('.duck-color-btn').forEach((b) => b.classList.toggle('active', b === btn));
    if (renderer && typeof renderer.setMicroduckColorway === 'function') {
      renderer.setMicroduckColorway(cw);
    }
    sendWS({ type: 'desktop_robot_command', command: { colorway: cw } });
  });
});

// Unitree Go2 / B2 Quadruped UI bindings
$('btn-connect-quad')?.addEventListener('click', () => {
  const driver = $('sel-quad-driver').value;
  const endpoint = $('input-quad-endpoint').value.trim();
  const params = {};
  if (endpoint.includes(':')) {
    const [h, p] = endpoint.split(':');
    params.host = h;
    params.port = parseInt(p, 10) || 9215;
  } else if (endpoint) {
    params.host = endpoint;
  }
  $('quad-hw-status').textContent = `⏳ 正在连接宇树四足 ${driver}...`;
  sendWS({ type: 'connect_quadruped', driver, params });
});

document.querySelectorAll('.quad-act-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    sendWS({ type: 'quadruped_command', command: { action: btn.dataset.action } });
  });
});

// ------------------------------------------------------------------
// Top Workspace Mode Switcher (3D Studio <-> Online Benchmark Lab)
// ------------------------------------------------------------------
let activeWorkspaceMode = 'studio';

function setWorkspaceMode(mode) {
  activeWorkspaceMode = mode === 'benchmarks' ? 'benchmarks' : 'studio';
  const isBench = activeWorkspaceMode === 'benchmarks';
  $('btn-mode-studio')?.classList.toggle('active', !isBench);
  $('btn-mode-bench')?.classList.toggle('active', isBench);
  $('studio-workspace')?.classList.toggle('hidden', isBench);
  $('studio-demo-bar')?.classList.toggle('hidden', isBench);
  $('bench-workspace')?.classList.toggle('hidden', !isBench);
  if (isBench) {
    benchLab.init();
    setTimeout(() => {
      benchLab.draw3DTrajectory();
      benchLab.drawWaveforms();
    }, 60);
  }
  if (location.hash !== (isBench ? '#benchmarks' : '#studio')) {
    history.replaceState(null, '', isBench ? '#benchmarks' : '#studio');
  }
}

$('btn-mode-studio')?.addEventListener('click', () => setWorkspaceMode('studio'));
$('btn-mode-bench')?.addEventListener('click', () => setWorkspaceMode('benchmarks'));

// ------------------------------------------------------------------
// 3D Canvas Freehand Sketching & Draggable Keyframe Teaching Bindings
// ------------------------------------------------------------------
function syncTeachToolbarUI(info) {
  const count = (info.waypoints || []).length;
  const cntEl = $('teach-pt-count');
  if (cntEl) cntEl.textContent = String(count);

  const planeBtn = $('btn-teach-plane');
  if (planeBtn) planeBtn.textContent = info.plane === 'xz' ? '平面:XZ竖直' : '平面:XY水平';

  const zLbl = $('teach-z-label');
  if (zLbl) zLbl.textContent = `Z=${Number(info.heightZ || 0.24).toFixed(2)}m`;

  const hintEl = $('hud-canvas-hint');
  if (hintEl) {
    if (info.mode === 'sketch') {
      hintEl.textContent = `✏️ 3D 手绘模式（${info.plane.toUpperCase()}）：按住左键直接画路径 · 右键旋转视角 · 已采样 ${count} 点`;
    } else if (info.mode === 'keyframe') {
      hintEl.textContent = `📍 关键帧示教（${info.plane.toUpperCase()}）：左键点空白插点 · 拖球调 XY · Shift+拖球调高度 Z · 已设 ${count} 帧`;
    } else {
      hintEl.textContent = '左键拖空白旋转 · 右键平移 · 滚轮缩放 · 左键直拖物体扰动（切至✏️手绘/📍关键帧可直接在3D画布示教）';
    }
  }

  const sel = info.selected;
  const gripBtn = $('btn-teach-kf-grip');
  const pushBtn = $('btn-teach-kf-push');
  const delBtn = $('btn-teach-kf-del');
  const showSel = Boolean(sel && count > 0);
  if (gripBtn) {
    gripBtn.classList.toggle('hidden', !showSel);
    if (sel) gripBtn.textContent = (sel.gripper ?? 1.0) < 0.4 ? '夹爪:🔴闭' : '夹爪:🟢开';
  }
  if (pushBtn) {
    pushBtn.classList.toggle('hidden', !showSel);
    if (sel) pushBtn.textContent = sel.push_contact ? '推触:👉开' : '推触:关';
  }
  if (delBtn) delBtn.classList.toggle('hidden', !showSel);

  // Sync live 3D trajectory JSON into Open-Motion Composer textarea!
  const jsonBox = $('input-open-motion-json');
  if (jsonBox && count > 0) {
    const program = [
      {
        name: 'execute_trajectory',
        args: {
          label: info.mode === 'sketch' ? `3D手绘轨迹 (${count}点)` : `3D关键帧示教 (${count}帧)`,
          waypoints: info.waypoints,
          repeat: 1,
        },
      },
    ];
    jsonBox.value = JSON.stringify(program, null, 2);
  }
}

renderer.onTeachChange = syncTeachToolbarUI;

document.querySelectorAll('[data-teach-mode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const mode = btn.getAttribute('data-teach-mode') || 'orbit';
    document.querySelectorAll('[data-teach-mode]').forEach((b) => b.classList.toggle('active', b === btn));
    renderer.setTeachMode(mode);
  });
});

$('btn-teach-plane')?.addEventListener('click', () => {
  renderer.setTeachPlane(renderer.teachPlane === 'xy' ? 'xz' : 'xy');
});

$('rng-teach-z')?.addEventListener('input', (e) => {
  renderer.setTeachHeight(parseFloat(e.target.value));
});

$('btn-teach-sample-ee')?.addEventListener('click', () => {
  if (renderer.teachMode === 'orbit') {
    document.querySelectorAll('[data-teach-mode]').forEach((b) => b.classList.toggle('active', b.getAttribute('data-teach-mode') === 'keyframe'));
    renderer.setTeachMode('keyframe');
  }
  renderer.addCurrentEEKeyframe();
});

$('btn-teach-kf-grip')?.addEventListener('click', () => {
  const idx = renderer.selectedTeachIdx;
  if (idx >= 0 && idx < renderer.teachWaypoints.length) {
    const cur = renderer.teachWaypoints[idx].gripper ?? 1.0;
    renderer.updateSelectedKeyframe({ gripper: cur < 0.4 ? 1.0 : 0.0 });
  }
});

$('btn-teach-kf-push')?.addEventListener('click', () => {
  const idx = renderer.selectedTeachIdx;
  if (idx >= 0 && idx < renderer.teachWaypoints.length) {
    const cur = Boolean(renderer.teachWaypoints[idx].push_contact);
    renderer.updateSelectedKeyframe({ push_contact: !cur });
  }
});

$('btn-teach-kf-del')?.addEventListener('click', () => {
  renderer.deleteSelectedKeyframe();
});

$('btn-teach-clear')?.addEventListener('click', () => {
  renderer.clearTeachPath();
});

$('btn-teach-run')?.addEventListener('click', async () => {
  const wps = renderer.getTeachWaypoints();
  const statusEl = $('open-motion-status');
  if (!wps.length) {
    if (statusEl) statusEl.textContent = '⚠ 请先切换至「✏️ 手绘路径」或「📍 关键帧」在 3D 画布绘制轨迹';
    return;
  }
  const label = renderer.teachMode === 'sketch' ? `3D手绘路径(${wps.length}点)` : `3D关键帧示教(${wps.length}帧)`;
  const r = await fetch('/v1/skills/execute', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      label,
      skills: [{ name: 'execute_trajectory', args: { label, waypoints: wps, repeat: 1 } }],
    }),
  });
  const data = await r.json();
  if (statusEl) statusEl.textContent = data.ok ? `✅ ${data.reply}` : `❌ ${data.reply || '执行失败'}`;
});

$('btn-teach-save')?.addEventListener('click', async () => {
  const wps = renderer.getTeachWaypoints();
  const statusEl = $('open-motion-status');
  if (!wps.length) {
    if (statusEl) statusEl.textContent = '⚠ 3D 画布中还没有轨迹点，请先手绘或放置关键帧';
    return;
  }
  let name = ($('input-custom-skill-name')?.value || '').trim();
  if (!name) {
    name = (window.prompt('请输入要保存的 3D 示教技能名称（保存后可直接语音触发）：', '手绘示教动作') || '').trim();
    if (!name) return;
    if ($('input-custom-skill-name')) $('input-custom-skill-name').value = name;
  }
  const r = await fetch('/v1/skills/custom', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name,
      description: `3D 画布手绘/关键帧示教（${wps.length} 关键帧，${renderer.teachPlane.toUpperCase()} 平面）`,
      skills: [{ name: 'execute_trajectory', args: { label: name, waypoints: wps, repeat: 1 } }],
    }),
  });
  const data = await r.json();
  if (data.ok) {
    renderCustomSkills(data.custom_skills || []);
    if (statusEl) statusEl.textContent = `✅ 已保存 3D 示教技能「${name}」（${wps.length} 帧），直接说出「${name}」即可复现！`;
  } else if (statusEl) {
    statusEl.textContent = `❌ 保存失败：${data.error || ''}`;
  }
});

// Open-Motion Studio Composer & Custom Skill Persistence bindings
$('btn-save-last-skill')?.addEventListener('click', async () => {
  const name = ($('input-custom-skill-name')?.value || '').trim();
  const statusEl = $('open-motion-status');
  if (!name) {
    if (statusEl) statusEl.textContent = '⚠ 请先输入自定义技能名称（如：迎宾舞）';
    return;
  }
  const r = await fetch('/v1/skills/custom', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, from_last: true }),
  });
  const data = await r.json();
  if (data.ok) {
    renderCustomSkills(data.custom_skills || []);
    if (statusEl) statusEl.textContent = `✅ 已保存自定义技能「${name}」，之后直接说「${name}」即可复现！`;
  } else if (statusEl) {
    statusEl.textContent = `❌ 保存失败：${data.error || '请先执行至少一个动作'}`;
  }
});

$('btn-run-open-motion')?.addEventListener('click', async () => {
  const statusEl = $('open-motion-status');
  try {
    const specs = JSON.parse($('input-open-motion-json')?.value || '[]');
    const r = await fetch('/v1/skills/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ skills: Array.isArray(specs) ? specs : [specs], label: 'UI 开放动作程序' }),
    });
    const data = await r.json();
    if (statusEl) statusEl.textContent = data.ok ? `✅ ${data.reply}` : `❌ ${data.reply || '执行失败'}`;
  } catch (err) {
    if (statusEl) statusEl.textContent = `❌ JSON 格式错误：${err.message}`;
  }
});

$('btn-save-open-motion')?.addEventListener('click', async () => {
  const name = ($('input-custom-skill-name')?.value || '').trim();
  const statusEl = $('open-motion-status');
  if (!name) {
    if (statusEl) statusEl.textContent = '⚠ 请先填写技能名称再保存 JSON 动作';
    return;
  }
  try {
    const specs = JSON.parse($('input-open-motion-json')?.value || '[]');
    const r = await fetch('/v1/skills/custom', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, skills: Array.isArray(specs) ? specs : [specs] }),
    });
    const data = await r.json();
    if (data.ok) {
      renderCustomSkills(data.custom_skills || []);
      if (statusEl) statusEl.textContent = `✅ 已保存 JSON 技能「${name}」！`;
    } else if (statusEl) {
      statusEl.textContent = `❌ 保存失败：${data.error || ''}`;
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = `❌ JSON 格式错误：${err.message}`;
  }
});

connectWS();
startVisionStreamLoop();
refreshCustomSkills();
if (location.hash === '#benchmarks') {
  setWorkspaceMode('benchmarks');
} else {
  // Preload catalog in background so counts are fresh
  benchLab.init();
}
