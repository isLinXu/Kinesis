# Kinesis Full-Duplex Voice Input & Output Verification Report

> **Overall Pass Rate**: **25/26 (96.2%)** · Real local ASR (`Earlybird-29M` 4-bit + `Faster-Whisper` int8) + Real local 16 kHz TTS (`macOS say` Tingting/Samantha) + Live `/ws` 25 Hz closed-loop RUA.
> **Raw Data**: [`benchmarks/results/voice_duplex_benchmark.json`](./results/voice_duplex_benchmark.json)

## Pillar Summary

| Pillar | Scope | Passed | Pass Rate |
| :--- | :--- | :---: | :---: |
| **V1_vad_acoustic** | Acoustic Adaptive VAD, 320 ms Pre-Roll, Click/Bleed Guard & Smart Endpointing | `5/5` | **`100.0%`** |
| **V2_live_asr_ws** | Live `/ws` Real-Audio Streaming (Earlybird EN, Faster-Whisper ZH, Hybrid, Continuous VAD) | `5/6` | **`83.3%`** |
| **V3_negation_echo** | Negation-Safe Confidence Gating & Self-TTS Acoustic Echo Suppression | `5/5` | **`100.0%`** |
| **V4_barge_in_output** | Full-Duplex Barge-In (<20 ms Cancel), `gen_id` Race Immunity & Priority Politeness | `4/4` | **`100.0%`** |
| **V5_concurrent_output** | Mid-Task Concurrent Q&A, Cross-Embodiment Multiplexing & Spoken Normalization | `3/3` | **`100.0%`** |
| **V6_tts_output** | Local 16 kHz TTS Output (`/v1/tts`), WebAudio WS Push & Acoustic Round-Trip | `3/3` | **`100.0%`** |

## Detailed Scenario Results

| ID | Status | Scenario | Latency | Verified Evidence |
| :---: | :---: | :--- | :---: | :--- |
| `V1.1` | **PASS** | 320 ms Pre-Roll Ring Buffer (Zero Onset Clipping) | `2.65 ms` | onset_burst=400ms (contains soft consonant before loud vowel) |
| `V1.2` | **PASS** | Dynamic Noise-Floor Adaptation (Stationary 0.022 RMS Noise + 10 dB Speech) | `198.68 ms` | false_starts_on_fan=0, speech_detected=True, noise_floor_db=-31.7 |
| `V1.3` | **PASS** | Single-Frame Impulsive Click Rejection During Active TTS | `13.1 ms` | click_ev=silence, after_ev=silence, double_talk_rejections=1 |
| `V1.4` | **PASS** | Double-Talk Guard (Reject Speaker Bleed, Pass Human Barge-In <=120 ms) | `9.45 ms` | bleed_triggered=False, human_barge_triggered=True in 80ms |
| `V1.5` | **PASS** | Adaptive Smart Endpointing (Short Command Fast Flush vs Multi-Clause) | `64.06 ms` | fast=560ms (silence_fast), normal=880ms (silence_normal), saved=320ms |
| `V2.1` | **PASS** | Earlybird-29M EN Live WS Streaming + Pre-Attend + Physical Pick-Place | `1207.3 ms` | text='Pick up the red mug and put it on coaster B.', intent=NEW_TASK, pre_attend=True, step=24.1ms/80ms, placed=True |
| `V2.2` | **PASS** | Earlybird-29M EN Live Mid-Motion E-Stop over /ws | `209.9 ms` | text='Stop', partial_stop=True, final_stop=True, estop=True |
| `V2.3` | **PASS** | Faster-Whisper ZH Live Streaming Partials + Normalized Pick-Place | `3118.1 ms` | text='把红色马克杯放到B区杯垫。', partials=4, intent=NEW_TASK, placed=True |
| `V2.4` | **PASS** | Faster-Whisper ZH Live Mid-Sentence E-Stop over /ws | `1291.2 ms` | text='急停，立刻停下来，。', partial_stop=True, final_stop=True, estop=True |
| `V2.5` | **FAIL** | Hybrid Bilingual Auto-Routing (Seamless EN + ZH on Single Stream) | `8307.6 ms` | EN[hybrid(faster_whisper)]='Hey MicroDark, say hello.'(ok=False) | ZH[hybrid(faster_whisper)]='把蓝色方块放到C区回收盒。'(ok=True) |
| `V2.6` | **PASS** | Server-Side Continuous Raw PCM16 VAD Auto-Onset & Auto-Endpoint | `806.2 ms` | auto_text='你现在抓的是什么?', intent=READ_ONLY_QA, vad_snr=-7.5dB |
| `V3.1` | **PASS** | Low-Conf Negation Guard ('don't'[0.22] + 'stop'[0.92] != E-Stop) | `2443.36 ms` | gated='don't stop keep moving', trigger=None, estop=False, busy=True |
| `V3.2` | **PASS** | Chinese Negated-Stop Streaming Partial Guard ('别停下手里的活') | `0.09 ms` | trigger=None, estop=False, busy=True |
| `V3.3` | **PASS** | Lookahead Guess Stop-Word Immunity (Guesses Never Trigger E-Stop) | `0.06 ms` | gated='move the mug', trigger=None |
| `V3.4` | **PASS** | Self-TTS Acoustic Echo Suppression (Prevents Self-E-Stop Loop) | `30.44 ms` | partial=SELF_ECHO_SUPPRESSED, final=SELF_ECHO_SUPPRESSED, suppressed=2 |
| `V3.5` | **PASS** | Genuine User E-Stop Cuts Through Active Robot Q&A Speech | `92.23 ms` | intent=HARD_STOP, estop=True |
| `V4.1` | **PASS** | Live WS VAD Barge-In TTS Cancellation (<20 ms Backend, <100 ms WS RTT) | `0.36 ms` | ws_rtt=0.36ms, backend_cancel=0.003ms, gen=17->18 |
| `V4.2` | **PASS** | Stale tts_finished(old_gen_id) Race Condition Immunity | `9.74 ms` | old_gen=19 rejected(stale=True), new_gen=21 accepted=True |
| `V4.3` | **PASS** | Mid-Motion Voice Barge-In Redirect (Cancel TTS + Safe Target Switch) | `11296.5 ms` | blue_zone=recycle_c, barge_in=1, tts_cancels=1 |
| `V4.4` | **PASS** | Full-Duplex Politeness (Defer Ambient During User Speech + Critical Preempt) | `21.64 ms` | deferred_while_vad=1, flushed_after_vad=1, critical_preempt_cancel=True |
| `V5.1` | **PASS** | Mid-Task Concurrent Q&A + Clean Spoken Output + Undisturbed Placement | `948.13 ms` | intent=READ_ONLY_QA, chunks=5, clean_spoken=True, red_zone=coaster_b |
| `V5.2` | **PASS** | Cross-Embodiment Voice Multiplexing + Telemetry Spoken Normalization | `68.6 ms` | duck=DESKTOP_ROBOT_CMD, go2_qa=READ_ONLY_QA, arm_busy=True, spoken='宇树机器狗（Unitree Go2 (12-DOF Official CAD)）当前处于idle...' |
| `V5.3` | **PASS** | Streaming Clause Chunking (Low-TTFA First Chunk + Auto ZH/EN Detection) | `0.12 ms` | zh_chunks=4(c0=16ch, zh-CN), en_chunks=2(c0=21ch, en-US) |
| `V6.1` | **PASS** | POST /v1/tts Local 16 kHz ZH/EN Audio Synthesis + LRU Cache + Telemetry | `3016.7 ms` | ZH cold=1451.71ms/warm=0.01ms (3.942s), EN cold=1536.62ms (3.168s) |
| `V6.2` | **PASS** | Live WS Server-Side WebAudio WAV Chunk Push (/v1/config Hot-Swap) | `1426.6 ms` | ws_tts_chunks=1, embedded_wav=True, delivery=tts_audio_chunk, first_text='Microduck 抬头张合鸭嘴打招呼（Quack!）' |
| `V6.3` | **PASS** | Acoustic Round-Trip Intelligibility (RUA TTS Output -> Local ASR Verification) | `435.9 ms` | ZH_back='一将红色马克杯安全放置到B区杯垫。'(4/4) | EN_back='Emergency stop engaged, holding the red mug safely.'(4/4) |
