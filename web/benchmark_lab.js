/**
 * Kinesis Online Benchmark Lab — Interactive Visual Verifier for All 99 Official MuJoCo Benchmarks.
 *
 * Features:
 * - Explorer across all 4 official ecosystems (LIBERO 40, robosuite 4, Meta-World MT50, Gymnasium-Robotics 5)
 * - Live real-time MuJoCo Dual-View camera streaming (Exo + Wrist / Second Cam) over WebSocket
 * - Interactive 3D Trajectory Visualizer (orbit + zoom + Top/Side/3D presets + JEPA rollout + Phase coloring)
 * - Full step-by-step timeline scrubber, Play/Pause/Step-Frame playback, and synchronized telemetry waveforms
 * - Single-task live execution, suite batch queue execution, and instant cached trajectory replay
 */

const PHASE_COLORS = {
  approach: '#38bdf8',
  init: '#38bdf8',
  reach: '#38bdf8',
  descend: '#f59e0b',
  grasp: '#a855f7',
  close: '#a855f7',
  grasp_handle: '#a855f7',
  engage: '#a855f7',
  lift: '#10b981',
  transit: '#22d3ee',
  carry: '#10b981',
  push: '#10b981',
  strike: '#f43f5e',
  pull: '#f43f5e',
  move: '#10b981',
  actuate: '#f43f5e',
  press: '#f43f5e',
  place: '#84cc16',
  release: '#4ade80',
  final: '#4ade80',
};

function phaseColor(p) {
  return PHASE_COLORS[String(p || '').toLowerCase()] || '#60a5fa';
}

function escapeHtml(s) {
  return String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;');
}

export class BenchmarkLabController {
  constructor(sendWS) {
    this.sendWS = sendWS;
    this.catalog = null;
    this.tasks = [];
    this.suiteFilter = 'all';
    this.statusFilter = 'all';
    this.searchQuery = '';

    // Active loaded / streaming trajectory state
    this.activeKey = '';
    this.activeMeta = null;
    this.steps = [];
    this.playIdx = 0;
    this.isLiveStreaming = false;
    this.isPlaying = false;
    this.loopPlayback = true;
    this.playbackSpeed = 1.0;
    this.playTimer = null;
    this.runnerStatus = { running: false, batch_total: 0, batch_done: 0 };

    // 3D Orbit Camera State for interactive trajectory viewer
    this.camYaw = 0.72;
    this.camPitch = 0.48;
    this.camZoom = 1.0;
    this.camPreset = '3d';
    this._dragging = false;
    this._dragLast = null;

    this._bound = false;
  }

  init() {
    if (this._bound) return;
    this._bound = true;
    this._bindUI();
    this._bind3DInteractions();
    this.refreshCatalog(true);
    this.loadJepaAblation();
  }

  _el(id) {
    return document.getElementById(id);
  }

  _bindUI() {
    // Ecosystem filter pills
    document.querySelectorAll('.bench-suite-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.bench-suite-pill').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.suiteFilter = btn.dataset.suite || 'all';
        this.renderTaskList();
      });
    });

    // Status filter pills
    document.querySelectorAll('.bench-status-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.bench-status-pill').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.statusFilter = btn.dataset.status || 'all';
        this.renderTaskList();
      });
    });

    // Search input
    this._el('bench-search')?.addEventListener('input', (e) => {
      this.searchQuery = e.target.value.trim().toLowerCase();
      this.renderTaskList();
    });

    // Batch Run Filtered / Stop / Rerun Active
    this._el('btn-bench-run-batch')?.addEventListener('click', () => this.runFilteredBatch());
    this._el('btn-bench-stop')?.addEventListener('click', () => this.stopRunner());
    this._el('btn-bench-stop-top')?.addEventListener('click', () => this.stopRunner());
    this._el('btn-bench-rerun')?.addEventListener('click', () => {
      if (!this.activeMeta) return;
      this.runTask(this.activeMeta.suite, this.activeMeta.task);
    });
    this._el('btn-test-jepa-v2')?.addEventListener('click', () => this.runJepaV2Probe());

    // Playback Deck Controls
    this._el('btn-pb-first')?.addEventListener('click', () => { this.pause(); this.seekTo(0); });
    this._el('btn-pb-prev')?.addEventListener('click', () => { this.pause(); this.seekTo(this.playIdx - 1); });
    this._el('btn-pb-toggle')?.addEventListener('click', () => this.togglePlay());
    this._el('btn-pb-next')?.addEventListener('click', () => { this.pause(); this.seekTo(this.playIdx + 1); });
    this._el('btn-pb-last')?.addEventListener('click', () => { this.pause(); this.seekTo(this.steps.length - 1); });

    this._el('sel-pb-speed')?.addEventListener('change', (e) => {
      this.playbackSpeed = parseFloat(e.target.value) || 1.0;
      if (this.isPlaying) {
        this.pause();
        this.play();
      }
    });

    this._el('chk-pb-loop')?.addEventListener('change', (e) => {
      this.loopPlayback = !!e.target.checked;
    });

    this._el('bench-scrubber')?.addEventListener('input', (e) => {
      this.pause();
      this.seekTo(parseInt(e.target.value, 10) || 0);
    });

    // 3D Projection View Presets
    document.querySelectorAll('.traj-view-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.traj-view-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const v = btn.dataset.view;
        this.camPreset = v;
        if (v === '3d') { this.camYaw = 0.72; this.camPitch = 0.48; this.camZoom = 1.0; }
        else if (v === 'top') { this.camYaw = 0.0; this.camPitch = 1.54; this.camZoom = 1.08; }
        else if (v === 'side') { this.camYaw = 0.0; this.camPitch = 0.03; this.camZoom = 1.08; }
        else if (v === 'front') { this.camYaw = Math.PI / 2; this.camPitch = 0.03; this.camZoom = 1.08; }
        this.draw3DTrajectory();
      });
    });

    window.addEventListener('resize', () => {
      if (this.steps.length > 0) {
        this.draw3DTrajectory();
        this.drawWaveforms();
      }
    });
  }

  _bind3DInteractions() {
    const canvas = this._el('bench-traj-3d');
    if (!canvas) return;
    canvas.addEventListener('mousedown', (e) => {
      this._dragging = true;
      this._dragLast = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener('mouseup', () => { this._dragging = false; });
    window.addEventListener('mousemove', (e) => {
      if (!this._dragging || !this._dragLast) return;
      const dx = e.clientX - this._dragLast.x;
      const dy = e.clientY - this._dragLast.y;
      this._dragLast = { x: e.clientX, y: e.clientY };
      this.camYaw -= dx * 0.01;
      this.camPitch = Math.max(-0.2, Math.min(1.55, this.camPitch + dy * 0.01));
      this.draw3DTrajectory();
    });
    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.camZoom = Math.max(0.55, Math.min(2.6, this.camZoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      this.draw3DTrajectory();
    }, { passive: false });
  }

  async refreshCatalog(autoLoadFirst = false) {
    try {
      const resp = await fetch('/v1/benchmarks/catalog');
      if (!resp.ok) return;
      const data = await resp.json();
      this.catalog = data;
      this.tasks = data.tasks || [];
      this.runnerStatus = data.runner || this.runnerStatus;
      this._updateSuiteBadges();
      this.renderTaskList();
      this._updateRunnerControls();

      if (autoLoadFirst && !this.activeKey && this.tasks.length > 0) {
        const cached = this.tasks.find((t) => t.has_trajectory) || this.tasks[0];
        if (cached.has_trajectory) {
          this.loadTrajectory(cached.key, cached);
        } else {
          this._showTaskPreview(cached);
        }
      }
    } catch (err) {
      console.error('Failed to load benchmark catalog:', err);
    }
  }

  async loadJepaAblation() {
    const el = this._el('jepa-ablation-table');
    const metaEl = this._el('jepa-ablation-meta');
    if (!el) return;
    try {
      const resp = await fetch('/v1/jepa/benchmark');
      if (!resp.ok) {
        el.innerHTML = '<div class="mono-dim">尚未生成 JEPA 消融结果，请运行 jepa_lab/train_and_eval.py</div>';
        return;
      }
      const data = await resp.json();
      const ds = data.dataset || {};
      if (metaEl) {
        metaEl.textContent = `${String(data.device || 'mps').toUpperCase()} · ${ds.total_frames || 0} 帧 · ${ds.train_windows || 0}/${ds.val_windows || 0} 窗`;
      }
      const order = ['m0_online_linear', 'm1_roll_jepa', 'm2_open_solved_ztcta', 'm3_kinesis_jepa_v2'];
      const rows = order
        .map((k) => data.models?.[k])
        .filter(Boolean)
        .map((m) => {
          const isBest = m.key === data.recommended_production;
          const shortName = m.key === 'm0_online_linear'
            ? 'M0 现基线'
            : m.key === 'm1_roll_jepa'
              ? 'M1 Roll-JEPA'
              : m.key === 'm2_open_solved_ztcta'
                ? 'M2 ZT-CTA'
                : '★ M3 JEPA-v2';
          return `<tr class="${isBest ? 'jepa-row-best' : ''}">
            <td>${escapeHtml(shortName)}</td>
            <td>${m.rollout_cos?.['t+16'] ?? '--'}</td>
            <td>${m.effective_rank ?? '--'}</td>
            <td>${m.val_action_mae ?? '--'}</td>
            <td>${m.surprise_auc ?? '--'}</td>
            <td>${m.verb_reversal_acc_pct ?? '--'}%</td>
            <td>${m.pure_visual_sr_pct ?? '--'}%</td>
            <td>${m.infer_ms ?? '--'}ms</td>
          </tr>`;
        })
        .join('');
      el.innerHTML = `<table class="jepa-cmp-tbl">
        <thead>
          <tr><th>模型</th><th>16步cos</th><th>EffRank</th><th>ActMAE</th><th>异常AUC</th><th>动词反转</th><th>纯视觉SR</th><th>耗时</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`;
    } catch (err) {
      el.innerHTML = `<div class="mono-dim">加载失败: ${escapeHtml(err.message || err)}</div>`;
    }
  }

  async runJepaV2Probe() {
    const outEl = this._el('jepa-v2-probe-out');
    const a = this._el('input-jepa-verb-a')?.value?.trim() || 'push the arm toward the left side';
    const b = this._el('input-jepa-verb-b')?.value?.trim() || 'pull the arm toward the right side';
    if (outEl) outEl.textContent = '⏳ 正在 MPS 实时推理 Kinesis-JEPA v2...';
    try {
      const resp = await fetch('/v1/jepa/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ instruction: a, opposite_instruction: b }),
      });
      const res = await resp.json();
      if (res.ok && outEl) {
        outEl.textContent = `✓ (${res.inference_ms}ms) 正反向切空间余弦=${res.opposite_tangent_cos} | 16步Rollout对齐=${res.rollout_goal_cos} | 首步动作=[${(res.first_action_7d || []).slice(0, 3).join(', ')}]`;
      } else if (outEl) {
        outEl.textContent = `⚠ ${res.error || '模型未就绪'}`;
      }
    } catch (err) {
      if (outEl) outEl.textContent = `⚠ 请求失败: ${err.message || err}`;
    }
  }

  _updateSuiteBadges() {
    if (!this.catalog) return;
    const stats = this.catalog.suite_stats || {};
    const total = this.catalog.total_tasks || 0;
    const cached = this.catalog.cached_trajectories || 0;
    const passed = this.tasks.filter((t) => t.status === 'PASS').length;

    const elTotal = this._el('bench-kpi-total');
    if (elTotal) elTotal.textContent = `${total} 任务 · ${passed} PASS · ${cached} 轨迹`;

    const setBadge = (id, text) => {
      const el = this._el(id);
      if (el) el.textContent = text;
    };
    setBadge('cnt-all', String(total));
    setBadge('cnt-libero', `${stats.libero?.total ?? 40} · ${stats.libero?.sr_pct ?? 0}%`);
    setBadge('cnt-robosuite', `${stats.robosuite?.total ?? 4} · ${stats.robosuite?.sr_pct ?? 0}%`);
    setBadge('cnt-metaworld', `${stats.metaworld?.total ?? 50} · ${stats.metaworld?.sr_pct ?? 0}%`);
    setBadge('cnt-gym', `${stats.gymnasium_robotics?.total ?? 5} · ${stats.gymnasium_robotics?.sr_pct ?? 0}%`);
  }

  getFilteredTasks() {
    return this.tasks.filter((t) => {
      if (this.suiteFilter !== 'all' && t.suite !== this.suiteFilter) return false;
      if (this.statusFilter === 'pass' && t.status !== 'PASS') return false;
      if (this.statusFilter === 'fail' && t.status !== 'FAIL') return false;
      if (this.statusFilter === 'cached' && !t.has_trajectory) return false;
      if (this.searchQuery) {
        const hay = `${t.label} ${t.task} ${t.subsuite} ${t.language} ${t.robot}`.toLowerCase();
        if (!hay.includes(this.searchQuery)) return false;
      }
      return true;
    });
  }

  renderTaskList() {
    const container = this._el('bench-task-list');
    if (!container) return;
    const list = this.getFilteredTasks();
    const countEl = this._el('bench-filtered-count');
    if (countEl) countEl.textContent = `显示 ${list.length} / ${this.tasks.length} 个官方任务`;

    if (list.length === 0) {
      container.innerHTML = '<div class="bench-empty-list">没有匹配当前筛选条件的官方任务</div>';
      return;
    }

    container.innerHTML = list.map((t) => {
      const isSelected = t.key === this.activeKey;
      const isRunningThis = this.runnerStatus.running && this.runnerStatus.active_key === t.key;
      const liveRes = t.live_last;
      const srBadge = t.status === 'PASS'
        ? `<span class="b-badge b-pass">${t.sr_pct}% PASS</span>`
        : `<span class="b-badge b-fail">0% FAIL</span>`;
      const trajBadge = t.has_trajectory
        ? `<span class="b-badge b-traj" title="点击即可回放完整轨迹与双视角录屏">🎬 轨迹</span>`
        : '';
      const liveBadge = isRunningThis
        ? `<span class="b-badge b-live">● LIVE</span>`
        : (liveRes ? `<span class="b-badge ${liveRes.success ? 'b-pass' : 'b-warn'}">${liveRes.success ? '实测✓' : '实测✗'} ${liveRes.total_steps}步</span>` : '');

      return `
        <div class="bench-item ${isSelected ? 'selected' : ''} ${isRunningThis ? 'running' : ''}" data-key="${escapeHtml(t.key)}" data-suite="${escapeHtml(t.suite)}" data-task="${escapeHtml(t.task)}">
          <div class="bench-item-top">
            <span class="b-suite-tag b-suite-${escapeHtml(t.suite)}">${escapeHtml(t.subsuite)}</span>
            <span class="bench-item-title">${escapeHtml(t.label)}</span>
          </div>
          <div class="bench-item-lang">${escapeHtml(t.language)}</div>
          <div class="bench-item-foot">
            <div class="bench-item-badges">${srBadge}${trajBadge}${liveBadge}</div>
            <button class="btn-run-one" data-suite="${escapeHtml(t.suite)}" data-task="${escapeHtml(t.task)}" title="调用真实 MuJoCo 物理引擎在线运行并实时流式渲染">▶ 实测</button>
          </div>
        </div>
      `;
    }).join('');

    container.querySelectorAll('.bench-item').forEach((card) => {
      card.addEventListener('click', (e) => {
        if (e.target.closest('.btn-run-one')) return;
        const key = card.dataset.key;
        const taskObj = this.tasks.find((x) => x.key === key);
        if (!taskObj) return;
        if (taskObj.has_trajectory) {
          this.loadTrajectory(key, taskObj);
        } else {
          this._showTaskPreview(taskObj);
        }
      });
    });

    container.querySelectorAll('.btn-run-one').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        this.runTask(btn.dataset.suite, btn.dataset.task);
      });
    });
  }

  _selectedEpisode() {
    return parseInt(this._el('sel-bench-episode')?.value || '0', 10) || 0;
  }

  runTask(suite, task) {
    this.pause();
    const episode = this._selectedEpisode();
    const frameStride = suite === 'gymnasium_robotics' && !task.startsWith('FrankaKitchen') ? 1 : 2;
    this.sendWS({
      type: 'bench_run',
      suite,
      task,
      episode,
      size: 256,
      frame_stride: frameStride,
      pace_ms: 25,
    });
    const banner = this._el('bench-stage-status');
    if (banner) {
      banner.textContent = `⏳ 正在启动真实 MuJoCo 引擎: ${suite} / ${task} (Ep ${episode})...`;
      banner.className = 'bench-verdict verdict-live';
    }
  }

  runFilteredBatch() {
    const filtered = this.getFilteredTasks();
    if (filtered.length === 0) return;
    const ep = this._selectedEpisode();
    // Cap instant UI batch warning? Actually allow running all filtered cleanly!
    const items = filtered.map((t) => ({ suite: t.suite, task: t.task, episode: ep }));
    this.pause();
    this.sendWS({
      type: 'bench_run_batch',
      items,
      size: 256,
      frame_stride: 2,
      pace_ms: 15,
    });
  }

  stopRunner() {
    this.sendWS({ type: 'bench_stop' });
  }

  async loadTrajectory(key, taskObj = null) {
    this.pause();
    this.isLiveStreaming = false;
    this.activeKey = key;
    this.renderTaskList();
    try {
      const resp = await fetch(`/v1/benchmarks/trajectory?key=${encodeURIComponent(key)}`);
      if (!resp.ok) {
        if (taskObj) this._showTaskPreview(taskObj);
        return;
      }
      const bundle = await resp.json();
      this.activeMeta = bundle.meta || taskObj;
      this.steps = bundle.steps || [];
      this.playIdx = Math.max(0, this.steps.length - 1);
      this._renderActiveMetaHeader(false);
      this._updateScrubberRange();
      this._renderPhaseBreakdown();
      this.seekTo(0);
      this.play();
    } catch (err) {
      console.error('Failed to load trajectory:', err);
    }
  }

  _showTaskPreview(taskObj) {
    this.pause();
    this.isLiveStreaming = false;
    this.activeKey = taskObj.key;
    this.activeMeta = {
      suite: taskObj.suite,
      task: taskObj.task,
      key: taskObj.key,
      label: taskObj.label,
      language: taskObj.language,
      robot: taskObj.robot,
      exo_cam: taskObj.suite === 'metaworld' ? 'corner2' : (taskObj.suite === 'gymnasium_robotics' ? 'external_camera_0' : 'agentview'),
      wrist_cam: taskObj.suite === 'metaworld' ? 'gripperPOV' : (taskObj.suite === 'gymnasium_robotics' ? 'gripper_camera_rgb' : 'robot0_eye_in_hand'),
      success: taskObj.status === 'PASS',
      total_steps: 0,
      preview_only: true,
    };
    this.steps = [];
    this.playIdx = 0;
    this.renderTaskList();
    this._renderActiveMetaHeader(false);
    this._updateScrubberRange();
    this._renderPhaseBreakdown();
    this._clearViewportsForPreview(taskObj);
  }

  _clearViewportsForPreview(taskObj) {
    const exoImg = this._el('bench-img-exo');
    const wrImg = this._el('bench-img-wrist');
    if (exoImg) exoImg.removeAttribute('src');
    if (wrImg) wrImg.removeAttribute('src');
    this._el('bench-exo-empty')?.classList.remove('hidden');
    this._el('bench-wrist-empty')?.classList.remove('hidden');
    const emptyMsg = this._el('bench-exo-empty-txt');
    if (emptyMsg) {
      emptyMsg.textContent = `尚未录制「${taskObj.label}」轨迹 — 点击上方或左侧「▶ 实测」立即启动真 MuJoCo 在线执行并可视化双视角轨迹！`;
    }
    this.draw3DTrajectory();
    this.drawWaveforms();
  }

  // ------------------------------------------------------------------
  // Live WebSocket Event Handler (called from app.js)
  // ------------------------------------------------------------------
  handleWSMessage(msg) {
    const t = msg.type;
    if (t === 'bench_status') {
      this.runnerStatus = msg.runner || this.runnerStatus;
      if (!this.runnerStatus.running) {
        this.isLiveStreaming = false;
      }
      this._updateRunnerControls();
      this.renderTaskList();
      return true;
    }

    if (t === 'bench_batch_progress') {
      this.runnerStatus.running = true;
      this.runnerStatus.active_key = msg.key || '';
      this.runnerStatus.batch_done = msg.index || 0;
      this.runnerStatus.batch_total = msg.total || 1;
      this._updateRunnerControls();
      this.renderTaskList();
      return true;
    }

    if (t === 'bench_start') {
      this.pause();
      const meta = msg.meta || {};
      this.activeMeta = meta;
      this.activeKey = meta.key || '';
      this.steps = [];
      this.playIdx = 0;
      this.isLiveStreaming = true;
      this.runnerStatus.running = true;
      this.runnerStatus.active_key = this.activeKey;
      this._renderActiveMetaHeader(true);
      this._updateScrubberRange();
      this._renderPhaseBreakdown();
      this._updateRunnerControls();
      this.renderTaskList();
      return true;
    }

    if (t === 'bench_step') {
      const sd = msg.step_data;
      if (!sd) return true;
      this.steps.push(sd);
      this.playIdx = this.steps.length - 1;
      this._updateScrubberRange();
      this._renderStepFrame(this.playIdx);
      if (this.steps.length % 4 === 1 || sd.success) {
        this._renderPhaseBreakdown();
      }
      return true;
    }

    if (t === 'bench_done') {
      this.isLiveStreaming = false;
      const summary = msg.summary || {};
      this.activeMeta = { ...(this.activeMeta || {}), ...summary };
      this._renderActiveMetaHeader(false);
      this._renderPhaseBreakdown();
      this.seekTo(Math.max(0, this.steps.length - 1));
      // Update catalog entry in memory so cached badge & live result appear immediately
      const item = this.tasks.find((x) => x.key === msg.key);
      if (item) {
        item.has_trajectory = true;
        item.live_last = {
          success: !!summary.success,
          total_steps: summary.total_steps || this.steps.length,
          wall_s: summary.wall_s || 0,
          final_dist_mm: summary.final_dist_mm || 0,
          timestamp: summary.timestamp || '',
        };
      }
      this._updateSuiteBadges();
      this.renderTaskList();
      return true;
    }

    if (t === 'bench_error') {
      this.isLiveStreaming = false;
      const banner = this._el('bench-stage-status');
      if (banner) {
        banner.textContent = `⚠ 运行错误: ${msg.error || 'Unknown error'}`;
        banner.className = 'bench-verdict verdict-fail';
      }
      this._updateRunnerControls();
      return true;
    }

    return false;
  }

  _updateRunnerControls() {
    const running = !!this.runnerStatus.running;
    const stopBtn = this._el('btn-bench-stop');
    const stopTop = this._el('btn-bench-stop-top');
    const qInfo = this._el('bench-queue-info');
    if (stopBtn) stopBtn.disabled = !running;
    if (stopTop) stopTop.classList.toggle('hidden', !running);
    if (qInfo) {
      if (running) {
        const b = this.runnerStatus.batch_total > 1
          ? `队列 ${this.runnerStatus.batch_done + 1}/${this.runnerStatus.batch_total} · `
          : '';
        qInfo.textContent = `● LIVE ${b}${this.runnerStatus.active_task || ''}`;
        qInfo.classList.remove('hidden');
      } else {
        qInfo.classList.add('hidden');
      }
    }
  }

  _renderActiveMetaHeader(isLive) {
    const m = this.activeMeta;
    if (!m) return;
    const titleEl = this._el('bench-active-title');
    const langEl = this._el('bench-active-lang');
    const robotEl = this._el('bench-active-robot');
    const exoLbl = this._el('bench-exo-label');
    const wrLbl = this._el('bench-wrist-label');
    const verdictEl = this._el('bench-stage-status');

    if (titleEl) titleEl.textContent = m.label || m.task || 'Benchmark';
    if (langEl) langEl.textContent = m.language || '';
    if (robotEl) robotEl.textContent = `${m.robot || 'MuJoCo Robot'} · Ep #${m.episode ?? 0}`;
    if (exoLbl) exoLbl.textContent = `MUJOCO EXO · ${m.exo_cam || 'agentview'}`;
    if (wrLbl) wrLbl.textContent = `MUJOCO WRIST · ${m.wrist_cam || 'eye_in_hand'}`;

    if (verdictEl) {
      if (isLive) {
        verdictEl.textContent = '● MUJOCO 实时执行中';
        verdictEl.className = 'bench-verdict verdict-live';
      } else if (m.preview_only) {
        verdictEl.textContent = m.success ? '历史评测 PASS · 点击实测录制轨迹' : '历史评测 FAIL · 点击实测诊断轨迹';
        verdictEl.className = `bench-verdict ${m.success ? 'verdict-pass' : 'verdict-fail'}`;
      } else if (m.success) {
        verdictEl.textContent = `✓ PASS · ${m.total_steps || this.steps.length}步 (${m.wall_s ?? 0}s)`;
        verdictEl.className = 'bench-verdict verdict-pass';
      } else {
        verdictEl.textContent = `✗ FAIL · ${m.total_steps || this.steps.length}步 (${m.wall_s ?? 0}s)`;
        verdictEl.className = 'bench-verdict verdict-fail';
      }
    }

    const exoCard = this._el('bench-cam-exo-card');
    const wrCard = this._el('bench-cam-wrist-card');
    const cls = isLive ? 'cam-live' : (m.preview_only ? '' : (m.success ? 'cam-pass' : 'cam-fail'));
    if (exoCard) exoCard.className = `bench-cam-card ${cls}`;
    if (wrCard) wrCard.className = `bench-cam-card ${cls}`;
  }

  // ------------------------------------------------------------------
  // Timeline Scrubber & Playback Controls
  // ------------------------------------------------------------------
  _updateScrubberRange() {
    const slider = this._el('bench-scrubber');
    if (!slider) return;
    const maxIdx = Math.max(0, this.steps.length - 1);
    slider.max = String(maxIdx);
    slider.value = String(Math.min(this.playIdx, maxIdx));
  }

  seekTo(idx) {
    if (this.steps.length === 0) return;
    this.playIdx = Math.max(0, Math.min(this.steps.length - 1, idx));
    const slider = this._el('bench-scrubber');
    if (slider) slider.value = String(this.playIdx);
    this._renderStepFrame(this.playIdx);
  }

  play() {
    if (this.steps.length <= 1) return;
    if (this.playIdx >= this.steps.length - 1) this.playIdx = 0;
    this.isPlaying = true;
    const btn = this._el('btn-pb-toggle');
    if (btn) btn.textContent = '⏸ 暂停';
    const intervalMs = Math.max(20, Math.round(75 / this.playbackSpeed));
    if (this.playTimer) clearInterval(this.playTimer);
    this.playTimer = setInterval(() => {
      if (this.playIdx + 1 < this.steps.length) {
        this.seekTo(this.playIdx + 1);
      } else if (this.loopPlayback) {
        this.seekTo(0);
      } else {
        this.pause();
      }
    }, intervalMs);
  }

  pause() {
    this.isPlaying = false;
    if (this.playTimer) {
      clearInterval(this.playTimer);
      this.playTimer = null;
    }
    const btn = this._el('btn-pb-toggle');
    if (btn) btn.textContent = '▶ 播放';
  }

  togglePlay() {
    if (this.isPlaying) this.pause();
    else this.play();
  }

  _findNearestFrame(idx, field) {
    for (let i = idx; i >= 0; i--) {
      if (this.steps[i] && this.steps[i][field]) return this.steps[i][field];
    }
    for (let i = idx + 1; i < this.steps.length; i++) {
      if (this.steps[i] && this.steps[i][field]) return this.steps[i][field];
    }
    return '';
  }

  _renderStepFrame(idx) {
    const s = this.steps[idx];
    if (!s) return;

    // 1. Update Dual-View MuJoCo Real RGB Cameras
    const exoB64 = this._findNearestFrame(idx, 'exo_jpeg');
    const wrB64 = this._findNearestFrame(idx, 'wrist_jpeg');
    const exoImg = this._el('bench-img-exo');
    const wrImg = this._el('bench-img-wrist');
    if (exoB64 && exoImg) {
      exoImg.src = `data:image/jpeg;base64,${exoB64}`;
      this._el('bench-exo-empty')?.classList.add('hidden');
    }
    if (wrB64 && wrImg) {
      wrImg.src = `data:image/jpeg;base64,${wrB64}`;
      this._el('bench-wrist-empty')?.classList.add('hidden');
    }

    // 2. Camera Overlays & Scrubber Readout
    const pCol = phaseColor(s.phase);
    const exoHud = this._el('bench-exo-hud');
    if (exoHud) {
      exoHud.innerHTML = `<span class="hud-phase-dot" style="background:${pCol}"></span>Step ${s.step}/${s.max_steps} · <b>${escapeHtml(s.phase)}</b> · ${escapeHtml(s.subgoal || '')}`;
    }
    const wrHud = this._el('bench-wrist-hud');
    if (wrHud) {
      const gMm = Math.round((s.gripper || 0) * 1000);
      wrHud.textContent = `Grip: ${gMm}mm · GoalDist: ${s.dist_mm}mm`;
    }

    const pbTxt = this._el('bench-pb-readout');
    if (pbTxt) {
      pbTxt.innerHTML = `Step <strong>${s.step}</strong> / ${this.steps.length} · Phase <span style="color:${pCol};font-weight:700">${escapeHtml(s.phase)}</span> · Dist <strong>${s.dist_mm} mm</strong>`;
    }

    // 3. Right Inspector KPIs & Exact Step Coordinates
    const setTxt = (id, v) => { const e = this._el(id); if (e) e.textContent = v; };
    setTxt('bm-dist', `${s.dist_mm} mm`);
    setTxt('bm-jepa-ms', `${s.jepa_plan_ms} ms`);
    setTxt('bm-surprise', Number(s.jepa_surprise || 0).toFixed(3));
    setTxt('bm-reward', Number(s.reward || 0).toFixed(2));

    const fmt3 = (a) => Array.isArray(a) ? `[${a.map((v) => Number(v).toFixed(3)).join(', ')}]` : '-';
    const stateBox = this._el('bench-step-state');
    if (stateBox) {
      const jointsLine = Array.isArray(s.joints) && s.joints.length
        ? `<div class="kv-row"><span>Franka 7-DOF q</span><code>[${s.joints.map((v) => v.toFixed(2)).join(', ')}]</code></div>`
        : '';
      stateBox.innerHTML = `
        <div class="kv-row"><span>Subgoal</span><strong>${escapeHtml(s.subgoal || '-')}</strong></div>
        <div class="kv-row"><span>EEF Pos (m)</span><code>${fmt3(s.eef_pos)}</code></div>
        <div class="kv-row"><span>Object Pos (m)</span><code>${fmt3(s.obj_pos)}</code></div>
        <div class="kv-row"><span>Goal Pos (m)</span><code>${fmt3(s.goal_pos)}</code></div>
        <div class="kv-row"><span>Waypoint Target</span><code>${fmt3(s.target_pos)}</code></div>
        <div class="kv-row"><span>EE→Target Err</span><code>${s.ee_target_mm} mm</code></div>
        ${jointsLine}
        <div class="kv-row"><span>Step Verdict</span><strong class="${s.success ? 'val-green' : ''}">${s.success ? '✓ TASK SUCCESS' : '执行中 / 未达成'}</strong></div>
      `;
    }

    // 4. Redraw Interactive 3D Trajectory & Synchronized Diagnostic Waveforms
    this.draw3DTrajectory();
    this.drawWaveforms();
  }

  _renderPhaseBreakdown() {
    const box = this._el('bench-phase-list');
    const strip = this._el('bench-phase-strip');
    if (!box || !strip) return;
    if (this.steps.length === 0) {
      box.innerHTML = '<div class="mono-dim">运行或选择已缓存轨迹后，此处将自动切分技能阶段，点击任意阶段可瞬间跳转时间轴。</div>';
      strip.innerHTML = '';
      return;
    }

    const segs = [];
    for (let i = 0; i < this.steps.length; i++) {
      const p = this.steps[i].phase || 'step';
      if (segs.length === 0 || segs[segs.length - 1].phase !== p) {
        segs.push({ phase: p, start: i, end: i });
      } else {
        segs[segs.length - 1].end = i;
      }
    }

    const n = this.steps.length;
    strip.innerHTML = segs.map((sg) => {
      const w = ((sg.end - sg.start + 1) / n) * 100;
      return `<div class="phase-seg" style="width:${w.toFixed(2)}%;background:${phaseColor(sg.phase)}" title="${escapeHtml(sg.phase)}: Step ${sg.start + 1}-${sg.end + 1}"></div>`;
    }).join('');

    box.innerHTML = segs.map((sg) => {
      const cnt = sg.end - sg.start + 1;
      const col = phaseColor(sg.phase);
      return `
        <button class="phase-chip" data-jump="${sg.start}" style="border-color:${col}66">
          <span class="hud-phase-dot" style="background:${col}"></span>
          <span class="phase-chip-name">${escapeHtml(sg.phase)}</span>
          <span class="phase-chip-range">S${sg.start + 1}–${sg.end + 1} (${cnt})</span>
        </button>
      `;
    }).join('');

    box.querySelectorAll('.phase-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.pause();
        this.seekTo(parseInt(btn.dataset.jump, 10) || 0);
      });
    });
  }

  // ------------------------------------------------------------------
  // Interactive 3D Trajectory Visualizer (Canvas 2D Isometric/Perspective)
  // ------------------------------------------------------------------
  draw3DTrajectory() {
    const canvas = this._el('bench-traj-3d');
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.max(200, Math.floor(rect.width));
    const H = Math.max(150, Math.floor(rect.height));
    if (canvas.width !== Math.floor(W * dpr) || canvas.height !== Math.floor(H * dpr)) {
      canvas.width = Math.floor(W * dpr);
      canvas.height = Math.floor(H * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Dark telemetry grid background
    ctx.fillStyle = '#070d1a';
    ctx.fillRect(0, 0, W, H);

    if (this.steps.length === 0) {
      ctx.fillStyle = '#64748b';
      ctx.font = '12px -apple-system, BlinkMacSystemFont, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('选择左侧任意官方 Benchmark 并点击「▶ 实测」即可在此 360° 检视真实 3D 执行轨迹与 JEPA 预测路径', W / 2, H / 2);
      return;
    }

    // Compute 3D bounding box across all EEF, object, and goal points
    const pts = [];
    for (const st of this.steps) {
      if (st.eef_pos) pts.push(st.eef_pos);
      if (st.obj_pos) pts.push(st.obj_pos);
      if (st.goal_pos) pts.push(st.goal_pos);
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const p of pts) {
      if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
      if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
      if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
    }
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);
    const span = Math.max(0.18, maxX - minX, maxY - minY, maxZ - minZ);
    const scale = (Math.min(W, H) * 0.56 * this.camZoom) / span;

    const cosY = Math.cos(this.camYaw), sinY = Math.sin(this.camYaw);
    const cosP = Math.cos(this.camPitch), sinP = Math.sin(this.camPitch);

    const project = (p) => {
      const dx = p[0] - cx;
      const dy = p[1] - cy;
      const dz = p[2] - cz;
      // Rotate around Z (yaw), then tilt by pitch
      const rx = dx * cosY - dy * sinY;
      const ry = dx * sinY + dy * cosY;
      const rz = dz;
      const py = ry * cosP - rz * sinP;
      const pz = ry * sinP + rz * cosP;
      const persp = 1.0 / (1.0 + py * 0.45);
      return [W * 0.5 + rx * scale * persp, H * 0.49 - pz * scale * persp, py];
    };

    // Draw floor reference grid at z = minZ
    const half = span * 0.65;
    const gridN = 6;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.10)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= gridN; i++) {
      const u = -half + (2 * half * i) / gridN;
      const a1 = project([cx + u, cy - half, minZ]);
      const a2 = project([cx + u, cy + half, minZ]);
      ctx.beginPath(); ctx.moveTo(a1[0], a1[1]); ctx.lineTo(a2[0], a2[1]); ctx.stroke();
      const b1 = project([cx - half, cy + u, minZ]);
      const b2 = project([cx + half, cy + u, minZ]);
      ctx.beginPath(); ctx.moveTo(b1[0], b1[1]); ctx.lineTo(b2[0], b2[1]); ctx.stroke();
    }

    // Draw 3D coordinate axes triad at corner of floor
    const axOrigin = [cx - half, cy - half, minZ];
    const axLen = span * 0.22;
    const drawAxis = (endPt, color, label) => {
      const p0 = project(axOrigin);
      const p1 = project(endPt);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      ctx.fillStyle = color;
      ctx.font = 'bold 10px monospace';
      ctx.fillText(label, p1[0] + 4, p1[1] + 3);
    };
    drawAxis([axOrigin[0] + axLen, axOrigin[1], axOrigin[2]], '#ef4444', 'X');
    drawAxis([axOrigin[0], axOrigin[1] + axLen, axOrigin[2]], '#22c55e', 'Y');
    drawAxis([axOrigin[0], axOrigin[1], axOrigin[2] + axLen], '#38bdf8', 'Z');

    const cur = this.steps[this.playIdx] || this.steps[0];

    // 1. Future EEF trajectory preview (faint dashed)
    if (this.playIdx < this.steps.length - 1) {
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.26)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = this.playIdx; i < this.steps.length; i++) {
        const pt = project(this.steps[i].eef_pos);
        if (i === this.playIdx) ctx.moveTo(pt[0], pt[1]);
        else ctx.lineTo(pt[0], pt[1]);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 2. Object motion trail up to playIdx (warm orange)
    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.80)';
    ctx.lineWidth = 2.0;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    for (let i = 0; i <= this.playIdx; i++) {
      const pt = project(this.steps[i].obj_pos);
      if (i === 0) ctx.moveTo(pt[0], pt[1]);
      else ctx.lineTo(pt[0], pt[1]);
    }
    ctx.stroke();
    ctx.restore();

    // 3. Executed EEF trajectory ribbon (phase-colored!)
    for (let i = 1; i <= this.playIdx; i++) {
      const p0 = project(this.steps[i - 1].eef_pos);
      const p1 = project(this.steps[i].eef_pos);
      ctx.strokeStyle = phaseColor(this.steps[i].phase);
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.stroke();
    }

    // 4. Goal marker + drop line to floor
    if (cur.goal_pos) {
      const g2 = project(cur.goal_pos);
      const gFloor = project([cur.goal_pos[0], cur.goal_pos[1], minZ]);
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(g2[0], g2[1]); ctx.lineTo(gFloor[0], gFloor[1]); ctx.stroke();

      ctx.fillStyle = 'rgba(16, 185, 129, 0.25)';
      ctx.beginPath(); ctx.arc(g2[0], g2[1], 11, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(g2[0], g2[1], 6.5, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = '#34d399';
      ctx.font = 'bold 10px sans-serif';
      ctx.fillText('GOAL', g2[0] + 10, g2[1] - 4);
    }

    // 5. Current object position marker + floor drop line
    if (cur.obj_pos) {
      const o2 = project(cur.obj_pos);
      const oFloor = project([cur.obj_pos[0], cur.obj_pos[1], minZ]);
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(o2[0], o2[1]); ctx.lineTo(oFloor[0], oFloor[1]); ctx.stroke();

      ctx.fillStyle = '#f59e0b';
      ctx.fillRect(o2[0] - 4.5, o2[1] - 4.5, 9, 9);
      ctx.fillStyle = '#fbbf24';
      ctx.font = 'bold 10px sans-serif';
      ctx.fillText('OBJ', o2[0] + 8, o2[1] + 4);
    }

    // 6. Active Waypoint Target ring
    if (cur.target_pos) {
      const t2 = project(cur.target_pos);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(t2[0], t2[1], 5, 0, Math.PI * 2); ctx.stroke();
    }

    // 7. JEPA CEM Predicted Future Rollout Horizon (glowing magenta!)
    if (Array.isArray(cur.jepa_pred) && cur.jepa_pred.length > 1) {
      ctx.strokeStyle = '#e879f9';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      cur.jepa_pred.forEach((pt3, i) => {
        const p2 = project(pt3);
        if (i === 0) ctx.moveTo(p2[0], p2[1]);
        else ctx.lineTo(p2[0], p2[1]);
      });
      ctx.stroke();
      for (let i = 1; i < cur.jepa_pred.length; i++) {
        const p2 = project(cur.jepa_pred[i]);
        ctx.fillStyle = '#f0abfc';
        ctx.beginPath(); ctx.arc(p2[0], p2[1], 2.6, 0, Math.PI * 2); ctx.fill();
      }
    }

    // 8. Current EEF Cursor + Floor Drop Shadow
    const e2 = project(cur.eef_pos);
    const eFloor = project([cur.eef_pos[0], cur.eef_pos[1], minZ]);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(e2[0], e2[1]); ctx.lineTo(eFloor[0], eFloor[1]); ctx.stroke();
    ctx.fillStyle = '#fff';
    ctx.beginPath(); ctx.arc(e2[0], e2[1], 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = phaseColor(cur.phase);
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(e2[0], e2[1], 8.5, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 10px sans-serif';
    ctx.fillText('EEF', e2[0] + 10, e2[1] - 6);
  }

  // ------------------------------------------------------------------
  // Synchronized Diagnostic Waveforms (Goal Distance + JEPA Surprise)
  // ------------------------------------------------------------------
  drawWaveforms() {
    this._drawDualCurve(
      'bench-chart-dist',
      this.steps.map((s) => Number(s.dist_mm || 0)),
      this.steps.map((s) => Number(s.ee_target_mm || 0)),
      '#10b981',
      '#38bdf8',
      'mm'
    );
    this._drawDualCurve(
      'bench-chart-jepa',
      this.steps.map((s) => Number(s.jepa_surprise || 0)),
      this.steps.map((s) => Number(s.jepa_plan_ms || 0) * 0.1),
      '#f43f5e',
      '#a855f7',
      ''
    );
  }

  _drawDualCurve(canvasId, seriesA, seriesB, colA, colB, unit) {
    const canvas = this._el(canvasId);
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.max(180, Math.floor(rect.width));
    const H = Math.max(70, Math.floor(rect.height));
    if (canvas.width !== Math.floor(W * dpr) || canvas.height !== Math.floor(H * dpr)) {
      canvas.width = Math.floor(W * dpr);
      canvas.height = Math.floor(H * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#09101f';
    ctx.fillRect(0, 0, W, H);

    if (seriesA.length === 0) return;

    const allVals = [...seriesA, ...seriesB];
    const maxV = Math.max(0.05, ...allVals) * 1.12;
    const padL = 6, padR = 6, padT = 10, padB = 10;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const n = seriesA.length;

    const toXY = (i, v) => [
      padL + (n > 1 ? (i / (n - 1)) * pw : pw * 0.5),
      padT + ph - (Math.max(0, v) / maxV) * ph,
    ];

    // Grid lines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 2; g++) {
      const y = padT + (ph * g) / 2;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    }

    const plot = (arr, color, lw) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      arr.forEach((v, i) => {
        const [x, y] = toXY(i, v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    plot(seriesB, colB + '99', 1.3);
    plot(seriesA, colA, 2.0);

    // Current step playhead vertical line
    const [px, py] = toXY(this.playIdx, seriesA[this.playIdx] || 0);
    ctx.strokeStyle = 'rgba(255,255,255,0.65)';
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(px, 2); ctx.lineTo(px, H - 2); ctx.stroke();
    ctx.fillStyle = colA;
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill();

    // Top-right current value label
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '10px monospace';
    ctx.textAlign = 'right';
    const curVal = seriesA[this.playIdx] ?? 0;
    ctx.fillText(`${curVal.toFixed(unit ? 1 : 3)}${unit}`, W - 6, 11);
  }
}
