/* ==========================================================================
   OffsideIQ — frontend application
   Vanilla JS, no build step. Canvas overlays + interactive review workspace.
   ========================================================================== */
(() => {
  'use strict';

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const delay = (ms) => new Promise((res) => setTimeout(res, ms));
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const round1 = (v) => Math.round(v * 10) / 10;
  const round2 = (v) => Math.round(v * 100) / 100;

  const TEAM_COL = { 0: '#5ad7ff', 1: '#ff5f9e', '-1': '#a3b3aa' };
  const BALL_COL = '#ffe45c';
  const HALFWAY_COL = 'rgba(236,244,238,0.42)';
  const PITCH_W_M = 105;
  const PITCH_H_M = 68;
  const SESSION_KEY = 'offsideiq.lastSession';

  function saveSessionRef() {
    if (!S.payload) return;
    try {
      localStorage.setItem(SESSION_KEY, JSON.stringify({
        id: S.payload.id,
        demo: S.payload.demo || null,
        options: S.options,
        title: S.payload.title || '',
      }));
    } catch (err) { /* storage unavailable */ }
  }
  function clearSessionRef() {
    try { localStorage.removeItem(SESSION_KEY); } catch (err) { /* ignore */ }
  }

  const svg = (path, size = 18, sw = 2) =>
    `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;

  const ICONS = {
    flag: svg('<path d="M5 21V4m0 0h12l-2.5 4L17 12H5"/>', 24, 2.1),
    checkCircle: svg('<circle cx="12" cy="12" r="9"/><path d="m8 12.2 2.7 2.7L16 9.4"/>', 24, 2.1),
    xCircle: svg('<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6m0-6-6 6"/>', 24, 2.1),
    scales: svg('<path d="M12 4v16M7 20h10M4 8h16M6.5 8 3.5 14h6L6.5 8Zm11 0-3 6h6l-3-6Z"/><circle cx="12" cy="6" r="1.4"/>', 24, 2),
    alert: svg('<path d="M12 9v4m0 3.5h.01M10.3 4.2 2.7 17.4A2 2 0 0 0 4.4 20.4h15.2a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0Z"/>', 24, 2.1),
    whistle: svg('<path d="M3 10h11l4-3v10l-4-3H3z"/><circle cx="7" cy="10" r="1.2"/><path d="M19 11.5c1.2 0 2 .6 2 1.7s-.8 1.8-2 1.8"/>', 24, 2),
    checkSmall: svg('<path d="m5 12.5 4.2 4.2L19 7"/>', 13, 3),
    xSmall: svg('<path d="M6 6l12 12M18 6 6 18"/>', 13, 3),
    warnSmall: svg('<path d="M12 8v5m0 3h.01M12 3.5 2.8 19.5h18.4L12 3.5Z"/>', 13, 2.4),
    infoSmall: svg('<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>', 13, 2.4),
    arrow: svg('<path d="M5 12h14m0 0-5-5m5 5-5 5"/>', 15, 2.2),
    play: svg('<path d="M7 5.5v13l11-6.5-11-6.5Z" fill="currentColor" stroke="none"/>', 15, 0),
    lock: svg('<rect x="5" y="10" width="14" height="10" rx="2.5"/><path d="M8 10V7.5a4 4 0 0 1 8 0V10"/>', 16, 2),
  };

  const VERDICT = {
    offside: {
      label: 'OFFSIDE', short: 'OFFSIDE', cls: 'offside', color: '#ff5b4d', kicker: 'Offside position', icon: ICONS.flag,
      desc: 'When the ball is played, the attacker is beyond the offside line. The margin is larger than the measurement uncertainty.',
    },
    onside: {
      label: 'ONSIDE', short: 'ONSIDE', cls: 'onside', color: '#c8ff4d', kicker: 'Onside — play on', icon: ICONS.checkCircle,
      desc: 'The attacker is level with or behind the offside line. Level is onside under Law 11.',
    },
    too_close: {
      label: 'TOO CLOSE TO CALL', short: 'TOO CLOSE', cls: 'too_close', color: '#ffb62e', kicker: 'Uncertainty band', icon: ICONS.scales,
      desc: 'The margin is smaller than the measurement uncertainty. From this single photo, the call cannot be made with confidence.',
    },
    undecidable: {
      label: 'NEEDS REVIEW', short: 'NEEDS REVIEW', cls: 'undecidable', color: '#adbbb4', kicker: 'Review needed', icon: ICONS.alert,
      desc: 'OffsideIQ needs one more piece of information before it can make a call.',
    },
    not_applicable: {
      label: 'NO OFFSIDE', short: 'NO OFFSIDE', cls: 'not_applicable', color: '#adbbb4', kicker: 'Restart · Law 11', icon: ICONS.whistle,
      desc: 'Offside does not apply directly from this type of restart.',
    },
  };

  const SOURCE_LABEL = { pnlcalib: 'PnLCalib', yolo: 'Fallback model', geometric: 'Paint-line geometry', agg_pitch: 'Aggressive model', manual: 'Manual calibration', none: 'No calibration' };
  const FLAG_LABEL = {
    few_points: 'fewer than four usable landmarks',
    near_collinear: 'landmarks are nearly collinear',
    clustered: 'landmarks are bunched too close together',
    ill_conditioned: 'landmark geometry is ill-conditioned',
    high_reproj: 'landmarks disagree with each other',
    line_mismatch: 'projected lines miss the painted markings',
  };

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const S = {
    view: 'landing',
    payload: null,
    img: null,
    imgUrl: null,
    imgPromise: null,
    mode: 'review',
    pickMode: 'attacker',
    layers: { offside: true, defender: true, ball: true, halfway: true, players: true, tags: true },
    options: { receiver_id: null, defender_id: null, direction: 'auto', restart: 'open_play', line_shift_m: 0 },
    zoom: 1,
    busy: false,
    reqSeq: 0,
    hoverId: null,
    demos: [],
    calibPoints: [],
    calibSelected: null,
    calibPlacement: null,
    calibDragging: null,
    calibHover: null,
    calibView: null,
    calibMoved: false,
  };
  let P = null; // processing overlay state
  let toastTimer = null;
  let hoverRaf = null;

  // ---------------------------------------------------------------------------
  // Small utilities
  // ---------------------------------------------------------------------------
  function hexToRgba(hex, alpha) {
    if (!hex || hex[0] !== '#') return hex;
    let h = hex.slice(1);
    if (h.length === 3) h = h.split('').map((c) => c + c).join('');
    const n = parseInt(h, 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
  }
  function fmtDistance(m) {
    if (m == null) return '—';
    const a = Math.abs(m);
    return a < 1 ? `${Math.round(a * 100)} cm` : `${a.toFixed(2)} m`;
  }
  function signedDistance(m) {
    if (m == null) return '—';
    const sign = m > 0 ? '+' : (m < 0 ? '−' : '±');
    return `${sign}${fmtDistance(m)}`;
  }
  function marginLabel(law) {
    if (!law || law.margin_cm == null) return '';
    const cm = law.margin_cm;
    const absCm = Math.abs(Math.round(cm));
    const val = Math.abs(cm) >= 100 ? `${(Math.abs(cm) / 100).toFixed(2)} m` : `${absCm} cm`;
    return `${cm >= 0 ? '+' : '−'}${val}`;
  }
  function flagText(flags) {
    if (!flags || !flags.length) return 'unknown reason';
    return flags.map((f) => FLAG_LABEL[f] || f).join(' · ');
  }

  // ---------------------------------------------------------------------------
  // API
  // ---------------------------------------------------------------------------
  async function api(path, { method = 'GET', json, body } = {}) {
    const init = { method, headers: {} };
    if (json !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(json);
    } else if (body !== undefined) {
      init.body = body;
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (err) {
      throw new Error('Could not reach the local OffsideIQ server. Is app.py still running?');
    }
    let data = null;
    try { data = await res.json(); } catch (err) { /* ignore */ }
    if (!res.ok) {
      const detail = data && data.detail ? (typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)) : null;
      const e = new Error(detail || `Request failed (${res.status})`);
      e.status = res.status;
      throw e;
    }
    return data;
  }

  function showToast(msg, error = false) {
    const el = $('#toast');
    el.textContent = msg;
    el.className = 'toast show' + (error ? ' error' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = 'toast' + (error ? ' error' : ''); }, error ? 4200 : 2600);
  }

  // ---------------------------------------------------------------------------
  // Landing: demos
  // ---------------------------------------------------------------------------
  async function loadDemos() {
    try {
      const data = await api('/api/demos');
      S.demos = data.demos || [];
      renderDemos();
    } catch (err) {
      const grid = $('#demoGrid');
      if (grid) grid.innerHTML = `<div class="topdown-empty" style="grid-column:1/-1">Demo scenarios could not be loaded. ${esc(err.message)}</div>`;
    }
  }

  function demoMetric(d) {
    if (!d.ready) return 'Analysing…';
    if (d.verdict === 'too_close') {
      if (d.leaning_probability != null) return `Leans ${d.leaning} · ${Math.round(d.leaning_probability * 100)}%`;
      return 'Inside the band';
    }
    if (d.margin_cm == null) return '—';
    const m = d.margin_cm / 100;
    const txt = fmtDistance(m);
    return d.verdict === 'offside' ? `+${txt}` : `−${txt}`;
  }

  function renderDemos() {
    const grid = $('#demoGrid');
    if (!grid) return;
    grid.innerHTML = S.demos.map((d) => {
      const meta = VERDICT[d.verdict] || null;
      const badge = meta ? `<span class="verdict-badge v-${meta.cls}"><i></i>${esc(meta.short)}</span>` : '';
      return `
        <button class="demo-card" type="button" data-demo="${esc(d.slug)}" aria-label="Open demo scenario: ${esc(d.title)}">
          <div class="demo-thumb">
            <img src="${esc(d.thumb)}" alt="${esc(d.title)} tactical camera frame" loading="lazy">
            ${badge}
            <span class="demo-play">${ICONS.play}</span>
          </div>
          <div class="demo-info">
            <span class="demo-kicker">${esc(d.kicker || 'Demo scenario')}</span>
            <h3>${esc(d.title)}</h3>
            <p>${esc(d.blurb || '')}</p>
            <div class="demo-foot">
              <span class="demo-metric">${esc(demoMetric(d))}</span>
              <span class="demo-cta">Open review ${ICONS.arrow}</span>
            </div>
          </div>
        </button>`;
    }).join('');
  }

  // ---------------------------------------------------------------------------
  // Processing overlay
  // ---------------------------------------------------------------------------
  const UPLOAD_STEPS_FIRST = [
    { label: 'Detecting players & the ball', sub: 'YOLO11 football detector', at: 0 },
    { label: 'Reading the pitch markings', sub: 'PnLCalib landmark & line models', at: 0.18 },
    { label: 'Solving camera perspective', sub: 'Homography fit + painted-line check', at: 0.5 },
    { label: 'Applying Law 11 & uncertainty', sub: '200 Monte Carlo replays', at: 0.84 },
  ];
  const DEMO_STEPS = [
    { label: 'Loading cached detections', sub: 'Players, ball & teams', at: 0 },
    { label: 'Restoring camera calibration', sub: 'Homography + landmarks', at: 0.3 },
    { label: 'Drawing the offside line', sub: 'Decision, evidence & tactical view', at: 0.62 },
  ];

  function startProcessing({ preview, title, note, estimateMs, steps }) {
    const overlay = $('#processingOverlay');
    $('#processingTitle').textContent = title;
    $('#processingImage').src = preview || '';
    $('#processingNote').textContent = note;
    $('#processingSteps').innerHTML = steps.map((st, i) => `
      <div class="p-step pending" data-step="${i}">
        <span class="p-dot"><span class="p-num">${i + 1}</span>${ICONS.checkSmall}</span>
        <div class="p-copy"><strong>${esc(st.label)}</strong><span>${esc(st.sub)}</span></div>
      </div>`).join('');
    $('#processingBar').style.width = '3%';
    $('#processingTime').textContent = '0.0s';
    overlay.hidden = false;
    document.body.classList.add('is-processing');
    document.body.style.overflow = 'hidden';
    P = { start: performance.now(), estimateMs, steps, timer: null };
    tickProcessing();
  }

  function tickProcessing() {
    if (!P) return;
    const elapsed = performance.now() - P.start;
    const frac = clamp(elapsed / P.estimateMs, 0, 1);
    $('#processingTime').textContent = `${(elapsed / 1000).toFixed(1)}s`;
    let activeIdx = 0;
    for (let i = 0; i < P.steps.length; i++) if (frac >= P.steps[i].at) activeIdx = i;
    $$('#processingSteps .p-step').forEach((el, i) => {
      el.classList.toggle('done', i < activeIdx);
      el.classList.toggle('active', i === activeIdx);
      el.classList.toggle('pending', i > activeIdx);
    });
    const pct = Math.min(93, 4 + 89 * frac);
    $('#processingBar').style.width = `${pct.toFixed(1)}%`;
    P.timer = setTimeout(tickProcessing, 90);
  }

  async function finishProcessing() {
    if (!P) { $('#processingOverlay').hidden = true; return; }
    clearTimeout(P.timer);
    const elapsed = performance.now() - P.start;
    $('#processingTime').textContent = `${(elapsed / 1000).toFixed(1)}s`;
    $$('#processingSteps .p-step').forEach((el) => { el.classList.remove('active', 'pending'); el.classList.add('done'); });
    $('#processingBar').style.width = '100%';
    await delay(380);
    hideProcessing();
  }

  function hideProcessing() {
    if (P) clearTimeout(P.timer);
    P = null;
    $('#processingOverlay').hidden = true;
    document.body.classList.remove('is-processing');
    document.body.style.overflow = '';
  }

  // ---------------------------------------------------------------------------
  // Upload & demo loading
  // ---------------------------------------------------------------------------
  async function handleFile(file) {
    if (!file || S.busy) return;
    const okType = /^image\/(jpeg|jpg|png|webp|bmp)$/i.test(file.type) || /\.(jpe?g|png|webp|bmp)$/i.test(file.name || '');
    if (!okType) { showToast('Please choose a JPG, PNG or WEBP photo.', true); return; }
    if (file.size > 20 * 1024 * 1024) { showToast('That photo is larger than 20 MB. Please choose a smaller version.', true); return; }
    if (S.busy) return;
    S.busy = true;
    const previewUrl = URL.createObjectURL(file);
    const firstRun = !S.modelsReady;
    startProcessing({
      preview: previewUrl,
      title: firstRun ? 'Warming up the vision models…' : 'Reading the play…',
      note: firstRun
        ? 'First run loads the vision models — usually 15–25 seconds. Later photos take around 12 seconds.'
        : 'Vision models are warm. Reading the pitch and solving the camera usually takes around 12 seconds.',
      estimateMs: firstRun ? 19000 : 13000,
      steps: UPLOAD_STEPS_FIRST,
    });
    try {
      const fd = new FormData();
      fd.append('file', file, file.name || 'upload.jpg');
      const payload = await api('/api/analyze', { method: 'POST', body: fd });
      S.modelsReady = true;
      await enterWorkspace(payload, { keepOverlay: true });
      await finishProcessing();
    } catch (err) {
      hideProcessing();
      showToast(err.message || 'Analysis failed. Please try another photo.', true);
    } finally {
      S.busy = false;
      URL.revokeObjectURL(previewUrl);
    }
  }

  async function loadDemo(slug) {
    if (S.busy) return;
    const demo = S.demos.find((d) => d.slug === slug);
    if (!demo) return;
    S.busy = true;
    const t0 = performance.now();
    startProcessing({
      preview: demo.thumb,
      title: 'Opening the demo review…',
      note: 'Pre-computed with the full vision pipeline. Switch attacker, defender, direction or calibration to recalculate live.',
      estimateMs: 750,
      steps: DEMO_STEPS,
    });
    try {
      const payload = await api(`/api/demos/${encodeURIComponent(slug)}`, { method: 'POST', json: {} });
      await enterWorkspace(payload, { keepOverlay: true });
      const wait = Math.max(0, 650 - (performance.now() - t0));
      if (wait) await delay(wait);
      await finishProcessing();
    } catch (err) {
      hideProcessing();
      showToast(err.message || 'Could not load the demo scenario.', true);
    } finally {
      S.busy = false;
    }
  }

  // ---------------------------------------------------------------------------
  // View switching & images
  // ---------------------------------------------------------------------------
  function ensureImage(url) {
    if (S.img && S.imgUrl === url) return Promise.resolve(S.img);
    S.imgUrl = url;
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => { S.img = img; resolve(img); };
      img.onerror = () => { S.img = null; S.imgUrl = null; reject(new Error('The photo could not be loaded.')); };
      img.src = url;
    });
  }

  async function enterWorkspace(payload, { keepOverlay = false } = {}) {
    await document.fonts.ready;
    await ensureImage(payload.image.url);
    S.mode = 'review';
    S.pickMode = 'attacker';
    S.zoom = 1;
    S.hoverId = null;
    S.layers = { offside: true, defender: true, ball: true, halfway: true, players: true, tags: true };
    S.calibPoints = [];
    S.calibSelected = null;
    S.calibPlacement = null;
    S.calibDragging = null;
    S.calibHover = null;
    S.calibView = null;
    S.view = 'workspace';
    document.body.className = 'mode-workspace';
    $('#landingView').hidden = true;
    $('#workspaceView').hidden = false;
    applyPayloadState(payload, { resetCalib: true });
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  function showLanding() {
    if (S.busy) return;
    S.view = 'landing';
    S.hoverId = null;
    document.body.className = 'mode-landing';
    $('#landingView').hidden = false;
    $('#workspaceView').hidden = true;
    document.title = 'OffsideIQ — AI offside review from a single photo';
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  function applyPayloadState(data, { resetCalib = false } = {}) {
    S.payload = data;
    $('#workspaceView').dataset.session = data.id;
    S.options = {
      receiver_id: data.options.auto_receiver ? null : data.options.receiver_id,
      defender_id: data.options.defender_id ?? null,
      direction: data.options.direction || 'auto',
      restart: data.options.restart || 'open_play',
      line_shift_m: Number(data.options.line_shift_m || 0),
    };
    if (S.mode === 'calibrate') {
      S.calibPoints = (data.calibration.keypoints || []).map((k) => ({ index: k.index, x: k.x, y: k.y }));
      if (S.calibSelected != null && !S.calibPoints.some((p) => p.index === S.calibSelected)) S.calibSelected = null;
      if (S.calibDragging) { S.calibDragging = null; S.calibMoved = false; }
      S.calibView = null;
    } else if (resetCalib) {
      S.calibPoints = [];
      S.calibView = null;
    }
    const title = data.title || (data.demo ? data.demo : 'Photo review');
    $('#reviewTitle').textContent = title;
    document.title = `${title} · OffsideIQ`;
    saveSessionRef();
    renderAll();
  }

  async function resumeLastSession() {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(SESSION_KEY) || 'null'); } catch (err) { saved = null; }
    if (!saved || !saved.id) return;
    try {
      const payload = await api(`/api/sessions/${encodeURIComponent(saved.id)}/analyze`, {
        method: 'POST',
        json: saved.options || {},
      });
      await enterWorkspace(payload);
      showToast('Resumed your last review session.');
    } catch (err) {
      if (saved.demo) {
        try {
          const payload = await api(`/api/demos/${encodeURIComponent(saved.demo)}`, {
            method: 'POST',
            json: saved.options || {},
          });
          await enterWorkspace(payload);
          showToast('Resumed your last review session.');
          return;
        } catch (err2) { /* fall through */ }
      }
      clearSessionRef();
    }
  }

  // ---------------------------------------------------------------------------
  // Render orchestration
  // ---------------------------------------------------------------------------
  function renderAll() {
    const p = S.payload;
    if (!p) return;
    updateHeaderBadges();
    renderVerdict();
    updateModeChrome();
    if (S.mode === 'review') {
      $('#reviewPanel').hidden = false;
      $('#calibratePanel').hidden = true;
      renderControls();
      renderEvidence();
      renderTopdown();
      renderLayerChips();
      $('#calibBanner').hidden = true;
      updateCanvasCursor();
      updateZoomUi();
      drawReviewCanvas($('#reviewCanvas'));
      updateViewerEmpty();
    } else {
      $('#reviewPanel').hidden = true;
      $('#calibratePanel').hidden = false;
      renderCalibPanel();
      drawCalibrationCanvas();
      updateViewerEmpty();
    }
    updateHint();
  }

  function updateHeaderBadges() {
    const p = S.payload;
    const c = p.calibration;
    const chip = $('#sourceChip');
    if (c.status === 'ok') {
      chip.textContent = c.source === 'manual' ? 'Manual calibration' : `${SOURCE_LABEL[c.source] || 'Calibrated'} · calibrated`;
      chip.className = 'status-chip';
    } else {
      chip.textContent = 'Calibration needed';
      chip.className = 'status-chip warn';
    }
    $('#imageSizeChip').textContent = `${p.image.width} × ${p.image.height} px`;
  }

  function updateModeChrome() {
    const inCal = S.mode === 'calibrate';
    $('#pickWrap').hidden = inCal;
    $('#zoomTools').hidden = inCal;
    $('.viewer-footer').hidden = inCal;
    $$('#modeSwitch .seg-btn').forEach((b) => {
      const on = b.dataset.mode === S.mode;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    $$('#pickSwitch .seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.pick === S.pickMode));
    const canvas = $('#reviewCanvas');
    canvas.style.touchAction = inCal ? 'none' : 'auto';
  }

  function updateHint() {
    const el = $('#viewerHintText');
    if (!el) return;
    if (S.mode === 'calibrate') {
      if (S.calibPlacement != null) {
        const lm = (S.payload?.landmarks || []).find((l) => l.index === S.calibPlacement);
        el.textContent = `Click the photo where landmark ${S.calibPlacement}${lm ? ' · ' + lm.name : ''} sits`;
      } else if (S.calibDragging) {
        el.textContent = 'Release to recalculate the offside line';
      } else if (S.calibSelected != null) {
        const lm = (S.payload?.landmarks || []).find((l) => l.index === S.calibSelected);
        el.textContent = `Landmark ${S.calibSelected}${lm ? ' · ' + lm.name : ''} selected — drag it onto the paint, or remove it below`;
      } else {
        el.textContent = 'Drag a numbered landmark onto its painted intersection · cyan lines show the fitted pitch';
      }
    } else if (S.pickMode === 'defender') {
      el.textContent = S.payload?.law?.attacker_id != null
        ? 'Click an opponent to set the second-last defender'
        : 'Pick the attacker first, then choose the defender';
    } else {
      el.textContent = 'Click any player to change the attacker';
    }
  }

  function updateViewerEmpty() {
    const box = $('#viewerEmpty');
    if (S.mode === 'calibrate') { box.hidden = true; return; }
    const failed = S.payload.calibration.status !== 'ok';
    box.hidden = !failed;
    if (failed) {
      const head = box.querySelector('strong');
      const reason = flagText(S.payload.calibration.flags);
      head.textContent = 'Calibration needs your eye';
      box.querySelector('span').textContent = `The automatic pitch solve failed (${reason}). Use Calibration to drag or add landmarks until the projected lines sit on the painted ones.`;
    }
  }

  // ---------------------------------------------------------------------------
  // Verdict card
  // ---------------------------------------------------------------------------
  function verdictHeadline(law) {
    if (law.verdict === 'undecidable') return 'No offside line yet';
    if (law.verdict === 'not_applicable') return 'Offside does not apply';
    if (law.margin_cm == null) return '';
    const cm = law.margin_cm;
    const absTxt = Math.abs(cm) >= 100 ? `${(Math.abs(cm) / 100).toFixed(2)} m` : `${Math.abs(Math.round(cm))} cm`;
    if (law.verdict === 'offside') return `+${absTxt} beyond the line`;
    if (law.verdict === 'onside') return `${absTxt} behind the line`;
    const sign = cm >= 0 ? '+' : '−';
    return `${sign}${absTxt} inside the ±${Math.round(law.tolerance_cm)} cm band`;
  }

  function verdictDescription(law, meta) {
    if (law.verdict === 'undecidable') {
      if (S.payload.calibration.status !== 'ok') return 'The pitch camera could not be solved automatically. Drag or place landmarks in Calibration and the offside line will appear.';
      return law.notes && law.notes[0] ? law.notes[0] : meta.desc;
    }
    if (law.verdict === 'not_applicable') {
      return law.notes && law.notes[0] ? law.notes[0] : meta.desc;
    }
    if (law.verdict === 'onside') {
      const ownHalf = (law.checks || []).some((c) => c.label.includes('opponents') && c.status === 'fail');
      if (ownHalf) return 'The attacker is in their own half — being there is never an offside offence, even if they are ahead of the last defender.';
      return meta.desc;
    }
    return meta.desc;
  }

  function marginMeterSvg(marginCm, tolCm, color) {
    const W = 340, H = 54, x0 = 8, x1 = W - 8, y = 27, h = 8;
    const scale = Math.max(Math.abs(marginCm), tolCm * 1.85, 110);
    const zero = (x0 + x1) / 2;
    const k = ((x1 - x0) / 2) / scale;
    const xv = (v) => zero + v * k;
    const bL = xv(-tolCm), bR = xv(tolCm), mx = clamp(xv(marginCm), x0 + 2, x1 - 2);
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Margin ${marginCm > 0 ? '+' : ''}${Math.round(marginCm)} centimetres against an uncertainty band of plus or minus ${Math.round(tolCm)} centimetres">
      <text x="${x0}" y="11" fill="#b6f06e" font-family="Inter, sans-serif" font-size="8.5" font-weight="700" letter-spacing="1.1">ONSIDE</text>
      <text x="${x1}" y="11" text-anchor="end" fill="#ff877d" font-family="Inter, sans-serif" font-size="8.5" font-weight="700" letter-spacing="1.1">OFFSIDE</text>
      <rect x="${x0}" y="${y}" width="${Math.max(1, bL - x0)}" height="${h}" rx="4" fill="rgba(154,240,92,0.38)"/>
      <rect x="${bL - 1}" y="${y - 3}" width="${Math.max(2, bR - bL + 2)}" height="${h + 6}" rx="5" fill="rgba(255,182,46,0.34)" stroke="rgba(255,182,46,0.6)" stroke-width="1"/>
      <rect x="${bR}" y="${y}" width="${Math.max(1, x1 - bR)}" height="${h}" rx="4" fill="rgba(255,91,77,0.38)"/>
      <line x1="${zero}" y1="${y - 4}" x2="${zero}" y2="${y + h + 4}" stroke="rgba(255,255,255,0.5)" stroke-width="1" stroke-dasharray="2 3"/>
      <circle cx="${mx}" cy="${y + h / 2}" r="12" fill="none" stroke="${color}" stroke-opacity=".3" stroke-width="1.5"/>
      <circle cx="${mx}" cy="${y + h / 2}" r="7.2" fill="${color}" stroke="#0a1712" stroke-width="3"/>
      <text x="${x0}" y="${H - 3}" fill="#758a80" font-family="Inter, sans-serif" font-size="8.5" font-weight="500">−${Math.round(scale)} cm</text>
      <text x="${zero}" y="${H - 3}" text-anchor="middle" fill="#93a79c" font-family="Inter, sans-serif" font-size="8.5" font-weight="600">line</text>
      <text x="${x1}" y="${H - 3}" text-anchor="end" fill="#758a80" font-family="Inter, sans-serif" font-size="8.5" font-weight="500">+${Math.round(scale)} cm</text>
    </svg>`;
  }

  function renderVerdict() {
    const p = S.payload, law = p.law, cal = p.calibration;
    const meta = VERDICT[law.verdict] || VERDICT.undecidable;
    const isLong = meta.label.length > 10;
    const card = $('#verdictCard');
    card.className = `verdict-card v-${meta.cls}` + (isLong ? ' long' : '');

    let stateText = '';
    if (law.verdict === 'offside' || law.verdict === 'onside' || law.verdict === 'too_close') {
      stateText = law.auto_receiver ? 'Auto-selected attacker' : 'Your selected attacker';
    } else if (law.verdict === 'not_applicable') {
      stateText = 'Restart rule';
    } else {
      stateText = cal.status !== 'ok' ? 'Calibration needed' : 'Needs input';
    }

    let confidenceHtml = '';
    if (law.verdict === 'too_close' && law.leaning && law.leaning_probability != null) {
      const pct = Math.round(law.leaning_probability * 100);
      confidenceHtml = `
        <div class="confidence-row"><span>Monte Carlo lean · ${esc(law.leaning)}</span><strong>${pct}%</strong></div>
        <div class="confidence-bar"><span style="width:${clamp(pct, 4, 100)}%"></span></div>`;
    } else if (law.confidence != null) {
      const pct = Math.round(law.confidence * 100);
      confidenceHtml = `
        <div class="confidence-row"><span>Model agreement</span><strong>${pct}%</strong></div>
        <div class="confidence-bar"><span style="width:${clamp(pct, 4, 100)}%"></span></div>`;
    }

    let meterHtml = '';
    if ((law.verdict === 'offside' || law.verdict === 'onside' || law.verdict === 'too_close') && law.margin_cm != null && law.tolerance_cm != null) {
      meterHtml = `<div class="margin-meter">${marginMeterSvg(law.margin_cm, law.tolerance_cm, meta.color)}</div>`;
    }

    let actions = '';
    if (cal.status !== 'ok') {
      actions = `<div class="verdict-actions">
        <button class="btn btn-primary btn-sm" type="button" data-action="open-calibration">${svg('<path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2.2"/><circle cx="9" cy="17" r="2.2"/>', 15)} Open calibration</button>
        <button class="btn btn-glass btn-sm" type="button" data-action="auto-attacker">Auto pick attacker</button>
      </div>`;
    } else if (law.verdict === 'undecidable') {
      actions = `<div class="verdict-actions">
        <button class="btn btn-glass btn-sm" type="button" data-action="auto-attacker">Try auto pick</button>
        <button class="btn btn-glass btn-sm" type="button" data-action="open-calibration">Check calibration</button>
      </div>`;
    }

    let reasonsHtml = '';
    if (law.verdict === 'undecidable' || law.verdict === 'not_applicable') {
      const rs = (law.notes || []).filter((n) => !/^Camera calibration used|^Camera calibration was|^Auto-selected|^Restart type/.test(n));
      if (rs.length) reasonsHtml = `<ul class="verdict-reasons">${rs.slice(0, 3).map((r) => `<li>${esc(r)}</li>`).join('')}</ul>`;
    }
    const shiftM = Number(law.line_shift_m || 0);
    let manualLineHtml = '';
    if (Math.abs(shiftM) > 1e-9) {
      const screenDir = shiftM * (law.line_shift_screen_sign || 1) > 0 ? 'right' : 'left';
      manualLineHtml = `<div class="manual-line-note">${ICONS.infoSmall}<span>Offside line nudged <b>${esc(fmtDistance(Math.abs(shiftM)))} ${screenDir}</b> in the photo. <em>The verdict uses this line.</em></span><button type="button" class="pc-action" data-action="reset-line">Reset</button></div>`;
    }

    card.innerHTML = `
      <div class="verdict-top">
        <span class="verdict-kicker"><i></i> ${esc(meta.kicker)}</span>
        <span class="verdict-state">${esc(stateText)}</span>
      </div>
      <div class="verdict-main">
        <div class="verdict-icon">${meta.icon}</div>
        <h2>${esc(meta.label)}</h2>
      </div>
      <p class="verdict-margin">${esc(verdictHeadline(law))}</p>
      <p class="verdict-desc">${esc(verdictDescription(law, meta))}</p>
      ${manualLineHtml}
      ${reasonsHtml}
      ${confidenceHtml}
      ${meterHtml}
      ${actions}`;
  }

  // ---------------------------------------------------------------------------
  // Review controls
  // ---------------------------------------------------------------------------
  function renderControls() {
    const p = S.payload, law = p.law;
    const players = p.detections.players || [];
    const att = players.find((pl) => pl.attacker) || null;
    const def = players.find((pl) => pl.defender) || null;
    const calibOk = p.calibration.status === 'ok';

    const attSub = att
      ? `${att.goalkeeper ? 'Goalkeeper' : 'Outfield player'}${att.margin_m != null ? ' · ' + marginLabel(law) : ''}`
      : 'Click a player in the photo';
    const defSub = def ? (def.goalkeeper ? 'Goalkeeper' : 'Opponent') : (calibOk ? 'No opponent identified' : 'Needs calibration');

    const dirBtn = (val, label) => `<button type="button" class="opt-btn ${S.options.direction === val ? 'active' : ''}" data-action="direction" data-value="${val}" ${calibOk ? '' : 'disabled'}>${label}</button>`;
    const restartOpts = [
      ['open_play', 'Open play'],
      ['goal_kick', 'Goal kick'],
      ['throw_in', 'Throw-in'],
      ['corner_kick', 'Corner kick'],
    ].map(([v, l]) => `<option value="${v}" ${S.options.restart === v ? 'selected' : ''}>${l}</option>`).join('');

    // ---- Manual offside line nudge (left/right in the photo) ----
    const canNudge = lineShiftCanNudge(law, calibOk);
    const [minScreen, maxScreen] = canNudge ? lineShiftScreenRange(law) : [0, 0];
    const curScreen = canNudge ? clamp(Number(law.line_shift_m || 0) * (law.line_shift_screen_sign || 1), minScreen, maxScreen) : 0;
    const nudgeDisabled = canNudge ? '' : 'disabled';
    let nudgeNote = 'Buttons move 10 cm · slider moves 5 cm. The verdict uses the adjusted line.';
    if (!calibOk) nudgeNote = 'Calibrate the pitch before moving the offside line.';
    else if (law.verdict === 'not_applicable') nudgeNote = 'Offside does not apply to this restart, so there is no line to move.';
    else if (!canNudge) nudgeNote = 'Pick an attacker to position the offside line.';
    const lineNudgeHtml = `
      <div class="control-row line-nudge${canNudge ? '' : ' disabled'}">
        <div class="control-label">Offside line position <span id="lineShiftReadout">${esc(lineShiftReadoutText(curScreen))}</span></div>
        <div class="line-nudge-row">
          <button type="button" class="nudge-btn" data-action="line-nudge" data-dir="-1" ${nudgeDisabled} title="Move the offside line 10 cm left in the photo">← Left</button>
          <input type="range" id="lineShiftRange" min="${minScreen.toFixed(2)}" max="${maxScreen.toFixed(2)}" step="0.05" value="${curScreen.toFixed(2)}" ${nudgeDisabled} aria-label="Move offside line left or right">
          <button type="button" class="nudge-btn" data-action="line-nudge" data-dir="1" ${nudgeDisabled} title="Move the offside line 10 cm right in the photo">Right →</button>
        </div>
        <div class="line-nudge-meta"><small>${esc(nudgeNote)}</small><button type="button" class="pc-action" data-action="reset-line" ${Math.abs(Number(law.line_shift_m || 0)) > 1e-9 ? '' : 'hidden'}>Reset line</button></div>
      </div>`;

    $('#controlsBody').innerHTML = `
      <div class="pick-grid">
        <div class="pick-card attacker">
          <div class="pc-head"><span class="pc-label att">Attacker</span><span class="pc-state">${p.options.auto_receiver ? 'AUTO' : 'PICKED'}</span></div>
          <div class="pc-name">${att ? `Player #${att.id}` : 'Not set'}</div>
          <div class="pc-sub"><small>${esc(attSub)}</small>${!p.options.auto_receiver ? '<button type="button" class="pc-action" data-action="auto-attacker">Auto pick</button>' : ''}</div>
        </div>
        <div class="pick-card defender">
          <div class="pc-head"><span class="pc-label def">2nd-last defender</span><span class="pc-state">${law.defender_manual ? 'MANUAL' : (def ? 'AUTO' : '—')}</span></div>
          <div class="pc-name">${def ? `Player #${def.id}` : (law.virtual_keeper && calibOk ? 'Assumed keeper' : 'Not set')}</div>
          <div class="pc-sub"><small>${esc(defSub)}</small>${law.defender_manual ? '<button type="button" class="pc-action" data-action="reset-defender">Reset</button>' : ''}</div>
        </div>
      </div>
      ${lineNudgeHtml}
      <div class="control-row">
        <div class="control-label">Attack direction <span>${S.options.direction === 'auto' ? 'auto-detected' : 'set manually'}</span></div>
        <div class="option-seg" role="group" aria-label="Attack direction">
          ${dirBtn('auto', 'Auto')}${dirBtn('screen_left', '← Left')}${dirBtn('screen_right', 'Right →')}
        </div>
      </div>
      <div class="control-row">
        <div class="control-label">How the phase started</div>
        <div class="select-wrap"><select id="restartSelect" aria-label="Restart type">${restartOpts}</select></div>
      </div>
      <p class="control-note">Offside line nudge and attack direction use left/right as seen in the photo. Both are converted through the camera calibration, so they stay correct on mirrored camera angles.</p>`;

    const hasOverride = !p.options.auto_receiver || p.options.defender_id != null || S.options.direction !== 'auto' || S.options.restart !== 'open_play' || Math.abs(Number(law.line_shift_m || 0)) > 1e-9;
    $('#resetAllBtn').hidden = !hasOverride;
  }

  function lineShiftCanNudge(law, calibOk) {
    return !!(calibOk && law && law.attack_dir != null && law.attack_dir !== 0 && law.offside_line_x != null
      && law.verdict !== 'not_applicable' && law.verdict !== 'undecidable' && law.line_shift_screen_sign);
  }

  // Slider / buttons are expressed in photo terms: +value = move the line to the right in the photo.
  function lineShiftScreenRange(law) {
    const lim = Array.isArray(law.line_shift_limits_m) && law.line_shift_limits_m.length === 2 ? law.line_shift_limits_m : [-3, 3];
    const sign = law.line_shift_screen_sign || 1;
    const a = Number(lim[0]) * sign, b = Number(lim[1]) * sign;
    return [Math.min(a, b), Math.max(a, b)];
  }

  function lineShiftReadoutText(screenShift) {
    const v = Number(screenShift) || 0;
    if (Math.abs(v) < 0.005) return 'Auto · 0 cm';
    const amount = Math.abs(v) < 1 ? `${Math.round(Math.abs(v) * 100)} cm` : `${Math.abs(v).toFixed(2)} m`;
    return `${amount} ${v > 0 ? 'right' : 'left'} of auto`;
  }

  // ---------------------------------------------------------------------------
  // Evidence card
  // ---------------------------------------------------------------------------
  function checkIcon(status) {
    if (status === 'pass') return `<span class="check-ic pass">${ICONS.checkSmall}</span>`;
    if (status === 'fail') return `<span class="check-ic fail">${ICONS.xSmall}</span>`;
    if (status === 'warn') return `<span class="check-ic warn">${ICONS.warnSmall}</span>`;
    return `<span class="check-ic info">${ICONS.infoSmall}</span>`;
  }

  function renderEvidence() {
    const p = S.payload, law = p.law, cal = p.calibration;
    const checks = [];
    if (cal.status === 'ok') {
      const detail = `${SOURCE_LABEL[cal.source] || 'Calibrated'} · ${cal.active_count} landmarks · ${cal.reprojection_px != null ? cal.reprojection_px.toFixed(2) : '—'} px reprojection`;
      if (cal.line_ok === false) {
        checks.push({ label: 'Camera calibrated manually', status: 'warn', detail: `Painted-line match is weak (${cal.line_score != null ? cal.line_score.toFixed(1) : '—'} / ${cal.line_threshold}) — double-check the landmarks.` });
      } else {
        checks.push({ label: 'Camera calibrated', status: 'pass', detail });
      }
    } else {
      checks.push({ label: 'Camera not calibrated', status: 'fail', detail: `Automatic solve failed: ${flagText(cal.flags)}.` });
    }
    for (const c of (law.checks || [])) checks.push(c);

    const warnings = (law.warnings || []).map((w) => `<div class="alert-box">${ICONS.warnSmall}<span>${esc(w)}</span></div>`).join('');
    const calibStrip = `
      <div class="calib-strip">
        <div class="metric"><span>Source</span><strong>${esc(SOURCE_LABEL[cal.source] || '—')}</strong></div>
        <div class="metric"><span>Reprojection</span><strong>${cal.reprojection_px != null ? cal.reprojection_px.toFixed(2) + ' px' : '—'}</strong></div>
        <div class="metric"><span>Line match</span><strong>${cal.line_score != null ? cal.line_score.toFixed(1) + ' / ' + cal.line_threshold : '—'}</strong></div>
      </div>`;

    const notes = law.notes || [];
    const mcValid = law.mc_valid, mcSamples = law.mc_samples;
    const shiftM = Number(law.line_shift_m || 0);
    const shiftWord = shiftM * (law.line_shift_screen_sign || 1) > 0 ? 'right' : 'left';
    const baseLineX = law.base_offside_line_x != null ? law.base_offside_line_x : (Math.abs(shiftM) < 1e-9 ? law.offside_line_x : null);
    const detailRows = [
      ['Governing component', (law.base_governing_line || law.governing_line) ? (law.base_governing_line || law.governing_line).replace(/^\w/, (c) => c.toUpperCase()) : '—'],
      ['Auto line x', baseLineX != null ? `${baseLineX.toFixed(2)} m` : '—'],
      ['Offside line x', law.offside_line_x != null ? `${law.offside_line_x.toFixed(2)} m` : '—'],
      ['Line nudge', Math.abs(shiftM) > 1e-9 ? `${fmtDistance(Math.abs(shiftM))} ${shiftWord} (photo)` : 'None (auto)'],
      ['2nd-last defender x', law.defender_line_x != null ? `${law.defender_line_x.toFixed(2)} m` : '—'],
      ['Ball line x', law.ball_line_x != null ? `${law.ball_line_x.toFixed(2)} m` : 'Not detected'],
      ['Halfway line x', `${(PITCH_W_M / 2).toFixed(2)} m`],
      ['Monte Carlo', `${mcValid} / ${mcSamples} valid`],
      ['MC mean margin', law.mc_mean_m != null ? `${law.mc_mean_m >= 0 ? '+' : '−'}${fmtDistance(law.mc_mean_m)}` : '—'],
      ['MC std dev (σ)', law.mc_std_m != null ? fmtDistance(law.mc_std_m) : '—'],
      ['P(beyond line)', law.p_beyond != null ? `${Math.round(law.p_beyond * 100)}%` : '—'],
      ['Uncertainty band', law.tolerance_cm != null ? `±${Math.round(law.tolerance_cm)} cm (2σ)` : '—'],
    ];
    const detailRowsHtml = detailRows.map(([k, v]) => `<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('');
    const notesHtml = notes.length ? `<div class="detail-block"><h4>Pipeline notes</h4><ul class="detail-list">${notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul></div>` : '';

    $('#evidenceBody').innerHTML = `
      ${warnings}
      <div class="check-list">
        ${checks.map((c) => `
          <div class="check-row">
            ${checkIcon(c.status)}
            <div><div class="check-title">${esc(c.label)}</div><div class="check-detail">${esc(c.detail || '')}</div></div>
          </div>`).join('')}
      </div>
      ${calibStrip}
      <div class="calib-foot">
        <small>${cal.source === 'manual' ? 'Manual landmarks confirmed by you; line check is advisory.' : 'Painted-line check: projected pitch lines vs. white paint.'}</small>
        <button type="button" class="link-btn" data-action="open-calibration">Adjust calibration ${ICONS.arrow}</button>
      </div>
      <details class="more-details">
        <summary>Measurement details &amp; pipeline notes</summary>
        <div class="details-body">
          <div class="detail-block"><h4>Numbers behind the call</h4><div class="detail-grid">${detailRowsHtml}</div></div>
          ${notesHtml}
        </div>
      </details>`;
  }

  // ---------------------------------------------------------------------------
  // Top-down tactical view
  // ---------------------------------------------------------------------------
  function topdownSvg(p) {
    const law = p.law;
    const meta = VERDICT[law.verdict] || VERDICT.undecidable;
    const vc = meta.color;
    const VW = 760, VH = 512;
    const x0 = 30, y0 = 40, w = 700, h = w * (PITCH_H_M / PITCH_W_M);
    const sx = (xm) => x0 + (xm / PITCH_W_M) * w;
    const sy = (ym) => y0 + (ym / PITCH_H_M) * h;
    const yc = y0 + h / 2;
    const u = w / PITCH_W_M; // pixels per metre
    const stripeCount = 10;
    let stripes = '';
    for (let i = 0; i < stripeCount; i++) {
      const st = x0 + (w / stripeCount) * i;
      stripes += `<rect x="${st.toFixed(1)}" y="${y0}" width="${(w / stripeCount + 0.6).toFixed(1)}" height="${h.toFixed(1)}" fill="${i % 2 === 0 ? '#12402c' : '#0f3725'}"/>`;
    }
    const penDepth = 16.5 * u, penH = 40.32 * u, gaDepth = 5.5 * u, gaH = 18.32 * u;
    const spotDist = 11 * u, arcR = 9.15 * u;
    const arcDx = (16.5 - 11) * u;
    const arcDy = Math.sqrt(Math.max(0, arcR * arcR - arcDx * arcDx));
    const mark = [];
    mark.push(`<rect x="${x0}" y="${y0}" width="${w}" height="${h}" fill="none" stroke="rgba(236,246,240,.62)" stroke-width="1.8"/>`);
    mark.push(`<line x1="${x0 + w / 2}" y1="${y0}" x2="${x0 + w / 2}" y2="${y0 + h}" stroke="rgba(236,246,240,.5)" stroke-width="1.6"/>`);
    mark.push(`<circle cx="${x0 + w / 2}" cy="${yc}" r="${(arcR).toFixed(1)}" fill="none" stroke="rgba(236,246,240,.5)" stroke-width="1.6"/>`);
    mark.push(`<circle cx="${x0 + w / 2}" cy="${yc}" r="2.2" fill="rgba(236,246,240,.65)"/>`);
    // Penalty areas and goal areas
    mark.push(`<rect x="${x0}" y="${(yc - penH / 2).toFixed(1)}" width="${penDepth.toFixed(1)}" height="${penH.toFixed(1)}" fill="none" stroke="rgba(236,246,240,.55)" stroke-width="1.6"/>`);
    mark.push(`<rect x="${(x0 + w - penDepth).toFixed(1)}" y="${(yc - penH / 2).toFixed(1)}" width="${penDepth.toFixed(1)}" height="${penH.toFixed(1)}" fill="none" stroke="rgba(236,246,240,.55)" stroke-width="1.6"/>`);
    mark.push(`<rect x="${x0}" y="${(yc - gaH / 2).toFixed(1)}" width="${gaDepth.toFixed(1)}" height="${gaH.toFixed(1)}" fill="none" stroke="rgba(236,246,240,.5)" stroke-width="1.6"/>`);
    mark.push(`<rect x="${(x0 + w - gaDepth).toFixed(1)}" y="${(yc - gaH / 2).toFixed(1)}" width="${gaDepth.toFixed(1)}" height="${gaH.toFixed(1)}" fill="none" stroke="rgba(236,246,240,.5)" stroke-width="1.6"/>`);
    // Goals
    mark.push(`<rect x="${(x0 - 11).toFixed(1)}" y="${(yc - 24).toFixed(1)}" width="11" height="48" fill="none" stroke="rgba(236,246,240,.4)" stroke-width="1.5"/>`);
    mark.push(`<rect x="${(x0 + w).toFixed(1)}" y="${(yc - 24).toFixed(1)}" width="11" height="48" fill="none" stroke="rgba(236,246,240,.4)" stroke-width="1.5"/>`);
    // Penalty spots
    mark.push(`<circle cx="${(x0 + spotDist).toFixed(1)}" cy="${yc}" r="2" fill="rgba(236,246,240,.7)"/>`);
    mark.push(`<circle cx="${(x0 + w - spotDist).toFixed(1)}" cy="${yc}" r="2" fill="rgba(236,246,240,.7)"/>`);
    // Penalty arcs
    mark.push(`<path d="M ${(x0 + penDepth).toFixed(1)} ${(yc - arcDy).toFixed(1)} A ${arcR.toFixed(1)} ${arcR.toFixed(1)} 0 0 1 ${(x0 + penDepth).toFixed(1)} ${(yc + arcDy).toFixed(1)}" fill="none" stroke="rgba(236,246,240,.55)" stroke-width="1.6"/>`);
    mark.push(`<path d="M ${(x0 + w - penDepth).toFixed(1)} ${(yc + arcDy).toFixed(1)} A ${arcR.toFixed(1)} ${arcR.toFixed(1)} 0 0 1 ${(x0 + w - penDepth).toFixed(1)} ${(yc - arcDy).toFixed(1)}" fill="none" stroke="rgba(236,246,240,.55)" stroke-width="1.6"/>`);

    // Reference lines
    let lines = '';
    const offX = law.offside_line_x;
    const differs = (a, b) => a == null || b == null || Math.abs(a - b) > 0.05;
    if (law.halfway_line_x != null && differs(law.halfway_line_x, offX)) {
      lines += `<line x1="${sx(law.halfway_line_x).toFixed(2)}" y1="${y0 - 4}" x2="${sx(law.halfway_line_x).toFixed(2)}" y2="${(y0 + h + 4).toFixed(2)}" stroke="rgba(236,244,238,.3)" stroke-width="1.6" stroke-dasharray="4 5"/>`;
    }
    if (law.ball_line_x != null && differs(law.ball_line_x, offX)) {
      lines += `<line x1="${sx(law.ball_line_x).toFixed(2)}" y1="${y0 - 6}" x2="${sx(law.ball_line_x).toFixed(2)}" y2="${(y0 + h + 6).toFixed(2)}" stroke="${BALL_COL}" stroke-width="2.4" stroke-dasharray="7 6" opacity=".85"/>`;
    }
    if (law.defender_line_x != null && differs(law.defender_line_x, offX)) {
      lines += `<line x1="${sx(law.defender_line_x).toFixed(2)}" y1="${y0 - 6}" x2="${sx(law.defender_line_x).toFixed(2)}" y2="${(y0 + h + 6).toFixed(2)}" stroke="#5ad7ff" stroke-width="2.4" stroke-dasharray="7 6" opacity=".9"/>`;
    }
    let lineLabel = '';
    if (offX != null) {
      const lx = sx(offX);
      lines += `<line x1="${lx.toFixed(2)}" y1="${y0 - 8}" x2="${lx.toFixed(2)}" y2="${(y0 + h + 8).toFixed(2)}" stroke="${vc}" stroke-width="4.2" filter="url(#td-glow)"/>`;
      if (lx > x0 + 60 && lx < x0 + w - 60) {
        const tw = 86;
        lineLabel = `<g><rect x="${(lx - tw / 2).toFixed(1)}" y="6" width="${tw}" height="19" rx="5" fill="${vc}"/><text x="${lx.toFixed(1)}" y="19.5" text-anchor="middle" font-family="'Barlow Condensed', sans-serif" font-weight="800" font-size="11.5" letter-spacing=".09em" fill="#0a130d">OFFSIDE LINE</text></g>`;
      }
    }

    // Players
    let dots = '';
    const players = (p.detections.players || []).filter((pl) => pl.pitch && pl.pitch[0] >= -2.5 && pl.pitch[0] <= PITCH_W_M + 2.5 && pl.pitch[1] >= -2.5 && pl.pitch[1] <= PITCH_H_M + 2.5);
    const ordered = [...players].sort((a, b) => (Number(a.attacker || a.defender) - Number(b.attacker || b.defender)));
    for (const pl of ordered) {
      const cx = clamp(sx(pl.pitch[0]), x0 - 4, x0 + w + 4), cy = clamp(sy(pl.pitch[1]), y0 - 4, y0 + h + 4);
      const tc = TEAM_COL[pl.team] || TEAM_COL['-1'];
      const title = `Player #${pl.id}${pl.goalkeeper ? ' (goalkeeper)' : ''}${pl.attacker ? ' · attacker' : ''}${pl.defender ? ' · 2nd-last defender' : ''}${pl.margin_m != null ? ` · ${signedDistance(pl.margin_m)}` : ''}`;
      if (pl.attacker) {
        dots += `<g><title>${esc(title)}</title><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="15" fill="${hexToRgba(vc, 0.16)}" stroke="${vc}" stroke-width="2.6"/><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7.4" fill="${tc}" stroke="#06100b" stroke-width="2.2"/></g>`;
      } else if (pl.defender) {
        dots += `<g><title>${esc(title)}</title><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="13.5" fill="rgba(90,215,255,.12)" stroke="#5ad7ff" stroke-width="2.2"/><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="${tc}" stroke="#06100b" stroke-width="2.2"/></g>`;
      } else if (pl.offside_position) {
        dots += `<g><title>${esc(title)}</title><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="rgba(255,182,46,.1)" stroke="#ffb62e" stroke-width="1.8" opacity=".95"/><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.4" fill="${tc}" stroke="#06100b" stroke-width="2.2"/></g>`;
      } else {
        dots += `<g><title>${esc(title)}</title><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.4" fill="${tc}" stroke="#06100b" stroke-width="2.2" opacity="${pl.goalkeeper ? 0.92 : 0.88}"/></g>`;
      }
    }
    // Ball
    let ballDot = '';
    const ball = p.detections.ball;
    if (ball && ball.pitch && ball.pitch[0] >= -2 && ball.pitch[0] <= PITCH_W_M + 2 && ball.pitch[1] >= -2 && ball.pitch[1] <= PITCH_H_M + 2) {
      const bx = clamp(sx(ball.pitch[0]), x0, x0 + w), by = clamp(sy(ball.pitch[1]), y0, y0 + h);
      ballDot = `<g><title>Ball</title><circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="10" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="1.5"/><circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="5" fill="#ffffff" stroke="#06100b" stroke-width="2"/></g>`;
    }

    // Attack direction pill
    const dir = law.attack_dir;
    const dirText = dir === 1 ? 'ATTACK  →' : '←  ATTACK';
    const dirEl = dir != null
      ? `<g><rect x="${x0}" y="10" width="92" height="20" rx="6" fill="rgba(255,255,255,.06)" stroke="rgba(255,255,255,.09)"/><text x="${x0 + 46}" y="24" text-anchor="middle" font-family="'Barlow Condensed', sans-serif" font-weight="700" font-size="12" letter-spacing=".1em" fill="#d6e4dc">${dirText}</text></g>`
      : '';

    return `<svg viewBox="0 0 ${VW} ${VH}" role="img" aria-label="Top-down tactical pitch view with the offside line and players">
      <defs>
        <clipPath id="td-clip"><rect x="${x0}" y="${y0}" width="${w}" height="${h}" rx="2"/></clipPath>
        <filter id="td-glow" x="-50%" y="-10%" width="200%" height="120%"><feGaussianBlur stdDeviation="3.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <rect x="0" y="0" width="${VW}" height="${VH}" rx="14" fill="#08130f"/>
      <g clip-path="url(#td-clip)">${stripes}</g>
      <g>${mark.join('')}</g>
      <g>${lines}</g>
      ${lineLabel}
      ${dirEl}
      <g>${dots}${ballDot}</g>
    </svg>`;
  }

  function renderTopdown() {
    const wrap = $('#topdownWrap');
    const p = S.payload;
    if (p.calibration.status !== 'ok') {
      wrap.innerHTML = `<div class="topdown-empty">The tactical view appears once the camera is calibrated.<br>Open <b>Calibration</b> to align the pitch landmarks.</div>`;
      return;
    }
    const verdictColor = (VERDICT[p.law.verdict] || VERDICT.undecidable).color;
    const anyAhead = (p.detections.players || []).some((pl) => pl.teammate && pl.offside_position);
    wrap.innerHTML = topdownSvg(p) + `
      <div class="mini-legend" style="justify-content:flex-start;margin-top:9px;gap:6px 12px">
        <span><i class="lg-dot" style="background:${verdictColor}"></i>Attacker${p.law.margin_m != null ? ' · ' + marginLabel(p.law) : ''}</span>
        ${p.law.defender_id != null ? '<span><i class="lg-dot cyan"></i>2nd-last defender</span>' : ''}
        ${anyAhead ? '<span><i class="lg-dot amber"></i>Offside position</span>' : ''}
      </div>`;
  }

  // ---------------------------------------------------------------------------
  // Viewer footer: interactive legend / layer toggles
  // ---------------------------------------------------------------------------
  function renderLayerChips() {
    const p = S.payload, lines = p.lines, law = p.law;
    const meta = VERDICT[law.verdict] || VERDICT.undecidable;
    const defAvailable = lines.defender != null && !lines.defender.hidden;
    const ballAvailable = lines.ball != null && !lines.ball.hidden;
    const halfAvailable = lines.halfway != null && !lines.halfway.hidden;
    const offAvailable = lines.offside != null;
    const chip = (key, label, swatch, available, title) => {
      const on = available && S.layers[key] !== false;
      const cls = 'layer-chip' + (on ? '' : ' off') + (available ? '' : ' disabled');
      return `<button type="button" class="${cls}" data-layer="${key}" ${available ? '' : 'disabled'} title="${esc(title || label)}" aria-pressed="${on}">${swatch}<span>${esc(label)}</span></button>`;
    };
    const lineSwatch = (color, dashed) => `<i class="lc-swatch ${dashed ? 'dashed' : ''}" style="color:${color}"></i>`;
    const html = [
      chip('offside', 'Offside line', lineSwatch(meta.color, false), offAvailable, 'Governing offside line'),
      chip('defender', 'Defender', lineSwatch('#5ad7ff', true), defAvailable, defAvailable ? 'Second-last opponent line' : (lines.defender && lines.defender.hidden ? 'Coincides with the offside line' : 'No separate defender line')),
      chip('ball', 'Ball line', lineSwatch(BALL_COL, true), ballAvailable, ballAvailable ? 'Ball line' : (lines.ball && lines.ball.hidden ? 'Coincides with the offside line' : 'Ball not detected')),
      chip('halfway', 'Halfway', lineSwatch('rgba(236,244,238,.55)', true), halfAvailable, halfAvailable ? 'Halfway line' : 'Coincides with the offside line'),
      `<span style="width:1px;height:16px;background:var(--line);margin:0 3px"></span>`,
      chip('players', 'Players', `<span class="lc-dots"><i style="background:#5ad7ff"></i><i style="background:#ff5f9e"></i></span>`, true, 'Player markers, boxes and ball marker'),
      chip('tags', 'Tags', `<span class="lc-letter">Aa</span>`, true, 'Labels on the image'),
    ].join('');
    $('#layerChips').innerHTML = html;
  }

  function toggleLayer(key) {
    if (!(key in S.layers)) return;
    S.layers[key] = !S.layers[key];
    renderLayerChips();
    drawReviewCanvas($('#reviewCanvas'));
  }

  // ---------------------------------------------------------------------------
  // Review canvas drawing
  // ---------------------------------------------------------------------------
  function updateZoomUi() {
    const el = $('#zoomValue');
    if (!el) return;
    el.textContent = `${Math.round(S.zoom * 100)}%`;
    const canvas = $('#reviewCanvas');
    if (canvas && S.payload && S.mode === 'review') canvas.style.width = `${Math.round(S.zoom * 100)}%`;
  }

  function setZoom(z) {
    if (S.mode !== 'review') return;
    S.zoom = clamp(Math.round(z * 100) / 100, 1, 2.5);
    updateZoomUi();
  }

  function updateCanvasCursor() {
    const canvas = $('#reviewCanvas');
    if (!canvas) return;
    if (S.mode === 'calibrate') {
      canvas.style.cursor = S.calibDragging ? 'grabbing' : (S.calibPlacement != null ? 'crosshair' : (S.calibHover != null ? 'grab' : 'default'));
    } else {
      canvas.style.cursor = S.hoverId != null ? 'pointer' : 'default';
    }
  }

  function drawPill(ctx, text, x, y, bg, fg, U, size = 14.5, weight = 800, padX = 8.5, height = 25) {
    ctx.save();
    ctx.font = `${weight} ${size * U}px "Barlow Condensed", "Arial Narrow", sans-serif`;
    // Letter spacing is not available everywhere; measure manually with spacing for a broadcast feel.
    const spacing = 0.4 * U;
    let textW = 0;
    for (const ch of text) textW += ctx.measureText(ch).width + spacing;
    textW = Math.max(0, textW - spacing);
    const w = textW + padX * 2 * U, h = height * U, r = 5.5 * U;
    roundRect(ctx, x, y, w, h, r);
    ctx.fillStyle = bg;
    ctx.shadowColor = 'rgba(0,0,0,0.35)';
    ctx.shadowBlur = 8 * U;
    ctx.shadowOffsetY = 2 * U;
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.shadowBlur = 0;
    ctx.shadowOffsetY = 0;
    ctx.textBaseline = 'middle';
    ctx.fillStyle = fg;
    let cx = x + padX * U;
    for (const ch of text) {
      ctx.fillText(ch, cx, y + h / 2 + 0.8 * U);
      cx += ctx.measureText(ch).width + spacing;
    }
    ctx.restore();
    return { x, y, w, h };
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  function rectsIntersect(a, b, pad = 0) {
    return !(a.x + a.w + pad <= b.x || b.x + b.w + pad <= a.x || a.y + a.h + pad <= b.y || b.y + b.h + pad <= a.y);
  }

  function tagWidth(ctx, text, U, size = 14.5, padX = 8.5) {
    ctx.save();
    ctx.font = `800 ${size * U}px "Barlow Condensed", "Arial Narrow", sans-serif`;
    const tw = ctx.measureText(text).width + text.length * 0.4 * U;
    ctx.restore();
    return tw + padX * 2 * U;
  }

  function placeTag(ctx, box, text, U, W, H, collisions, preferBelow = false, size = 14.5, height = 25) {
    const padX = 8.5;
    const w = tagWidth(ctx, text, U, size, padX);
    const h = height * U;
    const gap = 7 * U;
    const cx = (box.x1 + box.x2) / 2;
    const x = clamp(cx - w / 2, 6 * U, W - w - 6 * U);
    const candidates = preferBelow
      ? [{ x, y: box.y2 + gap }, { x, y: box.y1 - h - gap }, { x, y: box.y1 + gap }]
      : [{ x, y: box.y1 - h - gap }, { x, y: box.y2 + gap }, { x, y: box.y1 + gap }];
    let chosen = null, bestOverlap = Infinity;
    for (const c of candidates) {
      if (c.y < 5 * U || c.y + h > H - 5 * U) continue;
      const rect = { x: c.x, y: c.y, w, h };
      let overlap = 0;
      for (const r of collisions) {
        const ix = Math.min(rect.x + rect.w + 4 * U, r.x + r.w) - Math.max(rect.x - 4 * U, r.x);
        const iy = Math.min(rect.y + rect.h + 4 * U, r.y + r.h) - Math.max(rect.y - 4 * U, r.y);
        if (ix > 0 && iy > 0) overlap += ix * iy;
      }
      if (overlap < bestOverlap) { bestOverlap = overlap; chosen = rect; }
      if (overlap === 0) break;
    }
    if (!chosen) chosen = { x, y: candidates[0].y, w, h };
    chosen.y = clamp(chosen.y, 5 * U, H - h - 5 * U);
    return chosen;
  }

  function drawBracketBox(ctx, box, color, U, pad = 4.5) {
    const x1 = box.x1 - pad * U, y1 = box.y1 - pad * U, x2 = box.x2 + pad * U, y2 = box.y2 + pad * U;
    const len = Math.min(18 * U, (x2 - x1) * 0.32, (y2 - y1) * 0.32);
    ctx.save();
    ctx.fillStyle = hexToRgba(color, 0.065);
    roundRect(ctx, x1, y1, x2 - x1, y2 - y1, 5 * U);
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3 * U;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = hexToRgba(color, 0.55);
    ctx.shadowBlur = 10 * U;
    ctx.beginPath();
    // top-left
    ctx.moveTo(x1, y1 + len); ctx.lineTo(x1, y1); ctx.lineTo(x1 + len, y1);
    // top-right
    ctx.moveTo(x2 - len, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + len);
    // bottom-right
    ctx.moveTo(x2, y2 - len); ctx.lineTo(x2, y2); ctx.lineTo(x2 - len, y2);
    // bottom-left
    ctx.moveTo(x1 + len, y2); ctx.lineTo(x1, y2); ctx.lineTo(x1, y2 - len);
    ctx.stroke();
    ctx.restore();
  }

  function drawOverlayLine(ctx, pts, color, width, dash, U, glow = 0) {
    const [a, b] = pts;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width * U;
    ctx.lineCap = 'round';
    if (dash && dash.length) ctx.setLineDash(dash.map((v) => v * U));
    if (glow) { ctx.shadowColor = hexToRgba(color, 0.65); ctx.shadowBlur = glow * U; }
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    // Extend slightly beyond frame so round caps stay outside the visible canvas.
    ctx.beginPath();
    ctx.moveTo(a[0] - ux * 6 * U, a[1] - uy * 6 * U);
    ctx.lineTo(b[0] + ux * 6 * U, b[1] + uy * 6 * U);
    ctx.stroke();
    ctx.restore();
  }

  function pickOffsideAnchor(ctx, pts, players, W, H, U, txt, collisions) {
    const [a, b] = pts;
    const w = tagWidth(ctx, txt, U, 14.5, 9) + 18 * U, h = 26 * U + 10 * U;
    const centers = players.filter((pl) => pl.attacker || pl.defender || pl.offside_position)
      .map((pl) => ({ x: (pl.box[0] + pl.box[2]) / 2, y: (pl.box[1] + pl.box[3]) / 2 }));
    let best = null, bestScore = -Infinity, fallback = null;
    for (const t of [0.12, 0.22, 0.32, 0.44, 0.56, 0.68, 0.78, 0.88]) {
      const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
      const rect = { x: x - w / 2, y: y - h / 2, w, h };
      if (!fallback) fallback = { x, y };
      if (rect.x < 8 * U || rect.x + w > W - 8 * U || rect.y < 8 * U || rect.y + h > H - 8 * U) continue;
      let overlap = 0;
      for (const r of collisions) {
        const ix = Math.min(rect.x + rect.w, r.x + r.w) - Math.max(rect.x, r.x);
        const iy = Math.min(rect.y + rect.h, r.y + r.h) - Math.max(rect.y, r.y);
        if (ix > 0 && iy > 0) overlap += ix * iy;
      }
      let d = 1e9;
      for (const c of centers) d = Math.min(d, Math.hypot(c.x - x, c.y - y));
      if (!centers.length) d = 500 * U;
      const score = d - overlap / (U * U) * 2.2;
      if (score > bestScore) { bestScore = score; best = { x, y }; }
    }
    return best || fallback || { x: clamp(a[0] + (b[0] - a[0]) * 0.25, 95 * U, W - 95 * U), y: clamp(a[1] + (b[1] - a[1]) * 0.25, 78 * U, H - 78 * U) };
  }

  function drawBallMarker(ctx, ball, U, W, H, labels, collisions) {
    const [x1, y1, x2, y2] = ball.box;
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    const r = Math.max(15 * U, Math.max(x2 - x1, y2 - y1) * 0.7 + 8 * U);
    ctx.save();
    ctx.fillStyle = 'rgba(5,12,9,0.22)';
    ctx.beginPath(); ctx.arc(cx, cy, r + 5 * U, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = BALL_COL;
    ctx.lineWidth = 2.6 * U;
    ctx.shadowColor = hexToRgba(BALL_COL, 0.65);
    ctx.shadowBlur = 10 * U;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    ctx.shadowColor = 'transparent'; ctx.shadowBlur = 0;
    // little corner ticks on the ring
    ctx.lineWidth = 1.7 * U;
    for (let k = 0; k < 4; k++) {
      const ang = Math.PI / 4 + k * Math.PI / 2;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(ang) * (r - 4 * U), cy + Math.sin(ang) * (r - 4 * U));
      ctx.lineTo(cx + Math.cos(ang) * (r + 5 * U), cy + Math.sin(ang) * (r + 5 * U));
      ctx.stroke();
    }
    ctx.restore();
    if (labels) {
      const txt = 'BALL';
      const w = tagWidth(ctx, txt, U, 12.5, 7.5), h = 21 * U;
      const tx = clamp(cx + r + 6 * U, 6 * U, W - w - 6 * U);
      const ty = clamp(cy - h - 5 * U, 6 * U, H - h - 6 * U);
      const rect = { x: tx, y: ty, w, h };
      if (!collisions.some((rct) => rectsIntersect(rect, rct, 2 * U))) {
        drawPill(ctx, txt, tx, ty, BALL_COL, '#1b1605', U, 12.5, 800, 7.5, 21);
        collisions.push(rect);
      }
    }
  }

  function drawReviewCanvas(canvas, opt = {}) {
    const p = S.payload, img = S.img;
    if (!p || !img) return;
    const W = img.naturalWidth, H = img.naturalHeight;
    const U = W / 1280;
    const exportMode = !!opt.export;
    const footerH = exportMode ? Math.round(132 * U) : 0;
    canvas.width = W;
    canvas.height = H + footerH;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, W, H);
    ctx.save();
    ctx.beginPath(); ctx.rect(0, 0, W, H); ctx.clip();

    const law = p.law, lines = p.lines || {}, cal = p.calibration;
    const meta = VERDICT[law.verdict] || VERDICT.undecidable;
    const vc = meta.color;
    const layers = S.layers;
    const tagsOn = layers.tags !== false;
    const playersOn = layers.players !== false;
    const collisions = [];

    // ---- Reference lines ----
    if (layers.halfway !== false && lines.halfway && !lines.halfway.hidden) {
      drawOverlayLine(ctx, lines.halfway.points, HALFWAY_COL, 2.0, [10, 10], U, 0);
    }
    if (layers.ball !== false && lines.ball && !lines.ball.hidden) {
      drawOverlayLine(ctx, lines.ball.points, BALL_COL, 2.8, [12, 9], U, 2.2);
    }
    if (layers.defender !== false && lines.defender && !lines.defender.hidden) {
      drawOverlayLine(ctx, lines.defender.points, '#5ad7ff', 2.9, [12, 9], U, 2.2);
    }

    // ---- Offside line ----
    let offsideLabelAnchor = null;
    if (layers.offside !== false && lines.offside) {
      const pts = lines.offside.points;
      const a = pts[0], b = pts[1];
      // soft dark halo for contrast, then coloured glow line
      ctx.save();
      ctx.globalAlpha = 0.35;
      drawOverlayLine(ctx, pts, 'rgba(0,0,0,0.85)', 8.0, [], U, 0);
      ctx.restore();
      drawOverlayLine(ctx, pts, vc, 4.4, [], U, 15);
      // tiny perpendicular end ticks
      const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len, ny = dx / len;
      ctx.save();
      ctx.strokeStyle = vc; ctx.lineWidth = 3.2 * U; ctx.lineCap = 'round';
      for (const pt of [a, b]) {
        ctx.beginPath();
        ctx.moveTo(pt[0] - nx * 7 * U, pt[1] - ny * 7 * U);
        ctx.lineTo(pt[0] + nx * 7 * U, pt[1] + ny * 7 * U);
        ctx.stroke();
      }
      ctx.restore();
    }

    // ---- Player markers & subtle boxes ----
    const players = p.detections.players || [];
    // draw ordinary boxes & markers first
    for (const pl of players) {
      if (pl.attacker || pl.defender) continue;
      const [x1, y1, x2, y2] = pl.box;
      const box = { x1, y1, x2, y2 };
      if (playersOn) {
        if (layers.tags !== false) {
          ctx.save();
          ctx.strokeStyle = 'rgba(240,248,242,0.2)';
          ctx.lineWidth = 1.1 * U;
          ctx.setLineDash([4 * U, 4 * U]);
          roundRect(ctx, x1, y1, x2 - x1, y2 - y1, 3 * U);
          ctx.stroke();
          ctx.restore();
        }
        const fx = (x1 + x2) / 2, fy = y2;
        const tc = TEAM_COL[pl.team] || TEAM_COL['-1'];
        const r = (pl.offside_position ? 6.3 : 5.2) * U;
        ctx.save();
        ctx.fillStyle = tc;
        ctx.strokeStyle = '#05100b';
        ctx.lineWidth = 1.8 * U;
        ctx.beginPath(); ctx.arc(fx, fy, r, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        if (pl.goalkeeper) {
          ctx.strokeStyle = 'rgba(255,255,255,0.85)';
          ctx.lineWidth = 1.4 * U;
          ctx.beginPath(); ctx.arc(fx, fy, r + 3.2 * U, 0, Math.PI * 2); ctx.stroke();
        }
        if (pl.offside_position) {
          ctx.strokeStyle = '#ffb62e';
          ctx.lineWidth = 2.2 * U;
          ctx.shadowColor = 'rgba(255,182,46,0.55)';
          ctx.shadowBlur = 8 * U;
          ctx.beginPath(); ctx.arc(fx, fy, 9.5 * U, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.restore();
      }
    }

    // ---- Ball ----
    if (playersOn && p.detections.ball) drawBallMarker(ctx, p.detections.ball, U, W, H, false, collisions);

    // ---- Selected attacker & defender ----
    const attacker = players.find((pl) => pl.attacker) || null;
    const defender = players.find((pl) => pl.defender) || null;
    const attackerTagText = attacker
      ? `ATTACKER${law.margin_m != null ? '   ' + signedDistance(law.margin_m) : ''}`
      : null;
    const defenderTagText = defender ? `2ND-LAST DEFENDER${law.defender_manual ? '  ·  MANUAL' : ''}` : null;
    let attackerTag = null;
    if (attacker) {
      const box = { x1: attacker.box[0], y1: attacker.box[1], x2: attacker.box[2], y2: attacker.box[3] };
      const boxCol = law.verdict === 'undecidable' || law.verdict === 'not_applicable' ? '#f2f6ee' : vc;
      drawBracketBox(ctx, box, boxCol, U);
      if (tagsOn && attackerTagText) {
        attackerTag = placeTag(ctx, box, attackerTagText, U, W, H, collisions, false);
        drawPill(ctx, attackerTagText, attackerTag.x, attackerTag.y, boxCol, '#08110c', U);
        collisions.push(attackerTag);
      }
      // marker dot at feet
      if (playersOn) {
        const fx = (box.x1 + box.x2) / 2, fy = box.y2;
        ctx.save();
        ctx.fillStyle = TEAM_COL[attacker.team] || TEAM_COL['-1'];
        ctx.strokeStyle = '#05100b'; ctx.lineWidth = 1.8 * U;
        ctx.beginPath(); ctx.arc(fx, fy, 5.5 * U, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.restore();
      }
    }
    if (defender) {
      const box = { x1: defender.box[0], y1: defender.box[1], x2: defender.box[2], y2: defender.box[3] };
      drawBracketBox(ctx, box, '#5ad7ff', U);
      if (tagsOn && defenderTagText) {
        let rect = placeTag(ctx, box, defenderTagText, U, W, H, collisions, false);
        if (attackerTag && rectsIntersect(rect, attackerTag, 3 * U)) {
          rect = placeTag(ctx, box, defenderTagText, U, W, H, collisions, true);
        }
        drawPill(ctx, defenderTagText, rect.x, rect.y, '#5ad7ff', '#04161c', U);
        collisions.push(rect);
      }
      if (playersOn) {
        const fx = (box.x1 + box.x2) / 2, fy = box.y2;
        ctx.save();
        ctx.fillStyle = TEAM_COL[defender.team] || TEAM_COL['-1'];
        ctx.strokeStyle = '#05100b'; ctx.lineWidth = 1.8 * U;
        ctx.beginPath(); ctx.arc(fx, fy, 5.5 * U, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        ctx.restore();
      }
    }

    // ---- Main offside line label ----
    if (tagsOn && layers.offside !== false && lines.offside) {
      const gov = law.governing_line;
      let txt = 'OFFSIDE LINE' + (gov === 'ball' ? '  ·  BALL' : gov === 'halfway' ? '  ·  HALFWAY' : '');
      const shiftVal = Number(law.line_shift_m || 0);
      if (Math.abs(shiftVal) > 1e-9) {
        const dirWord = shiftVal * (law.line_shift_screen_sign || 1) > 0 ? 'RIGHT' : 'LEFT';
        const amt = Math.abs(shiftVal) < 1 ? `${Math.round(Math.abs(shiftVal) * 100)} CM` : `${Math.abs(shiftVal).toFixed(2)} M`;
        txt += `  ·  NUDGED ${amt} ${dirWord}`;
      }
      offsideLabelAnchor = pickOffsideAnchor(ctx, lines.offside.points, players, W, H, U, txt, collisions);
      const w = tagWidth(ctx, txt, U, 14.5, 9);
      const h = 26 * U;
      const x = clamp(offsideLabelAnchor.x - w / 2, 8 * U, W - w - 8 * U);
      const y = clamp(offsideLabelAnchor.y - h / 2, 8 * U, H - h - 8 * U);
      drawPill(ctx, txt, x, y, vc, '#08110c', U, 14.5, 800, 9, 26);
    }

    // ---- Hover highlight ----
    if (!exportMode && S.hoverId != null) {
      const hp = players.find((pl) => pl.id === S.hoverId);
      if (hp) {
        const [x1, y1, x2, y2] = hp.box;
        if (!(hp.attacker || hp.defender)) {
          ctx.save();
          ctx.strokeStyle = 'rgba(255,255,255,0.9)';
          ctx.lineWidth = 1.8 * U;
          ctx.setLineDash([6 * U, 5 * U]);
          roundRect(ctx, x1 - 4 * U, y1 - 4 * U, x2 - x1 + 8 * U, y2 - y1 + 8 * U, 5 * U);
          ctx.stroke();
          ctx.restore();
          const text = S.pickMode === 'defender' && hp.id !== law.attacker_id ? `MAKE DEFENDER · #${hp.id}` : `SELECT #${hp.id}${hp.goalkeeper ? ' · GK' : ''}`;
          const tw = tagWidth(ctx, text, U, 13.5);
          const tx = clamp((x1 + x2) / 2 - tw / 2, 6 * U, W - tw - 6 * U);
          let ty = y1 - 8 * U - 23 * U;
          if (ty < 6 * U) ty = y2 + 8 * U;
          if (ty > H - 28 * U) ty = y1 + 8 * U;
          drawPill(ctx, text, tx, clamp(ty, 6 * U, H - 28 * U), 'rgba(8,18,14,0.92)', '#f4f8f4', U, 13.5, 700, 8, 23);
        }
      }
    }

    ctx.restore(); // end image clip

    // ---- Export footer ----
    if (exportMode) {
      const fy = H;
      const grad = ctx.createLinearGradient(0, fy, 0, fy + footerH);
      grad.addColorStop(0, '#0c1a15');
      grad.addColorStop(1, '#07110d');
      ctx.fillStyle = grad;
      ctx.fillRect(0, fy, W, footerH);
      ctx.fillStyle = vc;
      ctx.fillRect(0, fy, W, 4 * U);
      // brand
      ctx.fillStyle = '#ccff4d';
      ctx.font = `800 ${32 * U}px "Barlow Condensed", "Arial Narrow", sans-serif`;
      ctx.textBaseline = 'alphabetic';
      ctx.fillText('OFFSIDE', 42 * U, fy + 52 * U);
      const bw = ctx.measureText('OFFSIDE').width;
      ctx.fillStyle = '#f3f6ee';
      ctx.fillText('IQ', 42 * U + bw + 2 * U, fy + 52 * U);
      ctx.fillStyle = '#8ea198';
      ctx.font = `600 ${12.5 * U}px "Inter", sans-serif`;
      ctx.fillText('LAW 11 REVIEW  ·  PERSPECTIVE-CORRECTED OFFSIDE LINE', 42 * U, fy + 76 * U);
      // verdict centre
      const label = meta.label;
      ctx.fillStyle = vc;
      ctx.font = `800 ${42 * U}px "Barlow Condensed", "Arial Narrow", sans-serif`;
      const vw = ctx.measureText(label).width;
      ctx.fillText(label, W / 2 - vw / 2, fy + 58 * U);
      ctx.fillStyle = '#f2f6ee';
      ctx.font = `600 ${21 * U}px "Barlow Condensed", "Arial Narrow", sans-serif`;
      const mtxt = verdictHeadline(law) + (law.confidence != null ? `  ·  ${Math.round(law.confidence * 100)}% model agreement` : (law.leaning ? `  ·  leans ${law.leaning} ${Math.round((law.leaning_probability || 0) * 100)}%` : ''));
      const mw = ctx.measureText(mtxt).width;
      ctx.fillText(mtxt, W / 2 - mw / 2, fy + 86 * U);
      // right meta
      ctx.textAlign = 'right';
      ctx.fillStyle = '#c8d8cf';
      ctx.font = `600 ${16 * U}px "Barlow Condensed", "Arial Narrow", sans-serif`;
      ctx.fillText(`${SOURCE_LABEL[cal.source] || 'Calibration'}  ·  105 × 68 m pitch`, W - 42 * U, fy + 52 * U);
      ctx.fillStyle = '#7f948a';
      ctx.font = `500 ${12 * U}px "Inter", sans-serif`;
      ctx.fillText('Single-photo estimate. Tight calls are reported as too close to call.', W - 42 * U, fy + 76 * U);
      ctx.textAlign = 'left';
    }
  }

  // ---------------------------------------------------------------------------
  // Calibration canvas
  // ---------------------------------------------------------------------------
  function computeCalibView(W, H, points) {
    const pad = Math.max(W, H) * 0.06;
    let minX = 0, maxX = W, minY = 0, maxY = H;
    for (const pt of points) {
      minX = Math.min(minX, pt.x); maxX = Math.max(maxX, pt.x);
      minY = Math.min(minY, pt.y); maxY = Math.max(maxY, pt.y);
    }
    minX -= pad; maxX += pad; minY -= pad; maxY += pad;
    const bw = maxX - minX, bh = maxY - minY;
    const scale = Math.min(1600 / bw, 1250 / bh);
    const cw = Math.max(600, Math.round(bw * scale));
    const ch = Math.max(360, Math.round(bh * scale));
    return { scale, ox: -minX * scale, oy: -minY * scale, cw, ch, W, H };
  }

  function calibToCanvas(pt) {
    const v = S.calibView;
    return { x: v.ox + pt.x * v.scale, y: v.oy + pt.y * v.scale };
  }

  function calibPointer(e) {
    const canvas = $('#reviewCanvas'), v = S.calibView;
    const rect = canvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) * (canvas.width / rect.width);
    const cy = (e.clientY - rect.top) * (canvas.height / rect.height);
    return { cx, cy, x: (cx - v.ox) / v.scale, y: (cy - v.oy) / v.scale };
  }

  function calibHandleAt(cx, cy) {
    if (!S.calibView) return null;
    let best = null, bestD = 26;
    // When a handle is selected, prefer it so overlapping handles can still be dragged precisely.
    if (S.calibSelected != null) {
      const sel = S.calibPoints.find((pt) => pt.index === S.calibSelected);
      if (sel) {
        const c = calibToCanvas(sel);
        if (Math.hypot(c.x - cx, c.y - cy) <= 30) return sel;
      }
    }
    for (const pt of S.calibPoints) {
      const c = calibToCanvas(pt);
      const d = Math.hypot(c.x - cx, c.y - cy);
      if (d < bestD) { bestD = d; best = pt; }
    }
    return best;
  }

  function drawCalibrationCanvas() {
    const p = S.payload, img = S.img;
    if (!p || !img) return;
    const canvas = $('#reviewCanvas');
    const W = img.naturalWidth, H = img.naturalHeight;
    if (!S.calibView) S.calibView = computeCalibView(W, H, S.calibPoints);
    const v = S.calibView;
    canvas.width = v.cw;
    canvas.height = v.ch;
    canvas.style.width = '100%';
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#050b09';
    ctx.fillRect(0, 0, v.cw, v.ch);
    // faint dot grid background
    ctx.save();
    ctx.fillStyle = 'rgba(255,255,255,0.045)';
    for (let x = 20; x < v.cw; x += 36) for (let y = 20; y < v.ch; y += 36) { ctx.beginPath(); ctx.arc(x, y, 1.1, 0, Math.PI * 2); ctx.fill(); }
    ctx.restore();

    const ix = v.ox, iy = v.oy, iw = W * v.scale, ih = H * v.scale;
    ctx.save();
    ctx.shadowColor = 'rgba(0,0,0,0.55)'; ctx.shadowBlur = 26; ctx.shadowOffsetY = 8;
    ctx.drawImage(img, ix, iy, iw, ih);
    ctx.restore();
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.lineWidth = 1.5;
    ctx.strokeRect(ix + 0.75, iy + 0.75, iw - 1.5, ih - 1.5);
    ctx.restore();

    // Projected pitch markings (cyan)
    const cal = p.calibration;
    ctx.save();
    ctx.strokeStyle = 'rgba(90,215,255,0.9)';
    ctx.lineWidth = 3.4;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = 'rgba(0,0,0,0.6)';
    ctx.shadowBlur = 4;
    for (const poly of (cal.markings || [])) {
      if (!poly || poly.length < 2) continue;
      ctx.beginPath();
      ctx.moveTo(v.ox + poly[0][0] * v.scale, v.oy + poly[0][1] * v.scale);
      for (let i = 1; i < poly.length; i++) ctx.lineTo(v.ox + poly[i][0] * v.scale, v.oy + poly[i][1] * v.scale);
      ctx.stroke();
    }
    ctx.restore();

    // keypoint metadata
    const metaMap = new Map((cal.keypoints || []).map((k) => [k.index, k]));

    // selected handle line/glow
    const selected = S.calibSelected != null ? S.calibPoints.find((pt) => pt.index === S.calibSelected) : null;
    if (selected) {
      const c = calibToCanvas(selected);
      ctx.save();
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 5]);
      ctx.beginPath(); ctx.moveTo(c.x - 34, c.y); ctx.lineTo(c.x + 34, c.y); ctx.moveTo(c.x, c.y - 34); ctx.lineTo(c.x, c.y + 34); ctx.stroke();
      ctx.restore();
    }

    // handles
    const ordered = [...S.calibPoints].sort((a, b) => Number(a.index === S.calibSelected) - Number(b.index === S.calibSelected));
    for (const pt of ordered) {
      const c = calibToCanvas(pt);
      const meta = metaMap.get(pt.index);
      const inlier = meta ? meta.inlier : true;
      const isSel = pt.index === S.calibSelected;
      const base = isSel ? '#ffffff' : (inlier ? '#ccff4d' : '#ff6b5e');
      const r = isSel ? 16 : 13.5;
      ctx.save();
      if (isSel) {
        ctx.strokeStyle = '#ccff4d'; ctx.lineWidth = 3.5;
        ctx.shadowColor = 'rgba(204,255,77,0.7)'; ctx.shadowBlur = 14;
        ctx.beginPath(); ctx.arc(c.x, c.y, r + 7, 0, Math.PI * 2); ctx.stroke();
        ctx.shadowColor = 'transparent'; ctx.shadowBlur = 0;
      }
      ctx.fillStyle = base;
      ctx.strokeStyle = '#06100b';
      ctx.lineWidth = 2.6;
      ctx.shadowColor = 'rgba(0,0,0,0.55)'; ctx.shadowBlur = 10; ctx.shadowOffsetY = 3;
      ctx.beginPath(); ctx.arc(c.x, c.y, r, 0, Math.PI * 2); ctx.fill();
      ctx.shadowColor = 'transparent'; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
      ctx.stroke();
      ctx.fillStyle = '#06100b';
      ctx.font = `700 ${Math.round(r * 0.95)}px "Barlow Condensed", "Arial Narrow", sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(pt.index), c.x, c.y + 1);
      ctx.restore();
    }

    // placement ghost
    if (S.calibPlacement != null && S.calibHover) {
      const { cx, cy } = S.calibHover;
      ctx.save();
      ctx.fillStyle = 'rgba(255,182,46,0.22)';
      ctx.strokeStyle = '#ffb62e';
      ctx.lineWidth = 3;
      ctx.setLineDash([6, 5]);
      ctx.beginPath(); ctx.arc(cx, cy, 15, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = '#ffd98a';
      ctx.font = '700 13px "Barlow Condensed", sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(S.calibPlacement), cx, cy + 1);
      ctx.restore();
    }
    canvas.style.cursor = S.calibDragging ? 'grabbing' : (S.calibPlacement != null ? 'crosshair' : (S.calibHover != null ? 'grab' : 'default'));
  }

  function scheduleCalibHover(e) {
    if (S.mode !== 'calibrate' || !S.calibView || S.calibDragging) return;
    const pt = calibPointer(e);
    if (S.calibPlacement != null) {
      S.calibHover = { cx: pt.cx, cy: pt.cy, x: pt.x, y: pt.y };
      drawCalibrationCanvas();
    } else {
      const h = calibHandleAt(pt.cx, pt.cy);
      const hoverChanged = (h ? h.index : null) !== S.calibHover;
      S.calibHover = h ? h.index : null;
      if (hoverChanged) drawCalibrationCanvas();
    }
  }

  function onCalibPointerDown(e) {
    if (S.mode !== 'calibrate' || S.busy || !S.calibView) return;
    e.preventDefault();
    const canvas = $('#reviewCanvas');
    const pt = calibPointer(e);
    if (S.calibPlacement != null) {
      const idx = S.calibPlacement;
      const W = S.img.naturalWidth, H = S.img.naturalHeight;
      const newPoint = { index: idx, x: clamp(pt.x, -0.45 * W, 1.45 * W), y: clamp(pt.y, -0.45 * H, 1.45 * H) };
      S.calibPoints = S.calibPoints.filter((p) => p.index !== idx);
      S.calibPoints.push(newPoint);
      S.calibPlacement = null;
      S.calibSelected = idx;
      S.calibHover = newPoint;
      updateHint();
      renderCalibPanel();
      applyCalibration();
      return;
    }
    const hit = calibHandleAt(pt.cx, pt.cy);
    if (hit) {
      S.calibSelected = hit.index;
      S.calibDragging = hit.index;
      S.calibMoved = false;
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* noop */ }
      updateHint();
      renderCalibPanel();
      drawCalibrationCanvas();
    } else {
      S.calibSelected = null;
      updateHint();
      renderCalibPanel();
      drawCalibrationCanvas();
    }
  }

  function onCalibPointerMove(e) {
    if (S.mode !== 'calibrate' || !S.calibView) return;
    if (S.calibDragging != null) {
      const pt = calibPointer(e);
      const target = S.calibPoints.find((p) => p.index === S.calibDragging);
      if (target) {
        const W = S.img.naturalWidth, H = S.img.naturalHeight;
        target.x = clamp(pt.x, -0.6 * W, 1.6 * W);
        target.y = clamp(pt.y, -0.6 * H, 1.6 * H);
        S.calibMoved = true;
        drawCalibrationCanvas();
      }
    } else {
      scheduleCalibHover(e);
    }
  }

  function onCalibPointerUp(e) {
    if (S.mode !== 'calibrate') return;
    if (S.calibDragging != null) {
      const canvas = $('#reviewCanvas');
      try { canvas.releasePointerCapture(e.pointerId); } catch (err) { /* noop */ }
      const moved = S.calibMoved;
      S.calibDragging = null;
      S.calibMoved = false;
      updateHint();
      if (moved) { applyCalibration(); } else { drawCalibrationCanvas(); }
    }
  }

  async function applyCalibration() {
    if (!S.payload || S.busy) return;
    const pts = {};
    for (const pt of S.calibPoints) pts[String(pt.index)] = [round2(pt.x), round2(pt.y)];
    await requestCalibration({ keypoints: pts, options: calibrationOptions() });
  }

  async function requestCalibration(body) {
    if (!S.payload || S.busy) return;
    S.busy = true;
    setBusy(true);
    const seq = ++S.reqSeq;
    try {
      const data = await api(`/api/sessions/${S.payload.id}/calibrate`, { method: 'POST', json: body });
      if (seq !== S.reqSeq) return;
      applyPayloadState(data);
    } catch (err) {
      if (seq === S.reqSeq) {
        showToast(err.message || 'Calibration could not be updated.', true);
        // Restore draft from the last server-confirmed landmarks.
        S.calibPoints = (S.payload.calibration.keypoints || []).map((k) => ({ index: k.index, x: k.x, y: k.y }));
        S.calibView = null;
        if (S.mode === 'calibrate') { renderCalibPanel(); drawCalibrationCanvas(); }
      }
    } finally {
      if (seq === S.reqSeq) { S.busy = false; setBusy(false); }
    }
  }

  function startPlacement(index) {
    if (S.busy) return;
    S.calibPlacement = index;
    S.calibSelected = null;
    S.calibHover = null;
    updateHint();
    renderCalibPanel();
    drawCalibrationCanvas();
  }

  async function removeLandmark(index) {
    if (S.busy) return;
    S.calibPoints = S.calibPoints.filter((p) => p.index !== index);
    if (S.calibSelected === index) S.calibSelected = null;
    if (S.calibPlacement === index) S.calibPlacement = null;
    S.calibView = null;
    renderCalibPanel();
    drawCalibrationCanvas();
    await applyCalibration();
  }

  function renderCalibPanel() {
    const p = S.payload, cal = p.calibration;
    const summary = $('#calibSummary');
    const activeCount = S.calibPoints.length;
    const failed = cal.status !== 'ok';
    let badgeCls = 'cs-badge', badgeTxt = 'Solved';
    let title = cal.source === 'manual' ? 'Manual calibration active' : 'Pitch solved automatically';
    if (failed) { badgeCls = 'cs-badge fail'; badgeTxt = 'Not solved'; title = 'Calibration not solved'; }
    else if (cal.line_ok === false) { badgeCls = 'cs-badge warn'; badgeTxt = 'Check paint'; title = 'Calibrated — verify against paint'; }
    let extra = '';
    if (failed) extra = `<div class="cs-flags">${esc(flagText(cal.flags))}. Add or drag landmarks until the cyan lines sit on the painted pitch markings.</div>`;
    else if (cal.line_ok === false) extra = `<div class="cs-flags">The fit is accepted because you placed the landmarks, but the painted-line agreement is weak (${cal.line_score != null ? cal.line_score.toFixed(1) : '—'} / ${cal.line_threshold}). Double-check the cyan lines.</div>`;
    else if (cal.source === 'manual') extra = `<div class="cs-flags">${activeCount} manual landmark${activeCount === 1 ? '' : 's'} confirmed. Line match ${cal.line_score != null ? cal.line_score.toFixed(1) : '—'} / ${cal.line_threshold}.</div>`;
    summary.innerHTML = `
      <div class="cs-head"><span class="cs-title">${esc(title)}</span><span class="${badgeCls}">${badgeTxt}</span></div>
      <div class="cs-metrics">
        <span>Active <b>${activeCount}</b></span>
        <span>Reproj <b>${cal.reprojection_px != null ? cal.reprojection_px.toFixed(2) + ' px' : '—'}</b></span>
        <span>Line match <b>${cal.line_score != null ? cal.line_score.toFixed(1) + ' / ' + cal.line_threshold : '—'}</b></span>
      </div>
      ${extra}`;

    // Banner on canvas
    const banner = $('#calibBanner');
    if (failed) {
      banner.className = 'calib-banner';
      banner.textContent = `Calibration not solved: ${flagText(cal.flags)}. Drag or add at least four spread-out landmarks.`;
      banner.hidden = false;
    } else if (cal.line_ok === false) {
      banner.className = 'calib-banner warn';
      banner.textContent = `Fit accepted from your landmarks, but the pitch lines only loosely match the paint (${cal.line_score != null ? cal.line_score.toFixed(1) : '—'} / ${cal.line_threshold}). Check the cyan overlay.`;
      banner.hidden = false;
    } else {
      banner.hidden = true;
    }

    // Landmark list
    const activeMap = new Map(S.calibPoints.map((pt) => [pt.index, pt]));
    const metaMap = new Map((cal.keypoints || []).map((k) => [k.index, k]));
    const list = $('#landmarkList');
    const orderedLms = [...(p.landmarks || [])].sort((a, b) => (Number(activeMap.has(b.index)) - Number(activeMap.has(a.index))) || (a.index - b.index));
    list.innerHTML = orderedLms.map((lm) => {
      const active = activeMap.has(lm.index);
      const meta = metaMap.get(lm.index);
      const isSel = S.calibSelected === lm.index;
      const isPlacing = S.calibPlacement === lm.index;
      const outlier = active && meta && meta.inlier === false;
      const cls = ['lm-item', active ? 'active' : '', outlier ? 'outlier' : '', isSel ? 'selected' : '', isPlacing ? 'placing' : ''].join(' ');
      const state = isPlacing ? 'Click photo' : !active ? 'Add' : outlier ? 'Outlier' : 'On pitch';
      return `<div class="${cls}" data-lm-row="${lm.index}">
        <button type="button" class="lm-row-main" data-lm="${lm.index}" title="${esc(lm.name)}">
          <span class="lm-num">${lm.index}</span>
          <span class="lm-name">${esc(lm.name)}</span>
          <span class="lm-state">${state}</span>
        </button>
        ${active ? `<button type="button" class="lm-remove" data-remove-lm="${lm.index}" aria-label="Remove landmark ${lm.index}" title="Remove landmark">×</button>` : ''}
      </div>`;
    }).join('');
    $('#lmCount').textContent = String(activeCount);
    $('#calibCancelPlacementBtn').hidden = S.calibPlacement == null;
  }

  // ---------------------------------------------------------------------------
  // Rerun / options / busy state
  // ---------------------------------------------------------------------------
  function currentOptionsPayload(overrides = {}) {
    return {
      receiver_id: S.options.receiver_id,
      defender_id: S.options.defender_id,
      direction: S.options.direction,
      restart: S.options.restart,
      line_shift_m: Number(S.options.line_shift_m || 0),
      ...overrides,
    };
  }

  function calibrationOptions() {
    // Geometry changes with calibration, so a manual line nudge is cleared while recalibrating.
    return { ...currentOptionsPayload(), line_shift_m: 0 };
  }

  function commitLineShiftScreen(screenShiftMetres) {
    const law = S.payload?.law;
    if (!law || S.busy) return;
    const sign = law.line_shift_screen_sign || 1;
    const lim = Array.isArray(law.line_shift_limits_m) && law.line_shift_limits_m.length === 2 ? law.line_shift_limits_m : [-3, 3];
    const targetDepth = round2(clamp(Number(screenShiftMetres) * sign, Number(lim[0]), Number(lim[1])));
    if (Math.abs(targetDepth - Number(S.options.line_shift_m || 0)) < 0.005) return;
    rerun({ line_shift_m: targetDepth });
  }

  function setBusy(flag) {
    const el = $('#rerunOverlay');
    if (el) el.hidden = !flag;
  }

  async function rerun(overrides = {}, opts = {}) {
    if (!S.payload || S.busy) return;
    S.busy = true;
    setBusy(true);
    const seq = ++S.reqSeq;
    const payload = currentOptionsPayload(overrides);
    try {
      const data = await api(`/api/sessions/${S.payload.id}/analyze`, { method: 'POST', json: payload });
      if (seq !== S.reqSeq) return;
      applyPayloadState(data);
    } catch (err) {
      if (seq === S.reqSeq) showToast(err.message || 'Could not recalculate the decision.', true);
    } finally {
      if (seq === S.reqSeq) { S.busy = false; setBusy(false); }
    }
  }

  // ---------------------------------------------------------------------------
  // Canvas pointer events
  // ---------------------------------------------------------------------------
  function reviewPointer(e) {
    const canvas = $('#reviewCanvas'), img = S.img;
    if (!img) return { x: 0, y: 0, U: 1 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: (e.clientX - rect.left) * (img.naturalWidth / rect.width),
      y: (e.clientY - rect.top) * (img.naturalHeight / rect.height),
      U: img.naturalWidth / 1280,
    };
  }

  function playerAtPoint(x, y, U) {
    const players = S.payload?.detections?.players || [];
    let best = null, bestArea = Infinity;
    const pad = 6 * U;
    for (const pl of players) {
      const [x1, y1, x2, y2] = pl.box;
      if (x >= x1 - pad && x <= x2 + pad && y >= y1 - pad && y <= y2 + pad) {
        const area = (x2 - x1) * (y2 - y1);
        if (area < bestArea) { bestArea = area; best = pl; }
      }
    }
    if (best) return best;
    // nearest feet point as a forgiving fallback
    let bestD = 26 * U;
    for (const pl of players) {
      const fx = (pl.box[0] + pl.box[2]) / 2, fy = pl.box[3];
      const d = Math.hypot(fx - x, fy - y);
      if (d < bestD) { bestD = d; best = pl; }
    }
    return best;
  }

  function onCanvasPointerDown(e) {
    if (S.mode === 'calibrate') onCalibPointerDown(e);
  }
  function onCanvasPointerMove(e) {
    if (S.mode === 'calibrate') { onCalibPointerMove(e); return; }
    if (!S.payload || !S.img) return;
    if (e.pointerType === 'touch') return; // don't show hover on touch scroll
    const pt = reviewPointer(e);
    const pl = playerAtPoint(pt.x, pt.y, pt.U);
    const id = pl ? pl.id : null;
    if (id !== S.hoverId) {
      S.hoverId = id;
      updateCanvasCursor();
      if (hoverRaf) cancelAnimationFrame(hoverRaf);
      hoverRaf = requestAnimationFrame(() => { hoverRaf = null; if (S.mode === 'review') drawReviewCanvas($('#reviewCanvas')); });
    }
  }
  function onCanvasPointerUp(e) {
    if (S.mode === 'calibrate') onCalibPointerUp(e);
  }
  function onCanvasPointerLeave() {
    if (S.mode === 'calibrate') {
      if (!S.calibDragging && S.calibHover != null) { S.calibHover = null; drawCalibrationCanvas(); }
      return;
    }
    if (S.hoverId != null) { S.hoverId = null; updateCanvasCursor(); drawReviewCanvas($('#reviewCanvas')); }
  }
  function onCanvasClick(e) {
    if (S.mode !== 'review' || S.busy || !S.payload) return;
    const pt = reviewPointer(e);
    const pl = playerAtPoint(pt.x, pt.y, pt.U);
    if (!pl) return;
    const law = S.payload.law;
    if (S.pickMode === 'attacker') {
      if (!S.payload.options.auto_receiver && S.payload.options.receiver_id === pl.id) return;
      // Keep a manual line nudge when switching attacker. If the new attacker is on the other team the
      // attack direction flips, so negate the depth shift to keep the line on the same side in the photo.
      let keepShift = Number(S.options.line_shift_m || 0);
      if (Math.abs(keepShift) > 1e-9) {
        const currentAttacker = (S.payload.detections.players || []).find((x) => x.attacker);
        if (!currentAttacker || pl.team == null || pl.team === -1) keepShift = 0;
        else if (pl.team !== currentAttacker.team) keepShift = -keepShift;
      }
      rerun({ receiver_id: pl.id, defender_id: null, line_shift_m: round2(keepShift) });
    } else {
      if (law.attacker_id == null) {
        showToast('Pick the attacker first, then click an opponent to override the second-last defender.');
        return;
      }
      if (pl.id === law.attacker_id) {
        showToast('Choose a different player — the second-last defender should be an opponent.');
        return;
      }
      if (S.options.defender_id === pl.id) return;
      rerun({ defender_id: pl.id, line_shift_m: 0 });
    }
  }

  function setMode(mode) {
    if (!S.payload || S.busy || S.mode === mode) return;
    if (mode === 'calibrate') {
      S.mode = 'calibrate';
      S.calibPoints = (S.payload.calibration.keypoints || []).map((k) => ({ index: k.index, x: k.x, y: k.y }));
      S.calibSelected = null;
      S.calibPlacement = null;
      S.calibDragging = null;
      S.calibHover = null;
      S.calibView = null;
      S.hoverId = null;
    } else {
      S.mode = 'review';
      S.calibSelected = null;
      S.calibPlacement = null;
      S.calibDragging = null;
      S.hoverId = null;
      S.zoom = 1;
    }
    renderAll();
    if (window.innerWidth < 1080) {
      const viewer = $('.viewer-card');
      if (viewer) viewer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  // ---------------------------------------------------------------------------
  // Export
  // ---------------------------------------------------------------------------
  function exportPng() {
    if (!S.payload || !S.img || S.busy) return;
    const c = document.createElement('canvas');
    drawReviewCanvas(c, { export: true });
    c.toBlob((blob) => {
      if (!blob) { showToast('Could not create the PNG export.', true); return; }
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const base = (S.payload.demo || S.payload.title || 'review').toString().replace(/[^a-z0-9]+/gi, '-').replace(/^-+|-+$/g, '').slice(0, 40).toLowerCase() || 'review';
      a.href = url;
      a.download = `offsideiq-${base}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 4000);
      showToast('Annotated PNG downloaded.');
    }, 'image/png');
  }

  // ---------------------------------------------------------------------------
  // Event wiring
  // ---------------------------------------------------------------------------
  function bindEvents() {
    // File pickers
    const fileInput = $('#fileInput');
    const pickFile = () => { fileInput.value = ''; fileInput.click(); };
    $('#navUploadBtn').addEventListener('click', pickFile);
    $('#heroUploadBtn').addEventListener('click', pickFile);
    $('#ctaUploadBtn').addEventListener('click', pickFile);
    $('#newPhotoBtn').addEventListener('click', pickFile);
    $('#dropzone').addEventListener('click', pickFile);
    $('#dropzone').addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pickFile(); } });
    fileInput.addEventListener('change', () => { const f = fileInput.files && fileInput.files[0]; if (f) handleFile(f); });

    // Drag & drop (whole window, highlight dropzone)
    const dz = $('#dropzone');
    ['dragenter', 'dragover'].forEach((ev) => {
      window.addEventListener(ev, (e) => {
        if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
        e.preventDefault();
        if (e.target === dz || (dz && dz.contains(e.target))) dz.classList.add('dragging');
      });
    });
    window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) dz.classList.remove('dragging'); });
    window.addEventListener('drop', (e) => {
      if (!e.dataTransfer || !e.dataTransfer.files || !e.dataTransfer.files.length) return;
      e.preventDefault();
      dz.classList.remove('dragging');
      if (S.busy) return;
      handleFile(e.dataTransfer.files[0]);
    });

    // Paste image
    window.addEventListener('paste', (e) => {
      if (S.busy) return;
      const items = (e.clipboardData && e.clipboardData.items) || [];
      for (const it of items) {
        if (it.type && it.type.startsWith('image/')) {
          const f = it.getAsFile();
          if (f) { e.preventDefault(); handleFile(f); return; }
        }
      }
    });

    // Navigation
    const home = (e) => { e.preventDefault(); if (S.view === 'workspace') showLanding(); else window.scrollTo({ top: 0, behavior: 'smooth' }); };
    $('#brandLink').addEventListener('click', home);
    $('#footerBrandLink').addEventListener('click', home);
    $('#backHomeBtn').addEventListener('click', showLanding);

    // Global click delegation
    document.addEventListener('click', (e) => {
      const demoEl = e.target.closest('[data-demo]');
      if (demoEl) { loadDemo(demoEl.dataset.demo); return; }
      const layerEl = e.target.closest('[data-layer]');
      if (layerEl && !layerEl.disabled) { toggleLayer(layerEl.dataset.layer); return; }
      const actionEl = e.target.closest('[data-action]');
      if (!actionEl) return;
      const action = actionEl.dataset.action;
      switch (action) {
        case 'open-calibration': setMode('calibrate'); break;
        case 'auto-attacker': if (!S.busy) rerun({ receiver_id: null, defender_id: null, line_shift_m: 0 }); break;
        case 'reset-defender': if (!S.busy) rerun({ defender_id: null, line_shift_m: 0 }); break;
        case 'reset-line': if (!S.busy && Math.abs(Number(S.payload?.law?.line_shift_m || 0)) > 1e-9) rerun({ line_shift_m: 0 }); break;
        case 'line-nudge': {
          if (S.busy || !S.payload || !lineShiftCanNudge(S.payload.law, S.payload.calibration.status === 'ok')) return;
          const law = S.payload.law;
          const sign = law.line_shift_screen_sign || 1;
          const currentScreen = Number(law.line_shift_m || 0) * sign;
          commitLineShiftScreen(currentScreen + Number(actionEl.dataset.dir || 0) * 0.10);
          break;
        }
        case 'direction': {
          const value = actionEl.dataset.value;
          if (S.busy || value === S.options.direction) return;
          rerun({ direction: value, line_shift_m: 0 });
          break;
        }
        default: break;
      }
    });

    // Toolbar
    $('#modeSwitch').addEventListener('click', (e) => {
      const b = e.target.closest('[data-mode]');
      if (b) setMode(b.dataset.mode);
    });
    $('#pickSwitch').addEventListener('click', (e) => {
      const b = e.target.closest('[data-pick]');
      if (!b || S.busy) return;
      if (b.dataset.pick === 'defender' && S.payload?.law?.attacker_id == null) {
        showToast('Pick the attacker first, then override the second-last defender.');
        return;
      }
      S.pickMode = b.dataset.pick;
      updateModeChrome();
      updateHint();
      drawReviewCanvas($('#reviewCanvas'));
    });
    $('#zoomInBtn').addEventListener('click', () => setZoom(S.zoom + 0.25));
    $('#zoomOutBtn').addEventListener('click', () => setZoom(S.zoom - 0.25));
    $('#zoomResetBtn').addEventListener('click', () => setZoom(1));
    $('#exportBtn').addEventListener('click', exportPng);

    // Controls
    $('#controlsBody').addEventListener('input', (e) => {
      if (e.target && e.target.id === 'lineShiftRange') {
        const readout = $('#lineShiftReadout');
        if (readout) readout.textContent = lineShiftReadoutText(parseFloat(e.target.value));
      }
    });
    $('#controlsBody').addEventListener('change', (e) => {
      if (!e.target || S.busy) return;
      if (e.target.id === 'restartSelect') {
        const val = e.target.value;
        if (val !== S.options.restart) rerun({ restart: val });
      } else if (e.target.id === 'lineShiftRange') {
        commitLineShiftScreen(parseFloat(e.target.value));
      }
    });
    $('#resetAllBtn').addEventListener('click', () => {
      if (S.busy) return;
      rerun({ receiver_id: null, defender_id: null, direction: 'auto', restart: 'open_play', line_shift_m: 0 });
    });

    // Calibration panel buttons
    $('#calibResetBtn').addEventListener('click', () => {
      if (S.busy) return;
      S.calibSelected = null; S.calibPlacement = null; S.calibDragging = null; S.calibView = null;
      requestCalibration({ reset: true, options: calibrationOptions() });
    });
    $('#calibClearBtn').addEventListener('click', () => {
      if (S.busy) return;
      S.calibPoints = []; S.calibSelected = null; S.calibPlacement = null; S.calibDragging = null; S.calibHover = null; S.calibView = null;
      updateHint(); renderCalibPanel(); drawCalibrationCanvas();
      requestCalibration({ keypoints: {}, options: calibrationOptions() });
    });
    $('#calibDoneBtn').addEventListener('click', () => setMode('review'));
    $('#calibCancelPlacementBtn').addEventListener('click', () => {
      S.calibPlacement = null; S.calibHover = null;
      updateHint(); renderCalibPanel(); drawCalibrationCanvas();
    });
    $('#landmarkList').addEventListener('click', (e) => {
      const rm = e.target.closest('[data-remove-lm]');
      if (rm) { e.stopPropagation(); removeLandmark(Number(rm.dataset.removeLm)); return; }
      const row = e.target.closest('[data-lm]');
      if (!row || S.busy) return;
      const idx = Number(row.dataset.lm);
      if (S.calibPoints.some((pt) => pt.index === idx)) {
        S.calibPlacement = null; S.calibHover = null; S.calibSelected = idx;
      } else {
        startPlacement(idx);
        return;
      }
      updateHint(); renderCalibPanel(); drawCalibrationCanvas();
    });

    // Canvas
    const canvas = $('#reviewCanvas');
    canvas.addEventListener('pointerdown', onCanvasPointerDown);
    canvas.addEventListener('pointermove', onCanvasPointerMove);
    canvas.addEventListener('pointerup', onCanvasPointerUp);
    canvas.addEventListener('pointercancel', onCanvasPointerUp);
    canvas.addEventListener('pointerleave', onCanvasPointerLeave);
    canvas.addEventListener('click', onCanvasClick);

    // Keyboard
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (S.mode === 'calibrate') {
          if (S.calibPlacement != null) {
            S.calibPlacement = null; S.calibHover = null;
            updateHint(); renderCalibPanel(); drawCalibrationCanvas();
          } else if (S.calibSelected != null) {
            S.calibSelected = null;
            updateHint(); renderCalibPanel(); drawCalibrationCanvas();
          }
        }
      }
    });
  }

  // Small read-only hook for debugging / automated UI checks.
  window.OffsideIQ = { getPayload: () => S.payload };

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------
  async function init() {
    bindEvents();
    try {
      const health = await api('/api/health');
      S.modelsReady = !!health.models_ready;
    } catch (err) { /* ignore */ }
    loadDemos();
    // Preload the display fonts so canvas text renders in Barlow Condensed from the first draw.
    try {
      await Promise.all([
        document.fonts.load('800 24px "Barlow Condensed"'),
        document.fonts.load('700 24px "Barlow Condensed"'),
        document.fonts.load('600 16px "Inter"'),
        document.fonts.load('500 16px "Inter"'),
      ]);
    } catch (err) { /* ignore */ }
    await resumeLastSession();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
