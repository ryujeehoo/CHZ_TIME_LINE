/**
 * content.js - 치지직 VOD 페이지에 타임라인 패널을 주입합니다.
 *
 * 설계 포인트
 *  · Shadow DOM 사용 → 치지직의 전역 CSS가 패널을 망가뜨리지 못하게 완전 격리
 *  · SPA 대응     → history API를 후킹해 영상이 바뀌면 패널을 재초기화
 *  · 상태 복원    → 새로고침해도 진행 중이던 작업에 다시 붙음
 *  · 모든 네트워크 → background.js 경유 (CORS/PNA 우회)
 */
(() => {
  'use strict';

  if (window.__chzzkTimelineLoaded) return;
  window.__chzzkTimelineLoaded = true;

  const PANEL_ID = 'chzzk-ai-timeline-root';
  const POLL_INTERVAL = 1500;

  const TYPE_META = {
    join:         { icon: '🚪', label: '합방/난입',  color: 'violet' },
    topic_change: { icon: '🎮', label: '주제 전환',  color: 'blue' },
    highlight:    { icon: '🔥', label: '텐션 폭발',  color: 'orange' },
    funny:        { icon: '😂', label: '웃음 포인트', color: 'green' },
    donation:     { icon: '💸', label: '후원/이벤트', color: 'pink' },
  };
  const typeOf = (t) => TYPE_META[t] || TYPE_META.highlight;

  // ================================================================ 유틸
  const send = (type, payload) =>
    new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ type, payload }, (response) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message, offline: true });
            return;
          }
          resolve(response || { ok: false, error: '응답 없음' });
        });
      } catch (error) {
        resolve({ ok: false, error: String(error), offline: true });
      }
    });

  const hmsToSec = (text) => {
    const parts = String(text || '').split(':').map((n) => parseInt(n, 10) || 0);
    if (parts.length === 3) return parts[0] * 3600 + parts[1] * 60 + parts[2];
    if (parts.length === 2) return parts[0] * 60 + parts[1];
    return parts[0] || 0;
  };

  const secToHms = (sec) => {
    const s = Math.max(0, Math.floor(sec || 0));
    const pad = (n) => String(n).padStart(2, '0');
    return `${pad(Math.floor(s / 3600))}:${pad(Math.floor((s % 3600) / 60))}:${pad(s % 60)}`;
  };

  const escapeHtml = (text) =>
    String(text ?? '').replace(/[&<>"']/g, (c) =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const getVideoNo = () => {
    const match = location.pathname.match(/\/video\/(\d+)/);
    return match ? match[1] : null;
  };

  /** 광고/미리보기가 아닌 '진짜' 본편 video 엘리먼트를 고릅니다. */
  const getVideoEl = () => {
    const videos = [...document.querySelectorAll('video')].filter((v) => v.duration > 0);
    if (!videos.length) return document.querySelector('video');
    return videos.reduce((a, b) => (b.duration > a.duration ? b : a));
  };

  // ================================================================ 상태
  const state = {
    videoNo: null,
    taskId: null,
    timeline: [],
    filtered: null,
    result: null,
    polling: null,
    running: false,
    engineOk: false,
    collapsed: false,
    minimized: false,
    logsOpen: false,
    activeIndex: -1,
    prevView: 'idle',
  };

  let host = null;   // Shadow host
  let root = null;   // ShadowRoot
  const $ = (selector) => root && root.querySelector(selector);

  // ================================================================ 패널 생성
  function buildPanel() {
    host = document.createElement('div');
    host.id = PANEL_ID;
    // 페이지 CSS가 host 자체를 건드리지 못하도록 최소 스타일을 인라인으로 고정
    host.style.cssText = 'all:initial;position:fixed;z-index:2147483000;top:88px;right:20px;';
    root = host.attachShadow({ mode: 'open' });

    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = chrome.runtime.getURL('styles.css');
    root.appendChild(link);

    const panel = document.createElement('div');
    panel.className = 'panel';
    panel.innerHTML = template();
    root.appendChild(panel);

    document.documentElement.appendChild(host);
    bindEvents();
    restorePosition();
  }

  function template() {
    return `
      <header class="hd" data-drag>
        <div class="hd-title">
          <span class="bolt">⚡</span>
          <div class="hd-text">
            <strong>AI 타임라인</strong>
            <span class="hd-sub" data-el="subtitle">치지직 하이라이트 추출기</span>
          </div>
        </div>
        <div class="hd-actions">
          <span class="dot" data-el="dot" title="엔진 상태 확인 중"></span>
          <button class="icon-btn" data-act="settings" title="설정" aria-label="설정">
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.6">
              <circle cx="8" cy="8" r="2.4"/>
              <path d="M8 1.4v1.9M8 12.7v1.9M14.6 8h-1.9M3.3 8H1.4M12.7 3.3l-1.3 1.3M4.6 11.4l-1.3 1.3M12.7 12.7l-1.3-1.3M4.6 4.6L3.3 3.3" stroke-linecap="round"/>
            </svg>
          </button>
          <button class="icon-btn" data-act="collapse" title="접기/펼치기" aria-label="접기">
            <svg viewBox="0 0 16 16" width="14" height="14"><path d="M3 6l5 5 5-5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </button>
          <button class="icon-btn" data-act="minimize" title="최소화" aria-label="최소화">
            <svg viewBox="0 0 16 16" width="14" height="14"><path d="M3 8h10" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
          </button>
        </div>
      </header>

      <div class="body" data-el="body">

        <!-- ── 대기 화면 ─────────────────────────────── -->
        <section class="view" data-view="idle">
          <div class="vod-card" data-el="vodcard" hidden>
            <div class="vod-title" data-el="vodtitle">—</div>
            <div class="vod-meta" data-el="vodmeta"></div>
          </div>
          <p class="hint">
            채팅이 폭발한 구간만 골라 AI가 분석합니다.<br>
            12시간 방송도 핵심만 추려 타임라인을 만들어요.
          </p>
          <button class="cta" data-act="start">
            <span class="bolt">⚡</span> 타임라인 생성
          </button>
          <div class="engine-warn" data-el="warn" hidden></div>
        </section>

        <!-- ── 진행 화면 ─────────────────────────────── -->
        <section class="view" data-view="running" hidden>
          <div class="progress-head">
            <span class="pct" data-el="pct">0%</span>
            <span class="elapsed" data-el="elapsed">00:00</span>
          </div>
          <div class="bar"><div class="bar-fill" data-el="barfill"></div></div>
          <ol class="steps" data-el="steps">
            <li data-step="1"><i>1</i><span>채팅 분석</span></li>
            <li data-step="2"><i>2</i><span>오디오</span></li>
            <li data-step="3"><i>3</i><span>AI 음성</span></li>
            <li data-step="4"><i>4</i><span>소제목</span></li>
          </ol>
          <p class="status-msg" data-el="statusmsg">작업 대기 중...</p>
          <button class="log-toggle" data-act="logs">상세 로그 보기 ▾</button>
          <pre class="logs" data-el="logs" hidden></pre>
          <button class="ghost danger" data-act="cancel">작업 취소</button>
        </section>

        <!-- ── 결과 화면 ─────────────────────────────── -->
        <section class="view" data-view="result" hidden>
          <div class="result-bar">
            <div class="summary" data-el="summary"></div>
            <input class="search" data-el="search" type="search" placeholder="타임라인 검색..." />
          </div>
          <ul class="timeline" data-el="list"></ul>
          <footer class="ft">
            <button class="ghost" data-act="copy" title="유튜브 챕터 형식으로 복사">📋 전체 복사</button>
            <button class="ghost" data-act="download" title="txt 파일로 저장">💾 저장</button>
            <button class="ghost" data-act="restart" title="다시 분석">🔄 재추출</button>
          </footer>
        </section>

        <!-- ── 설정 화면 ─────────────────────────────── -->
        <section class="view settings" data-view="settings" hidden>
          <div class="set-scroll">

            <div class="set-group">
              <h4>🔌 연결</h4>
              <label class="set-row">
                <span>엔진 주소</span>
                <input type="text" data-set="engineUrl" spellcheck="false" placeholder="http://127.0.0.1:8000">
              </label>
              <div class="set-inline">
                <button class="ghost sm" data-act="testConn">연결 테스트</button>
                <span class="set-note" data-el="conn-note"></span>
              </div>
            </div>

            <div class="set-group">
              <h4>🤖 AI</h4>
              <label class="set-row">
                <span>제공자</span>
                <select data-set="llmProvider">
                  <option value="nvidia">NVIDIA NIM</option>
                  <option value="openai">OpenAI</option>
                  <option value="deepseek">DeepSeek</option>
                </select>
              </label>
              <label class="set-row">
                <span>API 키 <b data-el="keyCount"></b></span>
                <span class="key-wrap">
                  <textarea data-set="apiKey" data-el="keyInput" class="masked" rows="2"
                            spellcheck="false" autocomplete="off"
                            placeholder="nvapi-...&#10;여러 개면 한 줄에 하나씩"></textarea>
                  <button class="eye" data-act="peekKey" type="button" title="보기">👁</button>
                </span>
              </label>
              <p class="set-help">
                키를 여러 개 넣으면 <b>번갈아 사용</b>합니다. NVIDIA 무료 티어는 키당 40 RPM이라,
                2개를 넣으면 분당 처리량이 그대로 2배가 됩니다.
              </p>
              <label class="set-row">
                <span>모델</span>
                <input type="text" data-set="llmModel" spellcheck="false" data-el="modelInput" placeholder="(엔진 기본값)">
              </label>
              <p class="set-help">
                모델을 모르면 비워두세요. 엔진 폴더에서
                <code>python tools/find_models.py</code> 를 돌리면
                내 키로 실제 쓸 수 있는 모델을 찾아줍니다.
              </p>
            </div>

            <div class="set-group">
              <h4>🎯 분석</h4>
              <label class="set-row range">
                <span>최대 타임라인 <b data-el="v-maxPeaks">600</b>개</span>
                <input type="range" data-set="maxPeaks" min="25" max="800" step="25">
              </label>
              <label class="set-row range">
                <span>탐지 민감도 <b data-el="v-sensitivity">보통</b></span>
                <input type="range" data-set="sensitivity" min="0.5" max="2" step="0.1">
              </label>
              <label class="set-row range">
                <span>구간 길이 <b data-el="v-chunkDuration">240초</b></span>
                <input type="range" data-set="chunkDuration" min="60" max="600" step="30">
              </label>
              <label class="set-row range">
                <span>피크 앞 여유 <b data-el="v-chunkLead">60초</b></span>
                <input type="range" data-set="chunkLead" min="0" max="180" step="10">
              </label>
              <label class="set-row">
                <span>Whisper 모델</span>
                <select data-set="whisperModel" data-el="whisperSelect">
                  <option value="">(엔진 기본값)</option>
                </select>
              </label>
              <p class="set-help">
                VRAM이 부족하면 <code>medium</code> 이하로 낮추세요.
                구간을 늘리면 정확해지지만 느려집니다.
              </p>
            </div>

            <div class="set-group">
              <h4>🖥️ 화면</h4>
              <label class="set-row range">
                <span>패널 투명도 <b data-el="v-panelOpacity">100%</b></span>
                <input type="range" data-set="panelOpacity" min="0.4" max="1" step="0.05">
              </label>
              <div class="set-inline">
                <button class="ghost sm" data-act="resetPos">위치·크기 초기화</button>
                <button class="ghost sm" data-act="resetAll">설정 초기화</button>
              </div>
            </div>

          </div>
          <div class="set-actions">
            <button class="ghost" data-act="closeSettings">← 돌아가기</button>
            <button class="cta sm" data-act="saveSettings">저장</button>
          </div>
        </section>

        <!-- ── 오류 화면 ─────────────────────────────── -->
        <section class="view" data-view="error" hidden>
          <div class="err-icon">⚠️</div>
          <p class="err-msg" data-el="errmsg"></p>
          <pre class="err-detail" data-el="errdetail" hidden></pre>
          <button class="cta" data-act="start">다시 시도</button>
        </section>
      </div>

      <div class="toast" data-el="toast" hidden></div>
      <div class="resizer" data-el="resizer" title="크기 조절"></div>
    `;
  }

  // ================================================================ 화면 전환
  function showView(name) {
    root.querySelectorAll('.view').forEach((section) => {
      section.hidden = section.dataset.view !== name;
    });
  }

  function toast(message, kind = 'info') {
    const el = $('[data-el="toast"]');
    if (!el) return;
    el.textContent = message;
    el.className = `toast ${kind}`;
    el.hidden = false;
    clearTimeout(el._timer);
    el._timer = setTimeout(() => { el.hidden = true; }, 2600);
  }

  // ================================================================ 엔진 상태
  async function checkEngine() {
    const response = await send('health');
    const dot = $('[data-el="dot"]');
    const warn = $('[data-el="warn"]');
    state.engineOk = !!response.ok;

    if (!response.ok) {
      dot.className = 'dot off';
      dot.title = '엔진 연결 안 됨';
      warn.hidden = false;
      warn.innerHTML =
        '<b>로컬 엔진이 꺼져 있습니다.</b><br>' +
        '<code>Python_Engine</code> 폴더에서 <code>python main.py</code> 를 실행해 주세요.';
      return;
    }

    const hw = response.data.hardware || {};
    const problems = [];
    if (!response.data.mock_mode) {
      if (!hw.whisperx) problems.push('WhisperX 미설치');
      if (!hw.ffmpeg) problems.push('FFmpeg 미설치');
      if (!hw.gpu) problems.push('GPU 미감지 (CPU 모드 — 매우 느림)');
    }

    if (problems.length) {
      dot.className = 'dot warn';
      dot.title = problems.join(' / ');
      warn.hidden = false;
      warn.innerHTML = `<b>확인 필요</b><br>${problems.map(escapeHtml).join('<br>')}`;
    } else {
      dot.className = 'dot on';
      dot.title = response.data.mock_mode
        ? 'MOCK 모드 (테스트용)'
        : `엔진 정상 · ${hw.gpu_name || 'CPU'}`;
      warn.hidden = true;
    }

    const subtitle = $('[data-el="subtitle"]');
    if (response.data.mock_mode) subtitle.textContent = '🧪 MOCK 모드 (테스트)';
  }

  async function loadVodInfo() {
    if (!state.videoNo) return;
    const response = await send('vodMeta', { videoNo: state.videoNo });
    if (!response.ok || !response.data?.available) return;
    const meta = response.data;
    $('[data-el="vodcard"]').hidden = false;
    $('[data-el="vodtitle"]').textContent = meta.title;
    $('[data-el="vodmeta"]').textContent =
      [meta.channel, secToHms(meta.duration_sec)].filter(Boolean).join(' · ');
  }

  // ================================================================ 분석 실행
  async function startExtraction() {
    if (state.running) return;
    const response = await send('extract', { vodUrl: location.href });

    if (!response.ok) {
      if (response.needsKey) {
        showError('API 키가 등록되지 않았습니다.',
          '브라우저 오른쪽 위 퍼즐 아이콘 → [치지직 AI 타임라인 추출기] 를 눌러 키를 저장해 주세요.');
      } else {
        showError(response.error || '분석을 시작하지 못했습니다.');
      }
      return;
    }

    state.taskId = response.data.task_id;
    state.running = true;
    await chrome.storage.local.set({ [`task_${state.videoNo}`]: state.taskId });

    showView('running');
    if (response.data.reused) toast('이미 진행 중인 작업에 연결했습니다.');
    startPolling();
  }

  function startPolling() {
    stopPolling();
    poll();
    state.polling = setInterval(poll, POLL_INTERVAL);
  }

  function stopPolling() {
    if (state.polling) clearInterval(state.polling);
    state.polling = null;
  }

  async function poll() {
    if (!state.taskId) return stopPolling();
    const response = await send('status', { taskId: state.taskId });

    if (!response.ok) {
      if (response.status === 404) {   // 엔진 재시작 등으로 작업이 사라짐
        stopPolling();
        state.running = false;
        clearSavedTask();
        showError('작업 정보를 찾을 수 없습니다. (엔진이 재시작되었을 수 있어요)');
      }
      return; // 일시적 네트워크 오류는 다음 폴링에서 회복
    }

    renderProgress(response.data);

    if (response.data.status === 'success') {
      stopPolling();
      state.running = false;
      clearSavedTask();
      renderResult(response.data.result);
    } else if (response.data.status === 'failed' || response.data.status === 'cancelled') {
      stopPolling();
      state.running = false;
      clearSavedTask();
      showError(response.data.message || '분석에 실패했습니다.',
        (response.data.logs || []).join('\n'));
    }
  }

  function clearSavedTask() {
    if (state.videoNo) chrome.storage.local.remove(`task_${state.videoNo}`);
  }

  // ================================================================ 렌더링
  function renderProgress(data) {
    const percent = Math.max(0, Math.min(100, data.percent || 0));
    $('[data-el="pct"]').textContent = `${percent.toFixed(0)}%`;
    $('[data-el="barfill"]').style.width = `${percent}%`;
    $('[data-el="statusmsg"]').textContent = data.message || '';

    const elapsed = data.elapsed_sec || 0;
    $('[data-el="elapsed"]').textContent =
      `${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`;

    root.querySelectorAll('.steps li').forEach((li) => {
      const step = Number(li.dataset.step);
      li.classList.toggle('done', step < data.current_step);
      li.classList.toggle('active', step === data.current_step);
    });

    const logs = $('[data-el="logs"]');
    if (logs && data.logs) logs.textContent = data.logs.join('\n');
  }

  function renderResult(result) {
    state.result = result || {};
    state.timeline = state.result.timeline || [];
    state.filtered = null;
    showView('result');

    const parts = [`<b>${state.timeline.length}</b>개 구간`];
    if (state.result.chat_count) parts.push(`채팅 ${state.result.chat_count.toLocaleString()}개 분석`);
    if (state.result.total_duration) parts.push(state.result.total_duration);
    $('[data-el="summary"]').innerHTML = parts.join(' · ');

    const search = $('[data-el="search"]');
    search.hidden = state.timeline.length < 8;
    search.value = '';

    renderList();
    attachVideoSync();
  }

  function renderList() {
    const list = $('[data-el="list"]');
    const items = state.filtered ?? state.timeline;

    if (!items.length) {
      list.innerHTML = `<li class="empty">${
        state.timeline.length
          ? '검색 결과가 없습니다.'
          : '감지된 하이라이트 구간이 없습니다.<br><small>설정에서 탐지 민감도를 높여 보세요.</small>'
      }</li>`;
      return;
    }

    // 검색 중에는 섹션 헤더를 넣지 않습니다. (결과가 끊겨 보여 오히려 헷갈립니다)
    const sections = state.filtered ? [] : (state.result?.sections || []);
    let nextSection = 0;

    list.innerHTML = items.map((item, index) => {
      const meta = typeOf(item.type);
      const confidence = Math.round((item.confidence ?? 0.7) * 100);
      const atSec = hmsToSec(item.time);

      // 이 항목 앞에 시작되는 섹션이 있으면 헤더를 먼저 끼워 넣습니다.
      let header = '';
      while (nextSection < sections.length && sections[nextSection].start_sec <= atSec) {
        const group = sections[nextSection++];
        header += `<li class="ti-section"><span>${escapeHtml(group.title)}</span>${
          group.note ? `<em>${escapeHtml(group.note)}</em>` : ''
        }</li>`;
      }

      return header + `
        <li class="ti${item.level === 1 ? ' sub' : ''}" data-index="${index}" data-sec="${atSec}" tabindex="0">
          <span class="badge">${escapeHtml(item.time)}</span>
          <span class="ti-body">
            <span class="ti-title">${escapeHtml(item.title)}</span>
            <span class="ti-tags">
              <span class="tag ${meta.color}">${meta.icon} ${meta.label}</span>
              ${item.chat_volume ? `<span class="tag mute">💬 ${item.chat_volume}</span>` : ''}
              <span class="tag mute" title="근거 신뢰도 — 음성·화자 수·이름 근거·시청자 밈을 세어 계산합니다. AI가 스스로 매긴 값이 아닙니다">${confidence}%</span>
            </span>
          </span>
          <button class="row-copy" data-copy="${index}" title="이 줄 복사">⧉</button>
        </li>`;
    }).join('');
  }

  /** 영상 재생 위치에 따라 현재 챕터를 강조합니다. */
  function attachVideoSync() {
    const video = getVideoEl();
    if (!video || video._chzzkSync) return;
    video._chzzkSync = true;

    let lastCheck = 0;
    video.addEventListener('timeupdate', () => {
      const now = Date.now();
      if (now - lastCheck < 1000) return;   // 1초에 한 번만 계산
      lastCheck = now;

      const items = state.filtered ?? state.timeline;
      if (!items.length) return;

      let index = -1;
      for (let i = 0; i < items.length; i += 1) {
        if (hmsToSec(items[i].time) <= video.currentTime) index = i;
        else break;
      }
      if (index === state.activeIndex) return;
      state.activeIndex = index;

      root.querySelectorAll('.ti').forEach((li) => {
        li.classList.toggle('now', Number(li.dataset.index) === index);
      });
    });
  }

  /**
   * 주소의 #t= 를 읽어 그 시각으로 보냅니다. 1:23:45 / 83m / 5025 다 받습니다.
   * 플레이어가 늦게 뜨므로 나타날 때까지 잠깐 기다립니다.
   */
  function seekFromHash() {
    const raw = (location.hash.match(/[#&]t=([^&]+)/) || [])[1];
    if (!raw) return;
    const text = decodeURIComponent(raw).trim();
    let seconds = NaN;
    if (/^\d+$/.test(text)) {
      seconds = Number(text);
    } else if (/^(\d+:)?\d{1,2}:\d{2}$/.test(text)) {
      const parts = text.split(':').map(Number);
      seconds = parts.length === 3
        ? parts[0] * 3600 + parts[1] * 60 + parts[2]
        : parts[0] * 60 + parts[1];
    } else {
      const m = text.match(/^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?$/);
      if (m && (m[1] || m[2] || m[3])) {
        seconds = Number(m[1] || 0) * 3600 + Number(m[2] || 0) * 60 + Number(m[3] || 0);
      }
    }
    if (!Number.isFinite(seconds) || seconds < 0) return;

    let tries = 0;
    const timer = setInterval(() => {
      const video = getVideoEl();
      // readyState 1 이상이어야 currentTime 이 먹습니다. 아니면 0 으로 돌아갑니다.
      if (video && video.readyState >= 1) {
        clearInterval(timer);
        seekVideo(seconds);
      } else if (++tries > 40) {          // 20초까지만 기다립니다
        clearInterval(timer);
      }
    }, 500);
  }

  function seekVideo(seconds) {
    const video = getVideoEl();
    if (!video) {
      toast('영상 플레이어를 찾지 못했습니다.', 'error');
      return;
    }
    video.currentTime = seconds;
    const promise = video.play();
    if (promise?.catch) promise.catch(() => { /* 자동재생 차단은 무시 */ });
    toast(`${secToHms(seconds)} 로 이동`);
  }

  function showError(message, detail) {
    showView('error');
    $('[data-el="errmsg"]').textContent = message;
    const detailEl = $('[data-el="errdetail"]');
    if (detail) {
      detailEl.textContent = detail;
      detailEl.hidden = false;
    } else {
      detailEl.hidden = true;
    }
  }

  // ================================================================ 설정 화면
  const SENSITIVITY_LABEL = (value) => {
    if (value < 0.8) return '엄격';
    if (value < 1.2) return '보통';
    if (value < 1.6) return '넉넉';
    return '매우 넉넉';
  };

  const RANGE_FORMAT = {
    maxPeaks: (v) => `${v}개`,
    sensitivity: (v) => `${SENSITIVITY_LABEL(Number(v))} (${Number(v).toFixed(1)})`,
    chunkDuration: (v) => `${v}초`,
    chunkLead: (v) => `${v}초`,
    panelOpacity: (v) => `${Math.round(Number(v) * 100)}%`,
  };

  function syncRangeLabels() {
    root.querySelectorAll('[data-set]').forEach((input) => {
      const key = input.dataset.set;
      const label = $(`[data-el="v-${key}"]`);
      if (label && RANGE_FORMAT[key]) label.textContent = RANGE_FORMAT[key](input.value);
    });
    syncKeyCount();
  }

  /** 입력된 API 키 개수를 실시간으로 보여줍니다. */
  function syncKeyCount() {
    const input = $('[data-el="keyInput"]');
    const label = $('[data-el="keyCount"]');
    if (!input || !label) return;
    const count = String(input.value || '')
      .split(/[\r\n,;]+/).map((k) => k.trim()).filter(Boolean).length;
    label.textContent = count > 1 ? `${count}개 · 번갈아 사용` : (count === 1 ? '1개' : '');
  }

  async function openSettings() {
    const current = [...root.querySelectorAll('.view')].find((v) => !v.hidden);
    if (current && current.dataset.view !== 'settings') state.prevView = current.dataset.view;

    const response = await send('settings');
    const settings = response.ok ? response.data : {};

    root.querySelectorAll('[data-set]').forEach((input) => {
      const value = settings[input.dataset.set];
      if (value !== undefined && value !== null) input.value = value;
    });

    // 엔진이 알려주는 Whisper 모델 목록을 채웁니다.
    const health = await send('health');
    const select = $('[data-el="whisperSelect"]');
    const models = (health.ok && health.data.whisper_models) || [];
    const currentWhisper = settings.whisperModel || '';
    select.innerHTML =
      `<option value="">(엔진 기본값${health.ok && health.data.current_whisper_model
        ? ' · ' + escapeHtml(health.data.current_whisper_model) : ''})</option>` +
      models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join('');
    select.value = currentWhisper;

    if (health.ok && health.data.providers) {
      const provider = health.data.providers[settings.llmProvider];
      if (provider) $('[data-el="modelInput"]').placeholder = `(기본값: ${provider.model})`;
    }

    $('[data-el="conn-note"]').textContent = '';
    syncRangeLabels();
    showView('settings');
  }

  function collectSettings() {
    const values = {};
    root.querySelectorAll('[data-set]').forEach((input) => {
      const key = input.dataset.set;
      const raw = input.value;
      values[key] = input.type === 'range' ? Number(raw) : raw.trim();
    });
    return values;
  }

  async function saveSettings() {
    const values = collectSettings();
    if (values.engineUrl && !/^https?:\/\//i.test(values.engineUrl)) {
      toast('엔진 주소는 http:// 로 시작해야 합니다.', 'error');
      return;
    }
    const response = await send('saveSettings', { values });
    if (!response.ok) {
      toast('저장에 실패했습니다.', 'error');
      return;
    }
    applyOpacity(values.panelOpacity);
    toast('설정을 저장했습니다.', 'ok');
    await checkEngine();
    closeSettings();
  }

  function closeSettings() {
    showView(state.prevView || 'idle');
  }

  function applyOpacity(value) {
    const opacity = Number(value);
    if (Number.isFinite(opacity) && opacity >= 0.3) host.style.opacity = String(opacity);
  }

  async function testConnection() {
    const note = $('[data-el="conn-note"]');
    const values = collectSettings();
    note.textContent = '확인 중...';
    note.className = 'set-note';

    // 입력창의 값으로 먼저 저장해야 테스트가 그 주소/키로 나갑니다.
    await send('saveSettings', { values });

    const health = await send('health');
    if (!health.ok) {
      note.textContent = '엔진에 연결할 수 없습니다.';
      note.className = 'set-note bad';
      return;
    }
    if (!values.apiKey) {
      note.textContent = '엔진 정상 (API 키 미입력)';
      note.className = 'set-note warn';
      return;
    }

    const verify = await send('verify', { apiKey: values.apiKey, provider: values.llmProvider });
    if (!verify.ok) {
      note.textContent = verify.error || '테스트 실패';
      note.className = 'set-note bad';
      return;
    }
    note.textContent = verify.data.message;
    note.className = `set-note ${verify.data.ok ? 'good' : 'bad'}`;
  }

  function resetPosition() {
    const panel = root.querySelector('.panel');
    host.style.left = 'auto';
    host.style.right = '20px';
    host.style.top = '88px';
    panel.style.width = '';
    panel.style.height = '';
    state.collapsed = false;
    state.minimized = false;
    panel.classList.remove('collapsed', 'minimized');
    chrome.storage.local.remove('panelPos');
    toast('패널 위치를 초기화했습니다.', 'ok');
  }

  async function resetAllSettings() {
    await send('saveSettings', {
      values: {
        llmProvider: 'nvidia', llmModel: '', maxPeaks: 600, sensitivity: 3.0,
        chunkLead: 60, chunkDuration: 240, whisperModel: '', panelOpacity: 1,
        engineUrl: 'http://127.0.0.1:8000',
      },
    });
    applyOpacity(1);
    toast('기본값으로 되돌렸습니다. (API 키는 유지)', 'ok');
    openSettings();
  }

  // ================================================================ 내보내기
  function toChapterText() {
    // 사람이 쓰는 표기를 그대로 따릅니다. 【 섹션 】 / 본 항목 / '- ' 서브 항목
    const groups = [...(state.result?.sections || [])]
      .sort((a, b) => a.start_sec - b.start_sec);
    let nextGroup = 0;
    const lines = [];

    for (const item of state.timeline || []) {
      while (nextGroup < groups.length
             && groups[nextGroup].start_sec <= hmsToSec(item.time)) {
        const group = groups[nextGroup++];
        lines.push('');
        lines.push(`【 ${group.title} 】${group.note ? ' ' + group.note : ''}`);
      }
      lines.push(`${item.level === 1 ? '- ' : ''}${item.time} ${item.title}`);
    }

    const header = state.result?.vod_title
      ? `# ${state.result.vod_title}\n# ${location.href}\n\n`
      : '';
    return (header + lines.join('\n').trim()).trim() + '\n';
  }

  async function copyAll() {
    const text = toChapterText();
    try {
      await navigator.clipboard.writeText(text);
      toast('유튜브 챕터 형식으로 복사했습니다!', 'ok');
    } catch (_) {
      // 클립보드 권한이 막힌 경우의 폴백
      const area = document.createElement('textarea');
      area.value = text;
      area.style.cssText = 'position:fixed;opacity:0;';
      document.body.appendChild(area);
      area.select();
      document.execCommand('copy');
      area.remove();
      toast('복사했습니다!', 'ok');
    }
  }

  function downloadTxt() {
    const blob = new Blob([toChapterText()], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `timeline_${state.videoNo || 'chzzk'}.txt`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast('타임라인을 저장했습니다.', 'ok');
  }

  // ================================================================ 이벤트
  function bindEvents() {
    root.addEventListener('click', async (event) => {
      const actionEl = event.target.closest('[data-act]');
      if (actionEl) {
        const action = actionEl.dataset.act;
        if (action === 'start') startExtraction();
        else if (action === 'cancel') cancelTask();
        else if (action === 'collapse') toggleCollapse();
        else if (action === 'minimize') toggleMinimize();
        else if (action === 'copy') copyAll();
        else if (action === 'download') downloadTxt();
        else if (action === 'restart') { showView('idle'); checkEngine(); }
        else if (action === 'logs') toggleLogs();
        else if (action === 'settings') openSettings();
        else if (action === 'closeSettings') closeSettings();
        else if (action === 'saveSettings') saveSettings();
        else if (action === 'testConn') testConnection();
        else if (action === 'resetPos') resetPosition();
        else if (action === 'resetAll') resetAllSettings();
        else if (action === 'peekKey') {
          // textarea는 type=password가 없어서 CSS로 가립니다.
          $('[data-el="keyInput"]').classList.toggle('masked');
        }
        return;
      }

      const copyBtn = event.target.closest('[data-copy]');
      if (copyBtn) {
        event.stopPropagation();
        const item = (state.filtered ?? state.timeline)[Number(copyBtn.dataset.copy)];
        if (item) {
          navigator.clipboard.writeText(`${item.time} ${item.title}`).catch(() => {});
          toast('한 줄 복사 완료', 'ok');
        }
        return;
      }

      const row = event.target.closest('.ti');
      if (row) seekVideo(Number(row.dataset.sec));
    });

    root.addEventListener('keydown', (event) => {
      const row = event.target.closest?.('.ti');
      if (row && (event.key === 'Enter' || event.key === ' ')) {
        event.preventDefault();
        seekVideo(Number(row.dataset.sec));
      }
    });

    root.addEventListener('input', (event) => {
      if (event.target.dataset.el === 'search') {
        const query = event.target.value.trim().toLowerCase();
        state.filtered = query
          ? state.timeline.filter((item) =>
              item.title.toLowerCase().includes(query) || item.time.includes(query))
          : null;
        renderList();
        return;
      }
      if (event.target.dataset.set) {
        syncRangeLabels();
        if (event.target.dataset.set === 'apiKey') syncKeyCount();
        // 투명도는 저장 전에도 바로 보이게 미리 적용합니다.
        if (event.target.dataset.set === 'panelOpacity') applyOpacity(event.target.value);
      }
    });

    enableDrag();
    enableResize();
  }

  function toggleLogs() {
    state.logsOpen = !state.logsOpen;
    $('[data-el="logs"]').hidden = !state.logsOpen;
    root.querySelector('[data-act="logs"]').textContent =
      state.logsOpen ? '상세 로그 숨기기 ▴' : '상세 로그 보기 ▾';
  }

  async function cancelTask() {
    if (!state.taskId) return;
    const response = await send('cancel', { taskId: state.taskId });
    toast(response.ok ? '취소를 요청했습니다.' : '취소할 수 없습니다.', response.ok ? 'info' : 'error');
  }

  function toggleCollapse() {
    state.collapsed = !state.collapsed;
    root.querySelector('.panel').classList.toggle('collapsed', state.collapsed);
    savePosition();
  }

  function toggleMinimize() {
    state.minimized = !state.minimized;
    root.querySelector('.panel').classList.toggle('minimized', state.minimized);
    savePosition();
  }

  // ---------------------------------------------------------------- 드래그
  function enableDrag() {
    const header = root.querySelector('[data-drag]');
    let dragging = false;
    let offsetX = 0;
    let offsetY = 0;

    header.addEventListener('mousedown', (event) => {
      if (event.target.closest('button')) return;
      dragging = true;
      const rect = host.getBoundingClientRect();
      offsetX = event.clientX - rect.left;
      offsetY = event.clientY - rect.top;
      host.style.transition = 'none';
      event.preventDefault();
    });

    window.addEventListener('mousemove', (event) => {
      if (!dragging) return;
      const width = host.getBoundingClientRect().width;
      const left = Math.min(Math.max(0, event.clientX - offsetX), window.innerWidth - width);
      const top = Math.min(Math.max(0, event.clientY - offsetY), window.innerHeight - 60);
      host.style.left = `${left}px`;
      host.style.top = `${top}px`;
      host.style.right = 'auto';
    });

    window.addEventListener('mouseup', () => {
      if (!dragging) return;
      dragging = false;
      host.style.transition = '';
      savePosition();
    });
  }

  // ---------------------------------------------------------------- 리사이즈
  function enableResize() {
    const handle = $('[data-el="resizer"]');
    const panel = root.querySelector('.panel');
    let resizing = false;
    let startX = 0;
    let startY = 0;
    let startW = 0;
    let startH = 0;

    handle.addEventListener('mousedown', (event) => {
      resizing = true;
      startX = event.clientX;
      startY = event.clientY;
      const rect = panel.getBoundingClientRect();
      startW = rect.width;
      startH = rect.height;
      event.preventDefault();
      event.stopPropagation();
    });

    window.addEventListener('mousemove', (event) => {
      if (!resizing) return;
      panel.style.width = `${Math.max(280, Math.min(560, startW + event.clientX - startX))}px`;
      panel.style.height = `${Math.max(220, Math.min(window.innerHeight - 100, startH + event.clientY - startY))}px`;
    });

    window.addEventListener('mouseup', () => {
      if (!resizing) return;
      resizing = false;
      savePosition();
    });
  }

  function savePosition() {
    const panel = root.querySelector('.panel');
    chrome.storage.local.set({
      panelPos: {
        left: host.style.left,
        top: host.style.top,
        width: panel.style.width,
        height: panel.style.height,
        collapsed: state.collapsed,
        minimized: state.minimized,
      },
    });
  }

  async function restorePosition() {
    const { panelPos } = await chrome.storage.local.get('panelPos');
    if (!panelPos) return;
    const panel = root.querySelector('.panel');

    if (panelPos.left && parseInt(panelPos.left, 10) < window.innerWidth - 100) {
      host.style.left = panelPos.left;
      host.style.right = 'auto';
    }
    if (panelPos.top && parseInt(panelPos.top, 10) < window.innerHeight - 60) {
      host.style.top = panelPos.top;
    }
    if (panelPos.width) panel.style.width = panelPos.width;
    if (panelPos.height) panel.style.height = panelPos.height;

    state.collapsed = !!panelPos.collapsed;
    state.minimized = !!panelPos.minimized;
    panel.classList.toggle('collapsed', state.collapsed);
    panel.classList.toggle('minimized', state.minimized);
  }

  // ================================================================ 초기화 / SPA
  async function init() {
    const videoNo = getVideoNo();

    if (!videoNo) {          // VOD 페이지가 아니면 패널을 치웁니다.
      teardown();
      return;
    }
    if (state.videoNo === videoNo && host?.isConnected) return;  // 이미 준비됨

    teardown();
    state.videoNo = videoNo;
    state.timeline = [];
    state.filtered = null;
    state.result = null;
    state.activeIndex = -1;

    buildPanel();
    showView('idle');

    // 주소 끝의 #t=초 로 그 시각에서 시작합니다.
    //   https://chzzk.naver.com/video/16937979#t=8550
    // 치지직 자체에는 시각 파라미터가 없습니다(공개된 것을 찾지 못했습니다).
    // 대신 우리가 읽습니다. tools/who.py 가 만드는 대시보드가 이 꼴로 겁니다.
    // 주인장: "동영상 접속해도 그 상황으로 자동 점프 안됨" (2027-01-02)
    seekFromHash();

    const saved = await send('settings');
    if (saved.ok) applyOpacity(saved.data.panelOpacity);

    await checkEngine();
    loadVodInfo();

    // 새로고침 전에 돌고 있던 작업이 있으면 다시 붙습니다.
    const savedTask = await chrome.storage.local.get(`task_${videoNo}`);
    const taskId = savedTask[`task_${videoNo}`];
    if (taskId) {
      const response = await send('status', { taskId });
      if (response.ok && response.data.status === 'processing') {
        state.taskId = taskId;
        state.running = true;
        showView('running');
        toast('진행 중이던 분석에 다시 연결했습니다.');
        startPolling();
      } else if (response.ok && response.data.status === 'success') {
        renderResult(response.data.result);
      } else {
        chrome.storage.local.remove(`task_${videoNo}`);
      }
    }
  }

  function teardown() {
    stopPolling();
    state.running = false;
    state.taskId = null;
    state.videoNo = null;
    if (host?.isConnected) host.remove();
    host = null;
    root = null;
  }

  /** 치지직은 SPA라 URL이 바뀌어도 페이지가 새로 로드되지 않습니다. */
  function watchNavigation() {
    let lastUrl = location.href;
    const onChange = () => {
      if (location.href === lastUrl) return;
      lastUrl = location.href;
      setTimeout(init, 400);   // DOM이 교체될 시간을 줍니다.
    };

    ['pushState', 'replaceState'].forEach((method) => {
      const original = history[method];
      history[method] = function patched(...args) {
        const result = original.apply(this, args);
        onChange();
        return result;
      };
    });
    window.addEventListener('popstate', onChange);

    // history 후킹이 막히는 경우를 위한 안전망
    setInterval(onChange, 1500);
  }

  chrome.storage.onChanged.addListener((changes) => {
    if (changes.engineUrl || changes.apiKey) checkEngine();
  });

  watchNavigation();
  init();
})();
