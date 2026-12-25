/**
 * background.js - 서비스 워커
 *
 * 로컬 파이썬 엔진(127.0.0.1)과의 모든 통신을 여기서 담당합니다.
 *
 * 왜 content.js에서 직접 fetch하지 않는가?
 *   MV3의 content script는 페이지(chzzk.naver.com) 오리진으로 취급되어 CORS와
 *   Private Network Access(PNA) 제약을 그대로 받습니다. 반면 서비스 워커는
 *   host_permissions에 선언된 주소를 제약 없이 호출할 수 있습니다.
 */

const DEFAULTS = {
  engineUrl: 'http://127.0.0.1:8000',
  llmProvider: 'nvidia',
  llmModel: '',          // 비우면 엔진의 기본 모델 사용
  maxPeaks: 600,
  sensitivity: 3.0,      // 정답 9편 실측: 3.0 에서 포화(98.6%). 2.0 은 1.6%p 손해
  chunkLead: 60,         // 피크 이전 여유(초)
  chunkDuration: 240,    // 구간 분석 길이(초)
  whisperModel: '',      // 비우면 엔진 기본값
  panelOpacity: 1,
  autoOpen: true,
};

async function getSettings() {
  const stored = await chrome.storage.local.get(Object.keys(DEFAULTS).concat(['apiKey']));
  return { ...DEFAULTS, ...stored };
}

function normalizeBase(url) {
  return String(url || DEFAULTS.engineUrl).trim().replace(/\/+$/, '');
}

/** 타임아웃이 있는 fetch (엔진이 꺼져 있으면 즉시 실패해야 UI가 답답하지 않음) */
async function request(path, { method = 'GET', body, timeout = 15000 } = {}) {
  const settings = await getSettings();
  const url = normalizeBase(settings.engineUrl) + path;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);

  try {
    const response = await fetch(url, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
      cache: 'no-store',
    });

    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      data = null;
    }

    if (!response.ok) {
      const detail = (data && (data.detail || data.message)) || `HTTP ${response.status}`;
      return { ok: false, status: response.status, error: String(detail) };
    }
    return { ok: true, status: response.status, data };
  } catch (error) {
    const aborted = error.name === 'AbortError';
    return {
      ok: false,
      status: 0,
      offline: true,
      error: aborted
        ? '엔진 응답 시간 초과'
        : '로컬 엔진에 연결할 수 없습니다. python main.py 가 실행 중인지 확인해 주세요.',
    };
  }
}

// ------------------------------------------------------------------ 라우팅
const handlers = {
  async health() {
    return request('/api/v1/health', { timeout: 4000 });
  },

  async settings() {
    const settings = await getSettings();
    return { ok: true, data: settings };
  },

  /** 패널 설정창에서 값을 저장할 때 사용합니다. */
  async saveSettings({ values }) {
    const allowed = Object.keys(DEFAULTS).concat(['apiKey']);
    const patch = {};
    for (const [key, value] of Object.entries(values || {})) {
      if (allowed.includes(key)) patch[key] = value;
    }
    if (typeof patch.engineUrl === 'string') patch.engineUrl = normalizeBase(patch.engineUrl);
    await chrome.storage.local.set(patch);
    return { ok: true, data: await getSettings() };
  },

  async vodMeta({ videoNo }) {
    return request(`/api/v1/vod/${encodeURIComponent(videoNo)}`, { timeout: 8000 });
  },

  async verify({ apiKey, provider }) {
    return request('/api/v1/verify', {
      method: 'POST',
      timeout: 30000,
      body: { api_key: apiKey, llm_provider: provider },
    });
  },

  async extract({ vodUrl }) {
    const settings = await getSettings();
    if (!settings.apiKey) {
      return { ok: false, needsKey: true, error: 'API 키가 등록되지 않았습니다.' };
    }
    const num = (value, fallback) => (Number.isFinite(Number(value)) ? Number(value) : fallback);
    return request('/api/v1/extract', {
      method: 'POST',
      timeout: 20000,
      body: {
        vod_url: vodUrl,
        api_key: settings.apiKey,
        llm_provider: settings.llmProvider,
        model: settings.llmModel || null,
        max_peaks: num(settings.maxPeaks, DEFAULTS.maxPeaks),
        sensitivity: num(settings.sensitivity, DEFAULTS.sensitivity),
        chunk_lead: num(settings.chunkLead, DEFAULTS.chunkLead),
        chunk_duration: num(settings.chunkDuration, DEFAULTS.chunkDuration),
        whisper_model: settings.whisperModel || null,
      },
    });
  },

  async status({ taskId }) {
    return request(`/api/v1/status/${encodeURIComponent(taskId)}`, { timeout: 10000 });
  },

  async cancel({ taskId }) {
    return request(`/api/v1/cancel/${encodeURIComponent(taskId)}`, {
      method: 'POST',
      timeout: 8000,
    });
  },
};

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  const handler = handlers[message?.type];
  if (!handler) {
    sendResponse({ ok: false, error: `알 수 없는 요청: ${message?.type}` });
    return false;
  }
  handler(message.payload || {})
    .then(sendResponse)
    .catch((error) => sendResponse({ ok: false, error: String(error?.message || error) }));
  return true; // 비동기 응답을 위해 채널 유지
});

chrome.runtime.onInstalled.addListener(async () => {
  const current = await chrome.storage.local.get(Object.keys(DEFAULTS));
  const missing = {};
  for (const [key, value] of Object.entries(DEFAULTS)) {
    if (current[key] === undefined) missing[key] = value;
  }
  if (Object.keys(missing).length) await chrome.storage.local.set(missing);
});
