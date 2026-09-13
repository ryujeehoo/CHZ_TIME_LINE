/**
 * popup.js - 설정창 로직
 *
 * API 키는 chrome.storage.local 에만 저장되며 외부로 전송되지 않습니다.
 * (분석 요청 시 사용자 PC의 로컬 엔진 → LLM 제공사로만 전달됩니다)
 */
'use strict';

const DEFAULTS = {
  apiKey: '',
  engineUrl: 'http://127.0.0.1:8000',
  llmProvider: 'nvidia',
  maxPeaks: 400,
  sensitivity: 2.0,
};

const PROVIDER_HELP = {
  nvidia: '<a href="https://build.nvidia.com/" target="_blank" rel="noopener">build.nvidia.com</a> 에서 무료 API 키를 발급받을 수 있습니다.',
  openai: '<a href="https://platform.openai.com/api-keys" target="_blank" rel="noopener">platform.openai.com</a> 에서 키를 발급받으세요. (유료)',
  deepseek: '<a href="https://platform.deepseek.com/" target="_blank" rel="noopener">platform.deepseek.com</a> 에서 키를 발급받으세요.',
};

const SENSITIVITY_LABEL = (value) => {
  // 정답 8편 실측으로 2.0 이 기본입니다(후보 재현율 83.8% → 95.0%).
  if (value < 1.0) return '엄격';
  if (value < 1.6) return '적게';
  if (value < 2.3) return '보통';
  return '매우 넉넉';
};

const $ = (id) => document.getElementById(id);
const send = (type, payload) =>
  new Promise((resolve) => {
    chrome.runtime.sendMessage({ type, payload }, (response) => {
      if (chrome.runtime.lastError) {
        resolve({ ok: false, error: chrome.runtime.lastError.message });
        return;
      }
      resolve(response || { ok: false, error: '응답 없음' });
    });
  });

function setStatus(message, kind = '') {
  const el = $('status');
  el.textContent = message;
  el.className = `status ${kind}`;
  if (message) {
    clearTimeout(el._timer);
    el._timer = setTimeout(() => {
      el.textContent = '';
      el.className = 'status';
    }, 4000);
  }
}

// ------------------------------------------------------------------ 불러오기
async function load() {
  const stored = await chrome.storage.local.get(Object.keys(DEFAULTS));
  const settings = { ...DEFAULTS, ...stored };

  $('apiKey').value = settings.apiKey;
  $('engineUrl').value = settings.engineUrl;
  $('llmProvider').value = settings.llmProvider;
  $('maxPeaks').value = settings.maxPeaks;
  $('sensitivity').value = settings.sensitivity;

  syncLabels();
  syncKeyCount();
  updateProviderHelp();
}

function syncKeyCount() {
  const count = String($('apiKey').value || '')
    .split(/[\r\n,;]+/).map((k) => k.trim()).filter(Boolean).length;
  $('keyCount').textContent = count > 1
    ? `키 ${count}개 — 번갈아 사용해 분당 처리량이 ${count}배가 됩니다.`
    : '';
}

function syncLabels() {
  $('maxPeaksVal').textContent = $('maxPeaks').value;
  const sensitivity = Number($('sensitivity').value);
  $('sensitivityVal').textContent = `${SENSITIVITY_LABEL(sensitivity)} (${sensitivity.toFixed(1)})`;
}

function updateProviderHelp() {
  $('providerHelp').innerHTML = PROVIDER_HELP[$('llmProvider').value] || '';
}

// ------------------------------------------------------------------ 엔진 상태
async function refreshEngine() {
  const badge = $('engineBadge');
  const response = await send('health');

  if (!response.ok) {
    badge.textContent = '엔진 꺼짐';
    badge.className = 'engine off';
    badge.title = response.error || '연결 실패';
    $('hwInfo').textContent = '';
    return;
  }

  const hw = response.data.hardware || {};
  const mock = response.data.mock_mode;
  const healthy = mock || (hw.whisperx && hw.ffmpeg);

  badge.textContent = mock ? 'MOCK 모드' : (healthy ? '엔진 정상' : '설정 필요');
  badge.className = `engine ${healthy ? 'on' : 'warn'}`;
  badge.title = `v${response.data.version}`;

  $('hwInfo').textContent = [
    `${hw.gpu ? '✅' : '❌'} GPU      ${hw.gpu ? `${hw.gpu_name} (${hw.vram_gb}GB)` : '미감지 · CPU 모드'}`,
    `${hw.ffmpeg ? '✅' : '❌'} FFmpeg   ${hw.ffmpeg ? '사용 가능' : 'PATH 등록 필요'}`,
    `${hw.whisperx ? '✅' : '❌'} WhisperX ${hw.whisperx ? '준비됨' : '미설치'}`,
    `${hw.diarization ? '✅' : '➖'} 화자 분리 ${hw.diarization ? '활성' : '비활성 (HF_TOKEN 없음)'}`,
  ].join('\n');
}

// ------------------------------------------------------------------ 저장
async function save() {
  const apiKey = $('apiKey').value.trim();
  const engineUrl = $('engineUrl').value.trim() || DEFAULTS.engineUrl;

  if (!/^https?:\/\//i.test(engineUrl)) {
    setStatus('엔진 주소는 http:// 로 시작해야 합니다.', 'err');
    return;
  }

  await chrome.storage.local.set({
    apiKey,
    engineUrl: engineUrl.replace(/\/+$/, ''),
    llmProvider: $('llmProvider').value,
    maxPeaks: Number($('maxPeaks').value),
    sensitivity: Number($('sensitivity').value),
  });

  setStatus(apiKey ? '✅ 저장되었습니다!' : '⚠️ 저장했지만 API 키가 비어 있습니다.',
    apiKey ? 'ok' : 'warn');
  refreshEngine();
}

// ------------------------------------------------------------------ 연결 테스트
async function verify() {
  const apiKey = $('apiKey').value.trim();
  if (!apiKey) {
    setStatus('먼저 API 키를 입력해 주세요.', 'err');
    return;
  }

  const button = $('verifyBtn');
  button.disabled = true;
  button.textContent = '테스트 중...';
  setStatus('LLM 서버에 연결하는 중입니다...');

  const response = await send('verify', { apiKey, provider: $('llmProvider').value });

  button.disabled = false;
  button.textContent = '연결 테스트';

  if (!response.ok) {
    setStatus(response.error || '엔진에 연결할 수 없습니다.', 'err');
    return;
  }
  setStatus(response.data.message, response.data.ok ? 'ok' : 'err');
}

// ------------------------------------------------------------------ 이벤트
document.addEventListener('DOMContentLoaded', () => {
  load();
  refreshEngine();

  $('saveBtn').addEventListener('click', save);
  $('verifyBtn').addEventListener('click', verify);
  $('maxPeaks').addEventListener('input', syncLabels);
  $('sensitivity').addEventListener('input', syncLabels);
  $('llmProvider').addEventListener('change', updateProviderHelp);

  $('toggleKey').addEventListener('click', () => {
    $('apiKey').classList.toggle('masked');
  });

  $('apiKey').addEventListener('input', syncKeyCount);

  $('advToggle').addEventListener('click', () => {
    const body = $('advBody');
    body.hidden = !body.hidden;
    $('advToggle').textContent = body.hidden ? '고급 설정 ▾' : '고급 설정 ▴';
  });

  // Ctrl/Cmd + Enter 로 빠르게 저장
  document.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') save();
  });
});
