// 페이지 로드 시 즉시 패널 생성 시작
window.addEventListener('load', () => {
    // 치지직 VOD 페이지인지 URL 확인 (video/ 텍스트가 있는지)
    if (window.location.href.includes('/video/')) {
        injectTimelinePanel();
    }
});

function injectTimelinePanel() {
    // 이미 패널이 있다면 중복 생성 방지
    if (document.getElementById('chzzk-ai-panel')) return;

    // 패널 컨테이너 생성
    const panel = document.createElement('div');
    panel.id = 'chzzk-ai-panel';
    panel.innerHTML = `
        <div class="panel-header">
            <h3>⚡ AI 타임라인 추출기</h3>
            <button id="ai-extract-btn">타임라인 생성</button>
        </div>
        <div id="ai-status-box" class="hidden">
            <div class="spinner"></div>
            <p id="ai-status-text">대기 중...</p>
        </div>
        <ul id="ai-timeline-list">
            <!-- 타임라인 결과가 여기에 추가됩니다 -->
        </ul>
    `;
    document.body.appendChild(panel);

    // 이벤트 리스너 등록
    document.getElementById('ai-extract-btn').addEventListener('click', startExtraction);
}

function startExtraction() {
    const btn = document.getElementById('ai-extract-btn');
    const statusBox = document.getElementById('ai-status-box');
    const statusText = document.getElementById('ai-status-text');
    const list = document.getElementById('ai-timeline-list');

    // 1. 크롬 로컬 스토리지에서 저장된 NVIDIA API 키 가져오기
    chrome.storage.local.get(['nvidiaApiKey'], (result) => {
        const apiKey = result.nvidiaApiKey;
        
        if (!apiKey) {
            alert('확장 프로그램 아이콘을 눌러 NVIDIA API 키를 먼저 등록해주세요!');
            return;
        }

        // UI 상태 변경 (로딩 중)
        btn.disabled = true;
        btn.innerText = '분석 진행 중...';
        statusBox.classList.remove('hidden');
        list.innerHTML = '';
        statusText.innerText = '파이썬 엔진에 연결 중...';

        // 2. 파이썬 로컬 서버로 POST 요청 쏘기
        fetch('http://127.0.0.1:8000/api/v1/extract', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                vod_url: window.location.href, // 현재 치지직 VOD 주소
                api_key: apiKey
            })
        })
        .then(response => response.json())
        .then(data => {
            if (data.status === 'started') {
                // 백그라운드 작업이 시작되었으므로 주기적으로 상태를 물어봄(Polling)
                pollStatus(data.task_id);
            } else {
                throw new Error('엔진 응답 에러');
            }
        })
        .catch(err => {
            statusText.innerText = '❌ 파이썬 엔진(127.0.0.1:8000)이 꺼져있거나 연결할 수 없습니다.';
            btn.disabled = false;
            btn.innerText = '다시 시도';
        });
    });
}

function pollStatus(taskId) {
    const statusText = document.getElementById('ai-status-text');
    
    // 3초마다 상태 체크
    const intervalId = setInterval(() => {
        fetch(`http://127.0.0.1:8000/api/v1/status/${taskId}`)
            .then(response => response.json())
            .then(data => {
                // 파이썬에서 보낸 메시지(ex: "WhisperX 화자 분리 중 (3/4)")를 화면에 표시
                statusText.innerText = data.message;

                if (data.status === 'success') {
                    clearInterval(intervalId);
                    renderTimeline(data.result.timeline);
                } else if (data.status === 'failed') {
                    clearInterval(intervalId);
                    document.getElementById('ai-extract-btn').disabled = false;
                    document.getElementById('ai-extract-btn').innerText = '다시 시도';
                }
            })
            .catch(() => {
                clearInterval(intervalId);
                statusText.innerText = '❌ 상태 확인 중 에러 발생';
            });
    }, 3000); // 3000ms = 3초
}

function renderTimeline(timelineData) {
    const statusBox = document.getElementById('ai-status-box');
    const list = document.getElementById('ai-timeline-list');
    const btn = document.getElementById('ai-extract-btn');
    
    statusBox.classList.add('hidden');
    btn.disabled = false;
    btn.innerText = '타임라인 재추출';

    if (!timelineData || timelineData.length === 0) {
        list.innerHTML = '<li style="text-align:center; color:#bbb;">감지된 꿀잼 구간이 없습니다.</li>';
        return;
    }

    timelineData.forEach(item => {
        const li = document.createElement('li');
        li.className = 'timeline-item';
        
        // 타입에 따른 아이콘 설정
        let icon = '💬';
        if (item.type === 'join') icon = '🚪';
        else if (item.type === 'topic_change') icon = '🎮';
        else if (item.type === 'highlight') icon = '🔥';

        li.innerHTML = `
            <span class="time-badge">${item.time}</span>
            <span class="title">${icon} ${item.title}</span>
        `;
        
        // 클릭 시 영상 이동 이벤트
        li.addEventListener('click', () => seekVideo(item.time));
        list.appendChild(li);
    });
}

// 시간 문자열(HH:MM:SS)을 초(sec)로 변환하여 비디오 조작
function seekVideo(timeStr) {
    const video = document.querySelector('video');
    if (!video) return;

    const parts = timeStr.split(':').map(Number);
    let totalSeconds = 0;
    
    if (parts.length === 3) {
        totalSeconds = (parts[0] * 3600) + (parts[1] * 60) + parts[2];
    } else if (parts.length === 2) {
        totalSeconds = (parts[0] * 60) + parts[1];
    }

    video.currentTime = totalSeconds;
    video.play(); // 이동 후 바로 재생
}