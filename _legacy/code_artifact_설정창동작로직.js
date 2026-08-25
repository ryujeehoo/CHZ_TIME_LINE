document.addEventListener('DOMContentLoaded', () => {
    const apiKeyInput = document.getElementById('apiKey');
    const saveBtn = document.getElementById('saveBtn');
    const statusDiv = document.getElementById('status');

    // 1. 기존에 저장된 키가 있다면 불러오기 (보안을 위해 로컬 스토리지 사용)
    chrome.storage.local.get(['nvidiaApiKey'], (result) => {
        if (result.nvidiaApiKey) {
            apiKeyInput.value = result.nvidiaApiKey;
        }
    });

    // 2. 저장 버튼 클릭 이벤트
    saveBtn.addEventListener('click', () => {
        const key = apiKeyInput.value.trim();

        if (!key) {
            statusDiv.style.color = '#ff5555';
            statusDiv.textContent = 'API 키를 입력해주세요.';
            return;
        }

        // 키를 chrome.storage.local 에 저장 (외부 유출 방지)
        chrome.storage.local.set({ nvidiaApiKey: key }, () => {
            statusDiv.style.color = '#00ffaa';
            statusDiv.textContent = '✅ 안전하게 저장되었습니다!';
            
            // 2초 뒤에 성공 메시지 숨기기
            setTimeout(() => {
                statusDiv.textContent = '';
            }, 2000);
        });
    });
});