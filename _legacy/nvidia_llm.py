import requests
import json
import re

# 앞서 기획했던 '타임라인 트리거 및 LLM 핀포인트 전략'을 그대로 프롬프트로 옮깁니다.
SYSTEM_PROMPT = """너는 트위치/치지직 방송의 전문 하이라이트 영상 편집자야.
제공된 4분 분량의 STT(음성 텍스트)와 시청자 채팅 로그를 분석해서, 가장 흥미로운 사건의 유튜브 챕터(타임라인) 1개를 생성해.

[지시사항]
1. STT는 발음이 부정확할 수 있어. 채팅창에서 사람들이 부르는 이름(예: 탬탬, 뚜띠 등)이나 반응을 보고 상황을 유추해.
2. 대화가 한참 진행 중인 시간이 아니라, 이 주제/상황이 '처음 시작된 정확한 타임스탬프(HH:MM:SS)'를 STT 로그에서 찾아내.
3. 시청자 채팅의 드립(ㅋㅋㅋ, ㄹㅈㄷ 등)을 참고해서 어그로가 잘 끌리는 재밌는 소제목을 만들어.
4. 분석 구간의 성격을 분류해 (join: 합방/난입, topic_change: 썰/게임 변경, highlight: 단순 텐션 폭발).

[출력 형식]
반드시 아래 JSON 형식으로만 대답해. 마크다운(` ```json `)이나 다른 설명은 절대 붙이지 마.
{"time": "01:24:15", "title": "새벽 2시에 난입한 불청객 ㅋㅋㅋ", "type": "join"}
"""

def format_data_for_llm(dialogue_log, chat_log):
    """
    LLM이 읽기 편하게 STT와 채팅 기록을 텍스트 덩어리로 예쁘게 포장합니다.
    """
    formatted_text = "[STT 음성 기록]\n"
    for d in dialogue_log:
        # 시간은 초(sec)를 HH:MM:SS로 변환하여 표시
        sec = int(d['time_sec'])
        time_str = f"{sec//3600:02d}:{(sec%3600)//60:02d}:{sec%60:02d}"
        formatted_text += f"[{time_str}] {d['speaker']}: {d['text']}\n"

    formatted_text += "\n[시청자 채팅 기록]\n"
    for c in chat_log:
        formatted_text += f"[{c['time']}] {c['author']}: {c['content']}\n"
        
    return formatted_text

def generate_timeline_chapter(api_key: str, dialogue_log: list, chat_log: list) -> dict:
    """
    NVIDIA 프리 엔드포인트에 텍스트를 던져 타임라인을 뽑아냅니다.
    """
    url = "https://integrate.api.nvidia.com/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # 분석할 데이터 조립
    user_content = format_data_for_llm(dialogue_log, chat_log)

    # NVIDIA 카탈로그에서 지원하는 Llama 3 70B 모델 사용 (성능과 추론 능력이 뛰어남)
    payload = {
        "model": "meta/llama-3.1-70b-instruct", 
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.7, # 0.7 정도면 너무 딱딱하지도, 너무 헛소리하지도 않는 적당한 창의성
        "max_tokens": 150
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        result_text = response.json()['choices'][0]['message']['content'].strip()
        
        # LLM이 말 안 듣고 ```json {...} ``` 형태로 뱉을 때를 대비해 정규식으로 순수 JSON만 추출
        json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
        if json_match:
            parsed_json = json.loads(json_match.group(0))
            return parsed_json
        else:
            print("❌ LLM이 JSON 형식을 지키지 않았습니다:", result_text)
            return None
            
    except Exception as e:
        print(f"❌ NVIDIA API 호출 실패: {str(e)}")
        # 에러 발생 시 프로그램이 멈추지 않고 건너뛰도록 처리
        return None