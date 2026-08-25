import requests
import pandas as pd
import time
import json

def fetch_chzzk_chat(vod_id: str) -> list:
    """
    치지직 VOD(다시보기)의 채팅 로그를 긁어옵니다.
    비공식 API를 사용하므로, 밴(Ban) 방지를 위해 time.sleep()을 적절히 섞어줍니다.
    """
    chat_log = []
    # 치지직 다시보기 채팅 API 엔드포인트 (실제 API 구조에 맞춰 업데이트 필요)
    # 보통 VOD 채팅은 시간대별(offset)이나 페이지 단위로 긁어오게 되어 있습니다.
    base_url = f"https://api.chzzk.naver.com/service/v1/videos/{vod_id}/chats"
    
    print(f"📡 치지직 서버에서 VOD({vod_id}) 채팅 데이터를 수집합니다...")
    
    # 예시를 위한 임시 페이징 변수
    next_token = ""
    page_count = 0
    
    while True:
        try:
            params = {"next_token": next_token} if next_token else {}
            # 헤더에 User-Agent를 넣어 봇(Bot) 차단을 우회합니다.
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            
            response = requests.get(base_url, params=params, headers=headers, timeout=10)
            
            if response.status_code != 200:
                print(f"⚠️ 치지직 서버 응답 에러 (상태 코드: {response.status_code})")
                break
                
            data = response.json()
            
            # API 응답에서 채팅 데이터 추출 (치지직 API 구조에 따라 'content' 키는 다를 수 있음)
            if 'content' in data and data['content']:
                for chat in data['content']:
                    chat_log.append({
                        "time": chat.get('time', '00:00:00'),
                        "minute": int(chat.get('videoOffset', 0)) // 60000, # 밀리초를 분(Minute)으로 변환
                        "author": chat.get('nickname', '익명'),
                        "content": chat.get('message', '')
                    })
            
            # 다음 페이지가 없으면 크롤링 종료
            next_token = data.get('next_token')
            if not next_token:
                break
                
            page_count += 1
            if page_count % 10 == 0:
                print(f"⏳ 채팅 수집 중... ({len(chat_log)}개 수집 완료)")
                
            # 서버 과부하 방지 (매너 타임)
            time.sleep(0.5)
            
        except requests.exceptions.RequestException as e:
            print(f"❌ 네트워크 에러 발생 (재시도 필요): {e}")
            time.sleep(3) # 에러 시 3초 대기 후 다음 로직 진행 (혹은 재시도)
            break

    print(f"✅ 채팅 수집 완료! (총 {len(chat_log)}개 메시지)")
    return chat_log

def analyze_chat_peaks(chat_log: list) -> list:
    """
    전체 채팅 로그를 1분 단위로 분석하여 타임라인을 뽑아낼 '후보 시간대(Peak)'를 찾습니다.
    """
    if not chat_log:
        return []

    # pandas DataFrame으로 변환하여 수학적 분석 시작
    df = pd.DataFrame(chat_log)
    
    # [데이터 정제] 'ㅋㅋㅋ' 등 핵심 키워드 빈도수 계산
    df['is_laugh'] = df['content'].str.contains('ㅋ|ㅎ|\\?|!|레전드|미쳤', regex=True).astype(int)
    
    # 합방이 잦은 주요 스트리머 이름 사전을 추가하여, 해당 이름이 불리면 가중치 부여
    streamer_names = ['독케익', '계춘회', '연리', '모라라', '카린', '아리사', '에리스', '엘리', '샤메이', '만디', '테리', '망내', '지누', '탬탬', '뚜띠']
    
    def count_streamer_mentions(text):
        return sum(1 for name in streamer_names if name in text)
        
    df['streamer_mention'] = df['content'].apply(count_streamer_mentions)
    
    # 분당 통계 계산
    minute_stats = df.groupby('minute').agg(
        chat_count=('content', 'count'),
        laugh_count=('is_laugh', 'sum'),
        mention_count=('streamer_mention', 'sum')
    ).reset_index()

    # 최근 5분 이동평균(Moving Average) 계산 - 평소 대비 얼마나 튀었는지 확인
    minute_stats['ma_5'] = minute_stats['chat_count'].rolling(window=5, min_periods=1).mean()
    
    target_peaks = []
    
    for index, row in minute_stats.iterrows():
        # 조건 1: 평소(5분 평균)보다 채팅량이 2.5배 이상 급증했는가?
        is_peak = row['chat_count'] > (row['ma_5'] * 2.5) and row['chat_count'] > 20
        # 조건 2: 'ㅋㅋㅋ' 같은 웃음/당황 키워드가 폭발했는가?
        is_laugh_peak = row['laugh_count'] > 15 
        # 조건 3: 다른 스트리머 이름이 확실하게 2번 이상 언급되었는가? (합방 유력)
        is_member_join = row['mention_count'] >= 2
        
        if is_peak or is_laugh_peak or is_member_join:
            # HH:MM 형식으로 시간 변환
            hours = int(row['minute'] // 60)
            minutes = int(row['minute'] % 60)
            time_str = f"{hours:02d}:{minutes:02d}:00"
            
            peak_type = "highlight"
            if is_member_join:
                peak_type = "member_join"
                
            target_peaks.append({
                "time": time_str,
                "minute": row['minute'],
                "type": peak_type,
                "chat_volume": row['chat_count']
            })
            
    # 연속된 시간(예: 12분, 13분)에 피크가 터졌을 경우 하나로 묶는 후처리 로직(디바운싱) 생략 (1.0 버전)
    return target_peaks