# 08. 실제 치지직 API 검증 (첫 실전 확인)

지금까지는 문서·추측 기반이었는데, 처음으로 **실제 치지직 서버에 붙여** 확인했습니다.

## 🔴 치명적 버그 발견 — 채팅 수집이 100% 실패하던 상태였음

```
GET /service/v1/videos/{no}/chats?playerMessageTime=0&previousVideoChatSize=0
→ HTTP 400 {"code":400,"message":"잘못된 값을 입력했습니다."}

GET /service/v1/videos/{no}/chats?playerMessageTime=0
→ HTTP 200, 채팅 200건 + nextPlayerMessageTime
```

`previousVideoChatSize` 를 **같이 보내면 서버가 거부**합니다.
원본 설계서에도 이 파라미터가 있었고 그대로 계승했는데, 실제로는 넣으면 안 되는 값이었습니다.
이거 하나 때문에 실사용 시 1단계에서 무조건 실패했을 겁니다.

→ `chat_crawler.py` / `check_chzzk.py` 양쪽 모두 `playerMessageTime` 하나만 보내도록 수정.

## ✅ 실측으로 확인된 스키마

**메타데이터** `/service/v2/videos/{videoNo}` — 정상 동작
```
videoNo, videoId, videoTitle, duration, readCount, publishDate,
channel{channelId, channelName}, adult, chapterActive, chapters,
watchTimeline, commentActive, videoChatEnabled, inKey, ...
```

**채팅** `/service/v1/videos/{videoNo}/chats?playerMessageTime={ms}`
```
content.videoChats[]          ← 200건씩
content.nextPlayerMessageTime ← 다음 커서 (첫 페이지: 0 → 91071ms)
content.previousVideoChats

항목: chatChannelId, messageTime, userIdHash, content, extras,
      messageTypeCode, messageStatusType, profile, playerMessageTime
```
- `profile` 은 **JSON 문자열** — 파싱해야 nickname이 나옴 (기존 처리 정상)
- 페이지당 약 91초 분량 → 10시간 VOD면 약 390페이지

**파서 검증**: 20/20건 파싱 성공, 닉네임 20/20 추출 ✅

## 검증에 쓴 실제 VOD

| videoNo | 채널 | 길이 | 비고 |
|---|---|---|---|
| 14833297 | 계춘회 | 09:55:46 | 정답 타임라인(댓글) 있음 |
| 14705282 | 한동숙 | 00:54:38 | 짧아서 전체 파이프라인 첫 테스트용 |
| 14779319 | 풍월량 | 05:29:42 | 조회 15,102 (채팅 많음) |

## 알아낸 것 / 못 알아낸 것

**알아낸 것**
- 채널 검색: `/service/v1/search/channels?keyword={}&size={}` → `content.data[].channel`
- 채널 VOD 목록: `/service/v1/channels/{channelId}/videos?size={}` → `content.data[]`
  (videoNo, videoTitle, duration, readCount 포함 → **번호를 API로 찾을 수 있음**)

**못 알아낸 것**
- **댓글 API** — 시도한 6개 경로 전부 404.
  치지직 댓글은 네이버 공용 댓글 시스템이라 별도 인증/경로가 필요해 보입니다.
  → 정답 타임라인은 당분간 **수동으로 복사**해서 넣는 방식으로 갑니다.
- 이 VOD는 `chapterActive: false`, `chapters: []` — 네이티브 챕터 미사용

## 다음 단계

1. 10시간치 채팅 전량 크롤링 → 실제 데이터로 피크 탐지 검증
2. 댓글의 정답 타임라인과 대조해 임계값 재조정
   (`min_total=12`, `min_authors=3`, `burst=4.0`, `ARRIVAL_RATIO=0.18` 은 아직 전부 추정치)
