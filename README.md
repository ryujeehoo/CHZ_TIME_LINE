# ⚡ 치지직 AI 타임라인 추출기

치지직 다시보기(VOD)의 **하이라이트 타임라인을 자동으로 뽑아주는** 크롬 확장 + 로컬 AI 엔진입니다.
12시간짜리 방송도 통째로 돌리지 않고, **채팅이 폭발한 구간만 골라** 정밀 분석합니다.

```
치지직 VOD 페이지  ──▶  크롬 확장 (UI)  ──▶  로컬 파이썬 엔진 (AI)
                          패널·설정·시킹        채팅→피크→STT→LLM
```

> 개인 사이드 프로젝트입니다. 치지직 공식 서비스와 무관합니다.

> **다른 PC에서 이어서 작업하신다면 [HANDOFF.md](HANDOFF.md) 를 먼저 보세요.**
> 지금 어디까지 됐고 뭐가 남았는지, 새 환경에서 뭘 해야 하는지 정리돼 있습니다.

---

## 어떻게 1시간 안에 끝내나

12시간 영상을 통째로 STT에 넣으면 하루가 걸립니다. 그래서 순서를 뒤집었습니다.

| 단계 | 하는 일 | 왜 |
|---|---|---|
| **1. 채팅 분석** | 채팅 전체를 긁어 분당 통계를 내고 '평소보다 튄 구간'만 추림 | 텍스트라 빠름. 여기서 12시간 → 20분 분량으로 압축 |
| **2. 오디오** | yt-dlp로 음성만 다운로드 (16kHz mono) | 영상은 필요 없음 |
| **3. AI 음성** | 뽑아둔 구간만 ffmpeg로 잘라 WhisperX 실행 | 전체의 3%만 STT를 돌림 |
| **4. 소제목** | 구간별로 LLM에 던져 유튜브 챕터 생성 | 구간당 1회 호출 |

채팅 분석을 다운로드보다 **먼저** 하는 게 포인트입니다. 피크가 0개면 수 GB 다운로드가 통째로 헛수고니까요.

---

## 설치

### 사전 준비

| 항목 | 필요 여부 | 비고 |
|---|---|---|
| Windows 10/11 | 필수 | |
| Python 3.10~3.13 | 필수 | **3.13t(free-threaded) 빌드는 PyTorch 미지원** — 일반 CPython을 쓰세요 |
| FFmpeg | 필수 | PATH 등록 필요 |
| NVIDIA GPU | 사실상 필수 | VRAM 6GB+ 권장. 없으면 CPU 모드로 며칠 걸립니다 |
| LLM API 키 | 필수 | [build.nvidia.com](https://build.nvidia.com) 무료 발급 |
| HuggingFace 토큰 | 선택 | 화자 분리(누가 말했는지)용 |

### 1) 로컬 엔진

```bash
cd Python_Engine
```

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

```bash
pip install -r requirements.txt
```

```bash
python main.py
```

정상이면 콘솔에 GPU/FFmpeg/WhisperX 점검 결과가 뜨고 `127.0.0.1:8000` 에서 대기합니다.

### 2) 크롬 확장

1. 주소창에 `chrome://extensions/`
2. 우측 상단 **개발자 모드** 켜기
3. **압축해제된 확장 프로그램을 로드** → `Extension` 폴더 선택
4. 치지직 VOD 페이지로 가면 우측 상단에 패널이 뜹니다
5. 패널 헤더의 **⚙️ 설정** → API 키 입력 → 저장

---

## 쓰는 법

치지직 다시보기에서 **[⚡ 타임라인 생성]** 을 누르면 끝입니다.
진행률·현재 단계·상세 로그가 실시간으로 보이고, 완료되면 타임라인이 뜹니다.

- 항목 클릭 → **영상이 그 시점으로 이동**
- 재생 위치에 따라 현재 챕터가 **자동 강조**
- **📋 전체 복사** → 유튜브 챕터 형식(`00:12:34 제목`)으로 클립보드에
- **💾 저장** → txt 파일
- 패널은 드래그로 이동, 우하단으로 크기 조절, 접기/최소화 가능

### 설정 (패널 ⚙️ 버튼)

| 항목 | 설명 |
|---|---|
| 엔진 주소 | 포트를 바꿨을 때만 |
| API 키 | **여러 개 넣으면 번갈아 사용** — 무료 티어 40 RPM이라 2개면 처리량 2배 |
| 모델 | 비우면 엔진 기본값. 모르면 `python tools/find_models.py` |
| 최대 타임라인 | 많을수록 촘촘하지만 느리고 API를 더 씀 |
| 탐지 민감도 | 결과가 너무 적으면 올리세요 |
| 구간 길이 / 앞 여유 | 분석 창 크기 |
| Whisper 모델 | VRAM 부족하면 `medium` 이하로 |
| 패널 투명도 / 위치 초기화 | |

---

## 진단 도구

문제가 생기면 추측하지 말고 이걸 돌리세요.

**내 키로 실제 되는 모델 찾기** — NVIDIA 카탈로그는 인증 없이도 열려서, 목록에 있다고 쓸 수 있는 게 아닙니다.
```bash
python tools/find_models.py
```

**치지직 API가 지금도 동작하는지** — 비공식 API라 스키마가 바뀔 수 있습니다.
```bash
python tools/check_chzzk.py 7654321
```

**핵심 로직 테스트** (GPU·ffmpeg 없이 동작)
```bash
python tests/test_core.py
```

**GPU 없이 UI만 테스트** — 가짜 결과로 화면 전체를 확인할 수 있습니다.
```bash
set CHZZK_MOCK=1 && python main.py
```

---

## 자동 학습되는 트리거

시청자는 "뚜띠 난입ㅋㅋ" 같이 친절하게 안 씁니다. 실제론 "오 왔네", "누구임?", "뚜하" 가 전부죠.
그래서 세 가지로 보완합니다.

1. **별칭 사전** — `Python_Engine/streamers.txt` 에 `뚜띠: 뚜하, 뚜디` 형식으로 직접 등록
2. **자동 학습** — 채팅에서 '특정 순간에 몰려서 불리는' 토큰을 통계로 찾아냄.
   여러 방송에서 반복 등장하면 사전에 승격 (`learned_streamers.json`)
3. **등장 반응 감지** — 이름이 안 나와도 짧은 인사·의문("오", "왔네", "ㅎㅇ", "누구")이 몰리면 등장으로 판단
4. **말버릇 트리거** — STT에서 "디코 들어가볼게", "자 오늘 해볼 게임은" 같은 전환 신호를 잡아 챕터 시작점 보정

---

## 폴더 구조

```
Extension/          크롬 확장 (MV3)
  manifest.json     background.js   서비스워커: 로컬 엔진 통신 전담
  content.js        Shadow DOM 패널 주입 + 영상 시킹
  styles.css        popup.*         설정창
Python_Engine/
  main.py           FastAPI 엔드포인트
  config.py         모든 설정 한 곳에
  modules/          chat_crawler · downloader · stt_engine · llm_prompt
                    trigger_learner · title_style · timeline_group
                    task_store · pipeline · utils · chzzk_api
  tools/            find_models.py · check_chzzk.py
                    score_timeline.py · check_rpm.py · torture_test.py
                    doctor.py  ← 새 PC에서 제일 먼저
  tests/            의존성 없이 도는 단위 테스트 (46개)
    fixtures/       사람이 쓴 정답 타임라인 3편 (말투 학습·검증용)
docs/               설계 문서
worklog/            작업 기록 (시간순 요약)
_legacy/            초기 코드 조각 (참고용, 실행 안 됨)
```

---

## 자주 겪는 문제

| 증상 | 원인 / 해결 |
|---|---|
| 패널에 "엔진 꺼짐" | `python main.py` 가 안 떠 있음 |
| API 키 401 | 키가 틀렸습니다. 다시 확인해 주세요 |
| API 키 403 | **대개 키가 아니라 모델 문제입니다.** `/v1/models` 는 95개를 보여주지만 실제로 호출되는 건 9개뿐이었습니다. `find_models.py` 로 되는 모델을 찾아 바꿔 보세요. 그래도 안 되면 크레딧 소진입니다 |
| 429 | 키당 RPM 초과. 설정에 키를 하나 더 넣거나 `CHZZK_LLM_RPM` 을 낮추세요 |
| 첫 호출이 40초 넘게 걸림 | NIM 콜드스타트. 정상입니다 (타임아웃 기본 150초) |
| "채팅을 한 건도 수집하지 못했습니다" | 채팅 다시보기가 없는 VOD이거나 비공개. `check_chzzk.py` 로 확인 |
| VRAM 부족 | 설정에서 Whisper 모델을 `medium` 이하로 |
| 화자 분리가 안 됨 | `HF_TOKEN` 미설정. 텍스트 변환은 정상 동작합니다 |
| 윈도우 디펜더가 exe 삭제 | PyInstaller 산출물 오탐. 폴더를 검사 예외로 등록 |

---

## 배포용 exe 만들기

```bash
pip install pyinstaller
```

```bash
pyinstaller --noconfirm --onedir --console --add-data "modules;modules" --add-data "tools;tools" main.py
```

`dist/main/` 폴더 전체를 압축해 배포하면 됩니다.

---

## 라이선스

MIT — [LICENSE](LICENSE)
