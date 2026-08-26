# 🔀 다른 PC에서 이어가기

> **이 파일을 먼저 읽으세요.** 대화 기록 없이도 여기서부터 이어갈 수 있게 써 뒀습니다.
> AI에게 이어서 시킬 거라면 이 파일과 `worklog/00_INDEX.md` 를 먼저 읽으라고 하면 됩니다.

---

## 지금 어디까지 왔나

**4단계 전부 실제 데이터로 완주했습니다.** (2026-08-26, RTX 4070 SUPER)

| 단계 | 상태 | 근거 |
|---|---|---|
| 1. 채팅 수집 + 피크 탐지 | ✅ 검증됨 | 15.8시간 VOD를 39초에 35,511건 수집 |
| 2. 오디오 다운로드 | ✅ 검증됨 | yt-dlp가 치지직에서 깨져 직접 우회 구현 (아래) |
| 3. STT (WhisperX) | ✅ 검증됨 | 108구간 13분 · 12GB VRAM으로 large-v2 batch 4 여유 |
| 4. LLM 소제목 | ✅ 검증됨 | 실제 키·실제 채팅으로 호출 성공, 말투 4/4 통과 |
| 크롬 확장 UI | ✅ 검증됨 | 목 엔진 + 프리뷰 하니스로 전 화면 확인 |

테스트 **58개 전부 통과**, 고문 테스트(악의적 입력 30여 종)도 전부 방어됨.

### 첫 실제 완주 성적

12시간 22분 VOD를 **24분**에 완주했습니다.
정답 파일: `tests/fixtures/gt_14865344_계춘회_낚시방법.txt`

| 지표 | 값 |
|---|---|
| 타임라인 | 82개 (사람 정답 99개) |
| 재현율 | 35.4% (35/99) |
| 정밀도 | 42.7% |
| 시간 오차 | 중앙값 29초 (최고 ±2초) |

**화자 분리는 아직 안 됩니다.** `hf_hub_download() got an unexpected keyword
argument 'use_auth_token'` — pyannote와 huggingface_hub의 버전 충돌입니다.
STT 자체는 정상이라 텍스트 변환만 동작합니다. (HF 토큰 문제 아님)

---

## 새 PC에서 할 일 (순서대로)

### 0) 받기

```bash
git clone https://github.com/ryujeehoo/CHZ_TIME_LINE.git
```

```bash
cd CHZ_TIME_LINE/Python_Engine
```

### 1) 설치

파이썬은 **3.10~3.13 일반 빌드**를 쓰세요.
(3.13t free-threaded 는 PyTorch 미지원, 3.14는 whisperx 휠이 없을 수 있음)

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

```bash
pip install -r requirements.txt
```

FFmpeg 도 필요합니다.

```bash
winget install Gyan.FFmpeg
```

### 2) API 키 넣기

예시 파일이 들어 있으니 복사해서 채우면 됩니다. (`.env` 는 git에 안 올라갑니다)

```bash
copy .env.example .env
```

```
NVIDIA_API_KEY=nvapi-xxxxx
NVIDIA_API_KEY_2=nvapi-yyyyy
```

키는 [build.nvidia.com](https://build.nvidia.com) 에서 무료 발급.
여러 개 넣으면 죽은 키를 자동으로 건너뜁니다.

### 3) 🩺 진단 — 이게 제일 중요합니다

```bash
python tools/doctor.py
```

파이썬·FFmpeg·GPU·torch·whisperx·yt-dlp·치지직 API·LLM 키·모델·테스트를
한 번에 확인하고 `doctor_report.txt` 로 저장합니다.

**막히면 그 파일을 그대로 AI에게 보여주면 됩니다.** (키는 자동으로 가려집니다)

### 4) 실제 완주 — 남은 마지막 검증

```bash
python main.py
```

크롬에서 `chrome://extensions` → 개발자 모드 → "압축해제된 확장 프로그램 로드"
→ `Extension` 폴더 선택. 그다음 치지직 VOD 페이지에서 패널의 **타임라인 생성**.

**짧은 영상(1~2시간)부터**, 설정의 '최대 타임라인'은 **25로 시작**하세요.

---

## 완주하면 이걸 확인해서 알려주세요

이 4가지가 이 프로젝트의 마지막 미지수입니다.

1. **yt-dlp 다운로드가 되는가** — 치지직 VOD 주소를 yt-dlp가 받는지 한 번도 확인 못 했습니다.
2. **WhisperX 정확도** — 특히 고유명사(스트리머 이름). STT가 이름을 뭉개면
   `title_style` 의 "이름만 쓰기" 규칙이 무용지물이 됩니다.
3. **화자 분리** — HF 토큰 + 모델 약관 동의가 필요합니다. 안 되면 텍스트 변환만 동작합니다.
4. **VRAM 부족 시 자동 감소** — `_transcribe_with_oom_guard` 가 batch_size 를 반씩 줄이는데
   실제로 OOM 을 만나본 적이 없습니다.

### 결과 채점

STT까지 돌아간 결과가 나오면 정답과 대조할 수 있습니다.

```bash
python tools/score_timeline.py --truth tests/fixtures/gt_14833297_계춘회_4주년.txt --result <결과.json>
```

`<결과.json>` 은 `/api/v1/status/<task_id>` 응답을 그대로 저장한 파일이면 됩니다.

---

## 알고 가면 좋은 것 (같은 함정을 다시 밟지 않게)

이미 피 보고 알아낸 것들입니다. **고치기 전에 여기부터 확인하세요.**

| 함정 | 실제로 무슨 일이 |
|---|---|
| `/v1/models` 는 95개를 보여주는데 **실제 호출되는 건 9개** | 목록에 있다고 되는 게 아닙니다. `tools/find_models.py` 로 확인 |
| **403은 대개 키가 아니라 모델 문제** | "키 만료"로 오진해서 멀쩡한 키를 죽이던 버그가 있었습니다 |
| 채팅 API에 `previousVideoChatSize` 를 넣으면 **HTTP 400** | 원본 설계서에 있던 값인데 서버가 거부합니다 |
| `max_peaks=25` 는 사람 기준 **재현율 19%** | 150이면 74%. STT 시간과의 교환입니다 |
| **채팅만으로는 재현율 60%가 천장** | 놓친 지점 115건 vs 맞춘 지점 122건 — 채팅량이 판단을 거의 구분 못 합니다 |
| 신뢰도는 LLM이 아니라 **근거로 계산** | LLM은 STT가 없어도 전부 0.8을 줍니다 |
| **yt-dlp로 치지직 VOD를 못 받습니다** | 오디오가 파일 하나의 byte-range로 쪼개져 있는데(`sourceURL` 없는 `Initialization`) yt-dlp의 MPD 파서가 `KeyError('sourceURL')`로 죽습니다. 2026.08.19 최신판에서도 재현. `modules/downloader.py`가 매니페스트를 직접 파싱해 우회합니다 |
| **cuDNN 8/9 충돌은 예외가 아니라 프로세스 즉사** | ctranslate2가 cuDNN 8을 찾는데 torch(cu121)는 9만 갖고 있습니다. try/except로 못 잡고 **엔진 서버가 통째로 내려갑니다.** `stt_engine._register_cudnn_dll_dir()` 가 막습니다 |
| **모델이 하루 만에 404로 죽을 수 있습니다** | 2026-08-26 아침엔 되던 `meta/llama-3.3-70b`가 오후에 `Function not found for account`. llama 계열 전부 사망, `openai/gpt-oss-20b`만 생존. 갑자기 결과가 비면 **모델부터 의심**하세요 |
| 테스트가 **함수를 통째로 가짜로 갈아끼우면** 그 함수는 검증된 게 아닙니다 | `generate_timeline_chapter` 마지막 줄의 이름 오타(`dialogue`)로 108구간 결과가 전부 버려졌는데, 57개 테스트가 전부 통과했습니다. 실제 완주로만 잡혔습니다 |

---

## 다음에 해볼 것 (재현율 60% 천장 넘기)

놓친 40%는 **정보가 음성에만 있는 항목**들입니다.
`선장 모자`, `죽고 살려주고 하면 자원 아끼는 거 아님?` 같은 것들이라
채팅 임계값을 아무리 만져도 안 나옵니다. **GPU가 있어야 손댈 수 있습니다.**

유력한 방법: 저품질 STT(`medium`)를 **영상 전체에 1회** 돌려서
말버릇·주제 전환으로 **피크를 만들어내기**.
지금은 이미 뽑힌 구간의 시작점만 보정하고 있어서,
"자 오늘 해볼 게임은" 같은 순간은 채팅이 안 튀면 아예 후보에 못 올라옵니다.
(`modules/trigger_learner.py` 의 `VERBAL_TRIGGERS` 참고)

---

## 자세한 기록

`worklog/00_INDEX.md` 에 13개 문서가 시간순으로 정리돼 있습니다.
특히 볼 만한 것:

- `09_말투학습.md` — 정답 267건으로 제목 말투를 학습한 과정
- `10_2단구조_및_역할인식.md` — 매니저=스트리머 발견 (적중률 100%)
- `12_재현율_개선시도.md` — **실패한 시도 2건도 기록**해 뒀습니다. 같은 걸 또 시도하지 마세요
- `13_고문테스트.md` — 악의적 입력으로 찾은 결함 10건
- `06_남은일_TODO.md` — 남은 일 전체 목록
