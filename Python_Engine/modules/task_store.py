"""
task_store.py - 작업(Task) 상태 저장소

확장 프로그램이 1.5초마다 폴링해서 진행률을 가져갑니다.
백그라운드 스레드와 API 스레드가 동시에 접근하므로 Lock으로 보호합니다.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import config

TOTAL_STEPS = 4
# 실제 실행 순서와 번호를 일치시킵니다. (진행률이 역행하지 않도록)
# 채팅 분석을 먼저 하는 이유: 피크가 0개면 수 GB 다운로드가 통째로 낭비되기 때문.
STEP_LABELS = {
    1: "채팅 하이라이트 분석",
    2: "오디오 다운로드",
    3: "AI 음성 분석",
    4: "타임라인 소제목 생성",
}
# 각 단계가 전체 진행률에서 차지하는 비중 (경험적으로 STT가 가장 오래 걸림)
STEP_WEIGHTS = {1: 0.15, 2: 0.20, 3: 0.50, 4: 0.15}


@dataclass
class Task:
    task_id: str
    vod_url: str
    video_no: str
    status: str = "processing"            # processing | success | failed | cancelled
    current_step: int = 0
    total_steps: int = TOTAL_STEPS
    message: str = "작업 대기 중..."
    progress: float = 0.0                 # 0.0 ~ 1.0 (전체)
    step_progress: float = 0.0            # 현재 단계 내 진행률
    logs: list[str] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancelled: bool = False

    def to_dict(self) -> dict[str, Any]:
        elapsed = int(time.time() - self.created_at)
        return {
            "task_id": self.task_id,
            "status": self.status,
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "step_label": STEP_LABELS.get(self.current_step, ""),
            "message": self.message,
            "progress": round(self.progress, 4),
            "percent": round(self.progress * 100, 1),
            "step_progress": round(self.step_progress, 4),
            "elapsed_sec": elapsed,
            "logs": self.logs[-8:],
            "result": self.result,
            "error": self.error,
            "video_no": self.video_no,
        }


class TaskStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: OrderedDict[str, Task] = OrderedDict()

    # ------------------------------------------------------------ 생성/조회
    def create(self, vod_url: str, video_no: str) -> Task:
        with self._lock:
            task = Task(task_id=str(uuid.uuid4()), vod_url=vod_url, video_no=video_no)
            self._tasks[task.task_id] = task
            self._trim()
            return task

    def get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def find_active_by_video(self, video_no: str) -> Task | None:
        """같은 VOD로 이미 돌고 있는 작업이 있으면 재사용(중복 실행 방지)."""
        with self._lock:
            for task in reversed(self._tasks.values()):
                if task.video_no == video_no and task.status == "processing":
                    return task
            return None

    def list_all(self) -> list[dict]:
        with self._lock:
            return [t.to_dict() for t in reversed(self._tasks.values())]

    def _trim(self) -> None:
        while len(self._tasks) > config.KEEP_TASK_HISTORY:
            self._tasks.popitem(last=False)

    # ------------------------------------------------------------ 갱신
    def set_step(self, task_id: str, step: int, message: str = "") -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.current_step = step
            task.step_progress = 0.0
            if message:
                task.message = message
                self._append_log(task, message)
            task.progress = self._compute_progress(step, 0.0)
            task.updated_at = time.time()

    def set_progress(self, task_id: str, message: str, step_ratio: float) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.message = message
            task.step_progress = max(0.0, min(1.0, step_ratio))
            task.progress = self._compute_progress(task.current_step, task.step_progress)
            task.updated_at = time.time()

    def log(self, task_id: str, message: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                self._append_log(task, message)

    def finish(self, task_id: str, result: dict) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.status = "success"
            task.progress = 1.0
            task.step_progress = 1.0
            task.current_step = TOTAL_STEPS
            task.message = "타임라인 추출이 완료되었습니다!"
            task.result = result
            task.updated_at = time.time()
            self._append_log(task, task.message)

    def fail(self, task_id: str, error: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.status = "cancelled" if task.cancelled else "failed"
            task.error = error
            task.message = "작업이 취소되었습니다." if task.cancelled else error
            task.updated_at = time.time()
            self._append_log(task, task.message)

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.status != "processing":
                return False
            task.cancelled = True
            task.message = "취소 요청됨... 현재 단계가 끝나면 중단됩니다."
            self._append_log(task, task.message)
            return True

    def is_cancelled(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            return bool(task and task.cancelled)

    # ------------------------------------------------------------ 내부
    @staticmethod
    def _compute_progress(step: int, step_ratio: float) -> float:
        done = sum(w for s, w in STEP_WEIGHTS.items() if s < step)
        current = STEP_WEIGHTS.get(step, 0.0) * max(0.0, min(1.0, step_ratio))
        return max(0.0, min(1.0, done + current))

    @staticmethod
    def _append_log(task: Task, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        if task.logs and task.logs[-1] == line:
            return
        task.logs.append(line)
        if len(task.logs) > 200:
            del task.logs[:-100]


store = TaskStore()
