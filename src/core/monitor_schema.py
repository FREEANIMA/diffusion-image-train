import time
from collections import deque
from dataclasses import dataclass, field

@dataclass
class Monitor:
    log: deque = field(default_factory=lambda: deque(maxlen=2048))
    threads: dict = field(default_factory=dict)
    q_get_size: dict = field(default_factory=dict)
    q_put_size: dict = field(default_factory=dict)
    q_labels: dict = field(default_factory=dict)   # id(q) -> label (UI 표시용)
    last_put: dict = field(default_factory=dict)   # id(q) -> 마지막 put 성공 시각 (monotonic)
    last_get: dict = field(default_factory=dict)   # id(q) -> 마지막 get 성공 시각 (monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    vram: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    train_state: dict = field(default_factory=dict)
    sigma_schedule: deque = field(default_factory=lambda: deque(maxlen=2048))
    image_loss: deque = field(default_factory=lambda: deque(maxlen=2048))
    next_save_at: float | None = None
    saving: bool = False
    save_stage: str = ""
    save_progress: float = 0.0
    save_bytes: int = 0          # 현재 저장 중인 파일의 누적 바이트
    save_bytes_total: int = 0    # 예상 총 바이트 (이전 저장 크기 기준, 없으면 0)
    save_file: str = ""

    def snapshot(self) -> dict:
        now = time.monotonic()
        labels = dict(self.q_labels)

        # 모든 큐가 하나의 last_activity를 공유 (어느 큐든 get/put 성공하면 전체 리셋)
        ago = now - self.last_activity
        all_labels = set(labels.values())

        return {
            "log": list(self.log),
            "threads": dict(self.threads),
            "q_get_size": dict(self.q_get_size),
            "q_put_size": dict(self.q_put_size),
            # monotonic 값은 프로세스 밖에서 의미가 없으므로 "경과 초"로 변환
            "last_put_ago": {l: ago for l in all_labels},
            "last_get_ago": {l: ago for l in all_labels},
            # 큐별 원본 값 (정체된 버킷 확인용, 프런트에서 필요할 때 사용)
            "last_put_ago_per_queue": {labels.get(k, str(k)): now - v for k, v in list(self.last_put.items())},
            "last_get_ago_per_queue": {labels.get(k, str(k)): now - v for k, v in list(self.last_get.items())},
            "last_activity_ago": ago,
            "vram": dict(self.vram),
            "timings": dict(self.timings),
            "train_state": dict(self.train_state),
            "sigma_schedule": list(self.sigma_schedule),
            "image_loss": list(self.image_loss),
            "next_save_at": self.next_save_at,
            "saving": self.saving,
            "save_stage": self.save_stage,
            "save_progress": self.save_progress,
            "save_bytes": self.save_bytes,
            "save_bytes_total": self.save_bytes_total,
            "save_file": self.save_file,
        }