import os
import gc
import time

import sqlite3
import tempfile

from src.core import log, thread_start, con, monitor_error, STOP_EVENT, monitor
from src.storage import (snapshot_checkpoint, model_save, upload_model, upload_meta,
                         convert_ema_to_safetensors, SaveDeadlineExceeded)
from src.schema import ModelState


def _size(path) -> str:
    try:
        return f"{os.path.getsize(path) / 1e6:.1f}MB"
    except OSError:
        return "missing"


class RegularBackup:
    # 다음 저장 시각 기준 이 시간(초) 전까지 model_save가 안 끝나면 취소
    CANCEL_MARGIN = 20 * 60

    def __init__(self, model_state: ModelState, save_lock, record_path, record_db):
        self.model_state = model_state
        self.save_lock = save_lock
        self._cancelled = False
        self._stages: list[str] = []
        self.record_path = record_path
        self.record_db = record_db

    @staticmethod
    def _build_stages(ema: bool) -> list[str]:
        stages = ["snapshot", "save model"]
        if ema:
            stages += ["save ema", "safetensors"]
        stages.append("upload model")
        if ema:
            stages += ["upload ema", "upload safetensors"]
        return stages

    def _stage(self, name: str):
        monitor.save_stage = name
        monitor.save_progress = self._stages.index(name) / len(self._stages)

    def _reset_save_monitor(self):
        monitor.saving = False
        monitor.save_stage = ""
        monitor.save_progress = 0.0
        monitor.save_bytes = 0
        monitor.save_bytes_total = 0
        monitor.save_file = ""

    @monitor_error("save_checkpoint", stop_on_error=False, default=False)
    def save_checkpoint(self, deadline=None, ema_model_save=False) -> bool:
        log("checkpoint & upload save...")
        self._cancelled = False
        self._stages = self._build_stages(ema_model_save)

        self._stage("snapshot")
        with self.save_lock:
            step = self.model_state.accum_step
            model_ckpt, ema_model_ckpt = snapshot_checkpoint(
                model=self.model_state.model,
                ema=self.model_state.ema,
                accum_step=step,
                optimizer=self.model_state.optimizer,
                on_gpu=False,
                ema_model_save=ema_model_save,
            )

        self.upload_record()
        log("record data completed")

        # ── 로컬 저장: 마감을 넘기면 raise -> 업로드 없이 다음 저장 대기 ──
        try:
            model_path, ema_model_path = model_save(
                model_ckpt=model_ckpt,
                ema_model_ckpt=ema_model_ckpt,
                on_stage=self._stage,
                deadline=deadline,
            )
        except SaveDeadlineExceeded as e:
            self._cancelled = True
            log(f"save canceled: {e} (다음 저장 {self.CANCEL_MARGIN // 60}분 전 마감 초과)")
            del model_ckpt, ema_model_ckpt
            gc.collect()
            return False

        monitor.save_bytes = 0
        monitor.save_bytes_total = 0
        monitor.save_file = ""
        log(f"model_save : {model_path} ({_size(model_path)})"
            + (f" | ema_model_save : {ema_model_path} ({_size(ema_model_path)})"
               if ema_model_path else " | ema skipped"))

        # ── safetensors 변환 (EMA 저장 시에만) ──
        safetensors_path = None
        if ema_model_ckpt is not None:
            self._stage("safetensors")
            try:
                safetensors_path = convert_ema_to_safetensors(
                    ema_model_ckpt,
                    os.path.join(con.CKPT_LOCAL_DIR, con.SAFETENSORS_NAME),
                )
            except Exception as e:
                log(f"safetensors 변환 실패: {e}")

        del model_ckpt, ema_model_ckpt
        gc.collect()

        # ── 업로드: model_save가 마감 안에 끝났으니 그대로 진행 ──
        uploads = [("upload model", model_path, con.MODEL_FILENAME)]
        if ema_model_path is not None:
            uploads.append(("upload ema", ema_model_path, con.EMA_FILENAME))
        if safetensors_path is not None:
            uploads.append(("upload safetensors", safetensors_path, con.SAFETENSORS_NAME))

        results = {}
        for name, path, file_name in uploads:
            self._stage(name)
            log(name)
            results[name] = upload_model(
                repo_id=con.CKPT_REPO_ID,
                accum_step=step,
                path=path,
                file_name=file_name,
            )

        ok = all(results.values())
        log("upload " + " ".join(f"{k.removeprefix('upload ')}={v}" for k, v in results.items()))
        log("model_upload completed" if ok else "model_upload failed")

        return ok

    def upload_record(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = os.path.join(tmp_dir, os.path.basename(self.record_path))

            src = sqlite3.connect(self.record_path, timeout=30)
            dst = sqlite3.connect(tmp_path)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()

            upload_meta(
                repo_id=con.LOG_REPO_ID,
                path=tmp_path,
            )

    def backup_start(self):
        interval = con.model_save_time
        use_deadline = interval > self.CANCEL_MARGIN
        next_t = time.time() + interval

        while not STOP_EVENT.is_set():
            monitor.saving = False
            
            monitor.next_save_at = next_t
            while not STOP_EVENT.is_set() and time.time() < next_t:
                time.sleep(1)

            if STOP_EVENT.is_set():
                monitor.next_save_at = None
                break

            # 저장 시작 시점 기준으로 다음 예약 -> 저장 중에도 카운트다운 계속 진행
            next_t = time.time() + interval
            deadline = next_t - self.CANCEL_MARGIN if use_deadline else None
            monitor.saving = True
            monitor.next_save_at = next_t

            step = self.model_state.accum_step
            t0 = time.time()
            ok = False
            try:
                ok = self.save_checkpoint(
                    deadline=deadline,
                    ema_model_save=con.ema_model_save,
                )
            finally:
                self._reset_save_monitor()
                status = "CANCEL" if self._cancelled else ("OK" if ok else "FAIL")
                monitor.train_state["last_save"] = (
                    f"{status} | step {step} | "
                    f"{time.strftime('%H:%M:%S')} | {time.time() - t0:.0f}s"
                )

        # ── 종료 저장 (마감 없음, 로딩바 상태만 반영) ──
        monitor.saving = True
        monitor.next_save_at = None
        try:
            self.record_db.close()
            self.save_checkpoint(
                deadline=None,
                ema_model_save=con.ema_model_save,
            )
        finally:
            self._reset_save_monitor()

        return True

    def start(self):
        run_thead = thread_start(
            target=self.backup_start,
            chunk=None,
            number=1,
        )

        return run_thead