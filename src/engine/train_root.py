import os
from threading import RLock, Thread

from src.core import monitor_error, log, monitor, vram_use, thread_affinity, con
from src.external import TextEncoder, ImageDecoder
from src.dataloader import StreamingDownload, BatchMaker
from src.train import TrainEngine
from src.sampling import ImageSampling
from src.schema import ExternalModel, ModelState
from src.storage import download_meta, upload_meta

from .setup import setup
from .regular_backup import RegularBackup
import sqlite3

class TrainRoot:
    def __init__(self):
        log("_build start")
        result = self._build()
        if result is None:
            raise RuntimeError("BuildTrain 생성 실패 (원인은 _build 로그 참고)")

        model_state, external_model = result
                
        log("_build success")

        self.record_path = download_meta(
            repo_id=con.LOG_REPO_ID,
            filename="use_record.db",
            local_dir=con.LOG_DIR,
        )

        if self.record_path is None:
            self.record_path = os.path.join(con.LOG_DIR, "use_record.db")

        self.record_db = self.get_db()
        self.make_sql(self.record_db)
        conn=self.get_db()

        save_lock   = RLock()
        self.stream = StreamingDownload(conn)
        self.batch  = BatchMaker()
        self.sampling = ImageSampling(model=model_state.model, external_model=external_model)

        self.engine = TrainEngine(
            model_state=model_state,
            external_model=external_model,
            save_lock=save_lock,
            validation=self.sampling,
            conn=conn,
        )
        self.save   = RegularBackup(model_state=model_state, save_lock=save_lock)


    @monitor_error("_build", stop_on_error=True, default=None)
    def _build(self) -> tuple[ModelState, ExternalModel] | None:
        with vram_use("text_encoder", monitor.vram):
            text_encoder = TextEncoder()

        with vram_use("image_decoder", monitor.vram):
            image_decoder = ImageDecoder()

        image_decoder.to_cpu()

        external_model = ExternalModel(image_decoder=image_decoder, text_encoder=text_encoder)

        with vram_use("model_setting", monitor.vram):
            model_state = setup()

        return model_state, external_model

    def get_db(self):
        conn = sqlite3.connect(
            self.record_path,
            check_same_thread=False,
            timeout=30,
        )
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def make_sql(self, conn):
        os.makedirs(con.LOG_DIR, exist_ok=True)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS use_record (
                filename TEXT PRIMARY KEY,
                count INTEGER NOT NULL DEFAULT 0
            )
        """)
        conn.commit()

    def monitor_thread(self, threads):
        for thread_group in threads:
            if isinstance(thread_group, (list, tuple)):
                for thread in thread_group:
                    thread.join()
            elif thread_group is not None:
                thread_group.join()

        log("All threads stopped. Uploading record DB.")
        self.upload_record()

    def upload_record(self):
        self.record_db.close()

        upload_meta(
            repo_id=con.LOG_REPO_ID,
            filename="use_record.db",
            local_path=self.record_path,
        )

    def start(self) -> None:
        log("Engine start")

        allowed = sorted(os.sched_getaffinity(0))
        n_run = 2 if len(allowed) >= 6 else 1
        run_cores = set(allowed[:n_run])
        other_cores = set(allowed[n_run:]) or set(allowed)

        with thread_affinity(run_cores):
            engine_threads = self.engine.start()
            monitor.threads["engine"] = engine_threads

        with thread_affinity(other_cores):
            stream_threads = self.stream.start()
            batch_threads = self.batch.start()
            save_threads = self.save.start()

            monitor.threads["stream"] = stream_threads
            monitor.threads["batch"] = batch_threads
            monitor.threads["save"] = save_threads

        workers = [
            engine_threads,
            stream_threads,
            batch_threads,
            save_threads,
        ]

        monitor_thread = Thread(
            target=self.monitor_thread,
            args=(workers,),
            name="monitor_thread",
            daemon=False,
        )
        monitor_thread.start()

        monitor.threads["monitor"] = monitor_thread