import os
from threading import RLock

from src.core import monitor_error, log, monitor, vram_use, thread_affinity, con
from src.external import TextEncoder, ImageDecoder
from src.batch_maker import StreamingDownload, BucketMaker, BatchMaker
from src.train import TrainEngine
from src.sampling import VdieoSampling
from src.schema import ExternalModel, ModelState

from .setup import setup
from .regular_backup import RegularBackup
from .vram_test import run as check_vram

class TrainRoot:
    def __init__(self):
        log("_build start")
        result = self._build()
        if result is None:
            raise RuntimeError("BuildTrain 생성 실패 (원인은 _build 로그 참고)")

        model_state, external_model = result
                
        log("_build success")

        save_lock   = RLock()
        self.stream = StreamingDownload()
        self.batch  = BatchMaker()
        self.bucket = BucketMaker()
        self.sampling = VdieoSampling(model=model_state.model, external_model=external_model)

        self.engine = TrainEngine(model_state=model_state, external_model=external_model, save_lock=save_lock, validation=self.sampling)
        self.save   = RegularBackup(model_state=model_state, save_lock=save_lock)

    @monitor_error("_build", stop_on_error=True, default=None)
    def _build(self) -> tuple[ModelState, ExternalModel] | None:
        with vram_use("text_encoder", monitor.vram):
            text_encoder = TextEncoder()

        with vram_use("image_decoder", monitor.vram):
            image_decoder = ImageDecoder()

        image_decoder.to_cpu()

        external_model = ExternalModel(text_encoder=text_encoder, image_decoder=image_decoder)

        with vram_use("model_setting", monitor.vram):
            model_state = setup()

        # if not check_vram(external_model=external_model, model_state=model_state):
        #     return None
        
        return model_state, external_model
    
    def start(self) -> None:
        log("Engine start")

        allowed = sorted(os.sched_getaffinity(0))
        n_run = 2 if len(allowed) >= 6 else 1
        run_cores = set(allowed[:n_run])
        other_cores = set(allowed[n_run:]) or set(allowed)

        with thread_affinity(run_cores):
            monitor.threads["engine"] = self.engine.start()

        with thread_affinity(other_cores):
            monitor.threads["stream"] = self.stream.start()
            monitor.threads["batch"]  = self.batch.start()
            monitor.threads["save"]   = self.save.start()
            monitor.threads["bucket"] = self.bucket.start()