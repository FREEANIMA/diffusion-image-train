import torch
import gc
import time

from src.core import train_profiled, con, thread_start, monitor_stop, get, q, monitor, log, monitor_error
from src.schema import TrainInput, ModelState, ExternalModel, SamplingInput
from src.sampling import ImageSampling, save_image
from .train_one_step import optimizer_step, ema_optimizer_step, train_one_step
from contextlib import nullcontext

class TrainEngine:
    def __init__(self, model_state:ModelState, external_model:ExternalModel, validation:ImageSampling, save_lock, conn):
        self.model_state = model_state

        self.external_model = external_model
        self.sample_count  = 0
        self.conn = conn

        self.model_state.optimizer.zero_grad(set_to_none=True)
        self.save_lock = save_lock

        self.validation = validation
        self._overfit_batch = None

        self._step_i = 0
        self._warmup = 3
        self._ema_dt = None

    def update_sql(self, filenames: list[str]):
        self.conn.executemany("""
            INSERT INTO use_record (filename, count)
            VALUES (?, 1)
            ON CONFLICT(filename)
            DO UPDATE SET count = count + 1
        """, [(filename,) for filename in filenames])

        self.conn.commit()

    @train_profiled("external", vram=False)
    def input_setting(self, batch) -> tuple[TrainInput, SamplingInput, list[str]]:
        image :torch.Tensor = batch["image"].to(device=con.device, dtype=con.torch_dtype, non_blocking=True)
        prompts = batch["prompts"]
        filename = batch["filename"]

        H = batch["H"]
        W = batch["W"]
        validation_prompt = prompts[0]

        prompts = [
            con.init_prompt if torch.rand(1).item() < con.drop_prob else p
            for p in prompts
        ]

        text_emb = self.external_model.text_encoder.encoder(captions=prompts)
        train_input = TrainInput(
            image=image,
            text_emb=text_emb,
            H=H, W=W,
        )
        validation_input = SamplingInput(
            image=image[:1].detach().clone().cpu(),
            prompt=validation_prompt,
            H=H, W=W,
            B=1, cfg=con.cfg_scale, steps=con.sample_steps
        )

        return train_input, validation_input, filename

    @monitor_error("run_train", stop_on_error=True, default=False)
    @train_profiled("total", vram=False)
    def run_train(self, batch) -> bool:
        train_input, validation_input, filename = self.input_setting(batch)

        print("1")
        
        N = train_input.H * train_input.W
        monitor.train_state["image"]     = train_input.image.shape
        monitor.train_state["text_emb"]   = train_input.text_emb.shape
        monitor.train_state["N"]          = f"image token : {N}"

        train_one_step(model=self.model_state.model, train_input=train_input)

        self.sample_count += batch["image"].shape[0]

        if self.sample_count >= con.accum_batch:
            n_samples, self.sample_count = self.sample_count, 0
            grad_norm, grad_norm_ok = optimizer_step(
                model=self.model_state.model,
                optimizer=self.model_state.optimizer,
                n_samples=n_samples,
            )
            
            if grad_norm_ok:    
                monitor.train_state["grad_norm"]  = grad_norm
                ema_optimizer_step(
                    model=self.model_state.model, 
                    ema=self.model_state.ema, 
                    accum_step=self.model_state.accum_step
                )

                self.model_state.accum_step  += 1
                monitor.train_state["accum_step"] = self.model_state.accum_step

                if self.model_state.accum_step % con.validation_every == 0:
                    del train_input
                    self.model_state.optimizer.zero_grad(set_to_none=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    try:
                        ctx = nullcontext() if con.overfit else self.model_state.ema.swapped_into(self.model_state.model)
                        with ctx:
                            images = self.validation.sampling(sampling_input=validation_input)

                        if images is None:
                            log("sampling error")
                            return True
                        
                        save_dir = f"{con.LOG_DIR}/sample_{self.model_state.accum_step}"

                        if save_image(images=images, save_dir=save_dir, upload=con.upload, filenames=[filename[0]]) is None:
                            log("image error")
                            return True
                    finally:
                        self.external_model.text_encoder.to_gpu()
                        self.external_model.image_decoder.to_cpu()
                        self.model_state.model.train()
                        gc.collect()
                        torch.cuda.empty_cache()

                    log("sampling completed")
            else:
                log(f"{self.model_state.accum_step} : grad_norm Nan")

            self.update_sql(filename)
            
        return True
    
    @monitor_stop("train_run")
    @train_profiled("run", vram=False)
    def run(self):
        self.model_state.model.train()

        t_get = 0.0
        if con.overfit and self._overfit_batch is not None:
            # 캐시 완료 후에는 큐를 건드리지 않고 바로 캐시 배치 사용
            batch = self._overfit_batch
        else:
            t0 = time.perf_counter()
            ok, batch = get(q.batch_q, "batch_q", stall_limit=con.stall_limit)
            t_get = time.perf_counter() - t0
            if not ok:
                return False

            if con.overfit:
                if con.overfit_filename not in batch["filename"]:
                    return True
                self._overfit_batch = batch
                log(f"overfit: cached {con.overfit_filename}")
                return True

        t1 = time.perf_counter()
        with self.save_lock:
            t_lock = time.perf_counter() - t1

            t2 = time.perf_counter()
            self.run_train(batch=batch)
            torch.cuda.synchronize()
            t_train = time.perf_counter() - t2

        # 워밍업 스텝은 로그에서 제외
        self._step_i += 1
        if self._step_i <= self._warmup:
            return True

        if self._ema_dt is None:
            self._ema_dt = t_train
        slow_train = t_train > max(self._ema_dt * 2, 0.05)
        if not slow_train:
            self._ema_dt = 0.95 * self._ema_dt + 0.05 * t_train

        if t_get > 0.5 or t_lock > 0.5 or slow_train:
            log(
                f"SLOW i={self._step_i} accum={self.model_state.accum_step} "
                f"get={t_get:.2f}s lock={t_lock:.2f}s train={t_train:.2f}s "
                f"(avg={self._ema_dt:.2f}s) "
                f"qsize={q.batch_q.qsize()}"
            )

        return True
    
    def start(self):
        run_thead = thread_start(target=self.run, chunk=None, number=1)
        return run_thead