import copy
import torch
import torch.nn as nn
from contextlib import contextmanager


CHUNK_NUMEL = 256 * 1024 * 1024

def _clone_to_cpu_fp32(model):
    memo = {}

    with torch.no_grad():
        for p in model.parameters():
            if id(p) not in memo:
                memo[id(p)] = nn.Parameter(
                    p.detach().to("cpu", dtype=torch.float32, copy=True),
                    requires_grad=False,
                )

        for b in model.buffers():
            if id(b) not in memo:
                memo[id(b)] = b.detach().to("cpu", copy=True)

    return copy.deepcopy(model, memo).eval()

class EMA:
    def __init__(self, model, decay, device):
        self.decay = decay
        self.step = 0
        self.device = device

        self.shadow = _clone_to_cpu_fp32(model)
        self.shadow.requires_grad_(False)
        self.shadow.to(device)

        self._bound_model = None
        self._bind(model)

    def _bind(self, model):
        sp = dict(self.shadow.named_parameters())
        mp = dict(model.named_parameters())

        self.names = list(sp.keys())
        self._shadow_list = [sp[n] for n in self.names]
        self._model_list = [mp[n].data for n in self.names]


        self._chunks = []
        start, acc = 0, 0
        for i, s in enumerate(self._shadow_list):
            acc += s.numel()
            if acc >= CHUNK_NUMEL:
                self._chunks.append((start, i + 1))
                start, acc = i + 1, 0
        if start < len(self._shadow_list):
            self._chunks.append((start, len(self._shadow_list)))

        state_keys = set(model.state_dict().keys())
        sb = dict(self.shadow.named_buffers())

        self._buf_pairs = []
        self._slow_bufs = []

        for name, buf in model.named_buffers(remove_duplicate=False):
            if name not in state_keys:
                continue
            existing = sb.get(name, None)
            if existing is not None and existing.shape == buf.shape:
                self._buf_pairs.append((existing, buf))
            else:
                self._slow_bufs.append((name, buf))

        self._bound_model = model
        
        assert len({t.dtype for t in self._model_list}) == 1, "mixed param dtypes"
        
        if self._shadow_list[0].device.type == "cpu":
            max_chunk = max(sum(t.numel() for t in self._shadow_list[a:b]) for a, b in self._chunks)
            self._pin = torch.empty(max_chunk, dtype=self._model_list[0].dtype).pin_memory()
        else:
            self._pin = None

    @torch.no_grad()
    def update(self, model, every):
        if model is not self._bound_model:
            self._bind(model)

        self.step += every
        decay = min(self.decay, (1 + self.step) / (10 + self.step)) ** every
        w = 1.0 - decay

        shadow_dev = self._shadow_list[0].device
        for a, b in self._chunks:
            s = self._shadow_list[a:b]
            if self._pin is not None:
                views, off = [], 0
                for t in self._model_list[a:b]:
                    n = t.numel()
                    v = self._pin[off:off + n].view(t.shape)
                    v.copy_(t, non_blocking=True)        # GPU -> pinned (bf16 그대로)
                    views.append(v); off += n
                torch.cuda.current_stream().synchronize()
                m = [v.float() for v in views]           # CPU에서 fp32 변환 (새 텐서라 버퍼 재사용 안전)
            else:
                m = [t.to(shadow_dev, dtype=torch.float32) for t in self._model_list[a:b]]
            torch._foreach_lerp_(s, m, w)
            del m

        for dst, src in self._buf_pairs:
            dst.copy_(src)

        for name, buf in self._slow_bufs:
            buf_target = buf.detach().to(self.device)
            module_path, _, buf_name = name.rpartition(".")
            target_module = self.shadow.get_submodule(module_path) if module_path else self.shadow
            setattr(target_module, buf_name, buf_target)
        if self._slow_bufs:
            self._bound_model = None

        return {"step": self.step, "decay": decay}

    @contextmanager
    def swapped_into(self, model):
        mp = dict(model.named_parameters())
        backup = [mp[n].data.to("cpu", copy=True) for n in self.names]   # 학습 가중치 백업 (bf16, 약 11.6GB RAM)
        try:
            with torch.no_grad():
                for n, s in zip(self.names, self._shadow_list):
                    mp[n].data.copy_(s)                                   # CPU fp32 -> GPU bf16
            yield
        finally:
            with torch.no_grad():
                for n, b in zip(self.names, backup):
                    mp[n].data.copy_(b)   

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict):
        # 기존 bf16 EMA 체크포인트도 fp32로 캐스팅되어 로드됨
        # (단, 이미 bf16에서 잃은 정밀도는 복구되지 않음)
        self.shadow.load_state_dict(state_dict, strict=False)
        self._bound_model = None

    def to(self, device):
        self.device = device
        self.shadow.to(device)
        self._bound_model = None
        return self