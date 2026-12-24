import torch
from transformers import AutoModel, AutoTokenizer
from src.core import con
import gc

class TextEncoder():
    def __init__(self, model_name="Qwen/Qwen2.5-3B-Instruct"):
        self.model_name = model_name
        self.text_encoder, self.tokenizer = self.download_qwen()
        self.hidden_size = self.text_encoder.config.hidden_size

    def download_qwen(self):
        text_encoder = AutoModel.from_pretrained(
            self.model_name,
            dtype=torch.bfloat16,
            device_map=con.device,
            use_safetensors=True,
        )

        self._apply_fp8_weight_only(text_encoder)

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        tokenizer.padding_side = "right"

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        text_encoder.requires_grad_(False)
        text_encoder.eval()
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        return text_encoder, tokenizer

    @staticmethod
    def _apply_fp8_weight_only(model):
        from torchao.quantization import quantize_, Float8WeightOnlyConfig
        
        quantize_(
            model,
            Float8WeightOnlyConfig(),
            filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear),
        )
        return model

    @torch.no_grad()
    def encoder(self, captions):
        if isinstance(captions, str):
            captions = [captions]

        tokens = self.tokenizer(
            captions,
            padding=True,
            pad_to_multiple_of=16,
            max_length=con.MAX_NEW_TOKENS,
            truncation=True,
            return_tensors="pt",
        ).to(con.device)

        out = self.text_encoder(
            input_ids=tokens.input_ids,
            attention_mask=tokens.attention_mask,
            output_hidden_states=True,
        )

        text_emb = out.hidden_states[-2].to(dtype=con.torch_dtype)

        pad = ~tokens.attention_mask.bool()[..., None]
        text_emb = text_emb.masked_fill(pad, 0)

        return text_emb

    def to_cpu(self):
        self.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        return self

    def to_gpu(self):
        self.text_encoder.to(con.device)
        return self