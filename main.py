
import os
import logging
import warnings
import sys
sys.setswitchinterval(0.0005)

def setup_training_env():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)

    warnings.filterwarnings("ignore")
    logging.getLogger("torch").setLevel(logging.ERROR)
    logging.getLogger("torch._dynamo").setLevel(logging.ERROR)
    logging.getLogger("torch._inductor").setLevel(logging.ERROR)
    logging.getLogger("torch._sympy.interp").setLevel(logging.CRITICAL)

setup_training_env()

# main.py
from backend.app import run
from src.core import STOP_EVENT

if __name__ == "__main__":
    print(f"switchinterval={sys.getswitchinterval()}")
    
    try:
        run()
    finally:
        STOP_EVENT.set()   # uvicorn이 끝난 뒤 학습 스레드들에게 종료 신호