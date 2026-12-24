import argparse
from dataclasses import fields
import json, os, glob, sys
from .config import Config

def print_config_grouped(cfg, width: int = 60):
    key_w = max(len(f.name) for f in fields(cfg)) + 2

    print("\n" + "=" * width)
    print("=" * width)

    for base in type(cfg).__bases__:
        base_fields = fields(base)
        if not base_fields:
            continue
        print(f"\n[ {base.__name__} ]")
        print("-" * width)
        for f in base_fields:
            print(f"  {f.name:<{key_w}}: {getattr(cfg, f.name)}")

    print("\n" + "=" * width + "\n")

def runtime_settings() -> Config:
    pattern = os.path.join("configs", "*.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"json 파일이 없습니다: {pattern}")

    config_dict = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            config_dict.update(json.load(f))

    def pick(cls, params):
        names = {f.name for f in fields(cls)}
        return {k: v for k, v in params.items() if k in names}

    config = Config(**pick(Config, config_dict))
    print_config_grouped(config)

    os.makedirs(config.LOG_DIR, exist_ok=True)
    os.makedirs(config.ERROR_REPORT, exist_ok=True)
    os.makedirs(config.META_LOCAL_DIR, exist_ok=True)
    os.makedirs(config.CKPT_LOCAL_DIR, exist_ok=True)

    return config