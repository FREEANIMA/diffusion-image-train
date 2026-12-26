import tarfile
import os
from threading import Thread
from queue import Queue
import requests
import pandas as pd

from huggingface_hub import HfApi, hf_hub_url, get_token
from src.core import thread_start, put, con, q, STOP_EVENT, monitor_stop, get, log
from src.storage import download_meta
from src.network import patchify2d
import re
import torch
import io
import json
import random
from threading import Thread, Lock

# torch.save(
# {
#     "latent": latent[i:i+1].clone(),
#     "meta": {
#         "filename": filename,
#         "resolution": f"{H*32}x{W*32}",
#     },
# },

class StreamingDownload:
    def __init__(self, conn):
        self.tar_q: Queue = Queue()
        self.conn = conn
        self.db_lock = Lock()


    def dup_check(self, filename):
        with self.db_lock:
            result = self.conn.execute(
                "SELECT count FROM use_record WHERE filename = ?",
                (filename,)
            ).fetchone()

        return result is not None and result[0] >= 1

    def open_stream(self, tar: str):
        url = hf_hub_url(
            repo_id=con.CACH_REPO_ID,
            filename=tar,
            repo_type="dataset",
        )
        token = get_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}

        r = requests.get(url, headers=headers, stream=True, timeout=(10, 60))
        r.raise_for_status()

        return r

    def load_metadata(self, tar_name: str) -> pd.DataFrame:
        stem = os.path.splitext(tar_name)[0]
        meta_name = f"{stem}.parquet"
        parquet_path = download_meta(
            repo_id=con.META_REPO_ID,
            filename=f"meta/{meta_name}",
            local_dir=os.path.dirname(con.META_LOCAL_DIR)
        )
        print(parquet_path)

        return pd.read_parquet(parquet_path)

    def build_map(self, df: pd.DataFrame) -> dict:
        stem = df["filename"].map(lambda x: os.path.splitext(os.path.basename(x))[0])
        return dict(zip(stem, df["caption"]))

    def mapping(self, caption_map: dict, filename: str) -> str | None:
        stem = os.path.splitext(os.path.basename(filename))[0]
        raw = caption_map.get(stem)
        if not isinstance(raw, str):   # 없음, NaN
            return None

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            print(f"[skip] caption parse 실패: {stem}")
            return None

        if not isinstance(data, dict):
            return None

        choices = [data[k] for k in ("short", "medium", "long") if data.get(k)]

        return random.choice(choices) if choices else None
    
    @monitor_stop(label="stream_one")
    def stream_one(self) -> bool:
        ok, tar_name = get(self.tar_q, "tar_q", stall_limit=con.stall_limit)
        if not ok:
            return False
        
        df = self.load_metadata(tar_name)
        caption_map = self.build_map(df)

        r = self.open_stream(tar_name)
        
        try:
            r.raw.decode_content = True
            with tarfile.open(fileobj=r.raw, mode="r|") as tf:
                for member in tf:
                    if STOP_EVENT.is_set():
                        return False
                    if not member.isfile():
                        continue
                    if not member.name.endswith(".pt"):
                        continue

                    f = tf.extractfile(member)
                    if f is None:
                        continue

                    buf = io.BytesIO(f.read())
                    data = torch.load(buf, map_location="cpu")

                    filename = data["meta"]["filename"]
                    n = self.conn.execute("SELECT COUNT(*) FROM use_record").fetchone()[0]
                    print("check:", repr(filename), "rows=", n, "dup=", self.dup_check(filename), flush=True)
                    
                    if self.dup_check(filename=filename):
                        log(f"dup: {filename}")
                        continue
                    
                    key = data["meta"]["resolution"]
                    latent = data["latent"]

                    caption = self.mapping(caption_map=caption_map, filename=filename)
                    if caption is None:
                        continue

                    if con.IMAGE_NSFW:
                        age_rating = "R18"
                    else:
                        age_rating = "ALL"

                    caption = f"{con.init_prompt}, Age Rating {age_rating} | {caption}"

                    _, _, H, W = latent.shape
                    latent = patchify2d(latent)       # B, C, H, W -> B, H*W, C

                    if latent.shape[2] != con.image_channels:
                        continue
                    
                    param = {
                        "filename" : filename,
                        "key"      : key,
                        "latent"    : latent,
                        "prompt"  : caption,
                        "H"        : H,
                        "W"        : W
                    }
                    if not put(
                        q.bucket_q[key], 
                        data=param, 
                        label=f"bucket_q/{key}",
                        stall_limit=con.stall_limit
                    ):
                        return False

        finally:
            r.close()

        return True

    def search_tar(self) -> list[str]:
        files = HfApi().list_repo_files(
            repo_id=con.CACH_REPO_ID,
            repo_type="dataset",
        )

        return sorted(
            f for f in files
            if f.endswith(".tar")
            and (
                match := re.search(r"_(\d{6})\.tar$", f)
            )
            and int(match.group(1)) in con.filter_list
        )
    
    def start(self) -> list[Thread]:
        tars = self.search_tar()
        print(tars)
        for tar in tars:
            self.tar_q.put(tar)

    
        stream_thread = thread_start(
            target=self.stream_one,
            chunk=None,
            number=con.num_streams
        )

        return stream_thread