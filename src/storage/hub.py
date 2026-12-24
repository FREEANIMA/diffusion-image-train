#hub.py
#2026-12-01 확정

import os
from huggingface_hub import hf_hub_download, HfApi, CommitOperationAdd
from src.core import monitor_error, log
from concurrent.futures import TimeoutError as FutureTimeout

@monitor_error(label="download_model", stop_on_error=False, default=None)
def download_model(repo_id:str, filename: str, local_dir:str) -> str | None:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="model",
        local_dir=local_dir,
    )

@monitor_error(label="download_meta", stop_on_error=False, default=None)
def download_meta(repo_id:str, filename: str, local_dir:str) -> str | None:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=local_dir,
    )

@monitor_error(label="upload_model", stop_on_error=False, default=False)
def upload_model(repo_id:str, accum_step:int, path:str, file_name:str) -> bool:
    api = HfApi()
    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=[
            CommitOperationAdd(path_in_repo=file_name, path_or_fileobj=path)
        ],
        commit_message=f"step {accum_step}",
    )

    return True

@monitor_error(label="upload_meta", stop_on_error=False, default=False)
def upload_meta(repo_id, path: str) -> bool:
    api = HfApi()
    api.upload_file(
        repo_id=repo_id,
        path_or_fileobj=path,
        path_in_repo=os.path.basename(path),
        repo_type="dataset",
    )

    return True

@monitor_error(label="upload_meta_folder", stop_on_error=False, default=False)
def upload_meta_folder(repo_id, path: str, timeout: float = 60.0) -> bool:
    api = HfApi()
    future = api.upload_folder(
        repo_id=repo_id,
        folder_path=path,
        path_in_repo=os.path.basename(path),
        repo_type="dataset",
        run_as_future=True,
    )
    try:
        future.result(timeout=timeout)
        return True
    except FutureTimeout:
        log(f"upload timeout {timeout}s: {path}")
        return False