import os
from datetime import datetime
from PIL import Image

from src.core import con, error_report, base_id
from src.storage import upload_meta_folder

def save_image(images: list[Image.Image], save_dir: str, filenames: list[str], upload: bool = False) -> list[str] | None:
    try:
        assert len(images) > 0, "empty images"
        assert len(filenames) == len(images), "filenames length mismatch"

        os.makedirs(save_dir, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        paths = []
        for i, (img, filename) in enumerate(zip(images, filenames)):
            path = os.path.join(save_dir, f"{base_id(filename)}_{ts}_{i}.png")
            img.save(path)
            paths.append(path)

        if upload:
            upload_meta_folder(repo_id=con.LOG_REPO_ID, path=save_dir)

        return paths
    except Exception as e:
        error_report(e)
        return None