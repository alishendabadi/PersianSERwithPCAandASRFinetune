"""
Colab-specific helpers: Drive mounting and dataset provisioning.
Used only when RUN_ENV == "colab" (see constants.py).
"""

import os
import zipfile

DRIVE_ROOT = "/content/drive/MyDrive"

# Per-dataset provisioning config.
#   folder     : folder name expected under DRIVE_ROOT after extraction
#   gdrive_id  : Google-Drive file ID of a .zip of the folder, or None
#   zip_name   : filename to save the download as (any name works)
# If you upload the folders to Drive manually, leave gdrive_id as None.
DATASETS = {
    "shemo": {"folder": "shemo", "gdrive_id": None, "zip_name": "shemo.zip"},
    "aut":   {"folder": "aut",   "gdrive_id": None, "zip_name": "aut.zip"},
}


def mount_drive():
    """Mount Google Drive once; idempotent."""
    from google.colab import drive  # only resolvable inside Colab
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
        print("[colab] Google Drive mounted at /content/drive")
    else:
        print("[colab] Google Drive already mounted")


def ensure_dataset(name: str) -> str:
    """
    Return the absolute path to dataset `name` inside Drive.
    If missing, download + extract it via gdown (requires gdrive_id).
    """
    info = DATASETS[name]
    target = os.path.join(DRIVE_ROOT, info["folder"])

    if os.path.isdir(target) and os.listdir(target):
        print(f"[colab] Dataset '{name}' found at {target}")
        return target

    gid = info["gdrive_id"]
    if gid is None:
        raise FileNotFoundError(
            f"[colab] Dataset '{name}' not found at {target} and no gdrive_id "
            f"is configured. Either upload the folder to Drive manually, or "
            f"set DATASETS['{name}']['gdrive_id'] in utils/colab_utils.py."
        )

    import gdown
    tmp_zip = f"/content/{info['zip_name']}"
    print(f"[colab] Downloading '{name}' from Drive (id={gid}) -> {tmp_zip}")
    gdown.download(id=gid, output=tmp_zip, quiet=False)

    print(f"[colab] Extracting {tmp_zip} -> {DRIVE_ROOT}")
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(DRIVE_ROOT)

    if not os.path.isdir(target):
        raise RuntimeError(
            f"[colab] Extraction finished, but expected folder '{target}' "
            f"does not exist. Check the zip's internal folder layout."
        )
    return target


def get_colab_dataset_paths():
    """Mount Drive and return (shemo_path, aut_path)."""
    mount_drive()
    return ensure_dataset("shemo"), ensure_dataset("aut")