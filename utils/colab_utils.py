"""
Colab-specific helpers: Drive mounting and dataset provisioning.
Used only when RUN_ENV == "colab" (see constants.py).

Layout assumed on Drive:
    /content/drive/MyDrive/shemo.zip
    /content/drive/MyDrive/aut.zip

Each zip is extracted to /content/datasets/<name>/ at the start of every
fresh Colab session. Drive only needs to contain the zips themselves.
"""

import os
import zipfile

DRIVE_ROOT = "/content/drive/MyDrive"
LOCAL_DATASETS_ROOT = "/content/datasets"

# Valid dataset names. Each must have a corresponding <name>.zip in DRIVE_ROOT.
DATASETS = {"shemo", "aut"}


def mount_drive():
    """Mount Google Drive once; idempotent."""
    if os.path.ismount("/content/drive") or os.path.isdir(DRIVE_ROOT):
        print("[colab] Google Drive already mounted")
        return
    from google.colab import drive  # only resolvable inside Colab
    drive.mount("/content/drive")
    print("[colab] Google Drive mounted at /content/drive")


def ensure_dataset(name: str) -> str:
    """
    Extract <DRIVE_ROOT>/<name>.zip into /content/datasets/<name>/ and return it.

    The zip on Drive is the source of truth; the extracted copy lives only for
    the duration of the Colab session (re-extracted automatically on restart).
    """
    if name not in DATASETS:
        raise ValueError(f"[colab] Unknown dataset '{name}'. Known: {sorted(DATASETS)}")

    zip_path = os.path.join(DRIVE_ROOT, f"{name}.zip")
    target = os.path.join(LOCAL_DATASETS_ROOT, name)

    if not os.path.isfile(zip_path):
        raise FileNotFoundError(
            f"[colab] Expected zip at {zip_path}, but it does not exist. "
            f"Upload '{name}.zip' to the root of your Google Drive."
        )

    # Already extracted during this session?
    if os.path.isdir(target) and os.listdir(target):
        print(f"[colab] Dataset '{name}' already extracted at {target}")
        return target

    print(f"[colab] Extracting {zip_path} -> {target} …")
    os.makedirs(LOCAL_DATASETS_ROOT, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        # Two common zip layouts:
        #   (a) shemo/F01H01.wav, shemo/...   -> extract to LOCAL_DATASETS_ROOT,
        #                                         so shemo/ lands in the right place.
        #   (b) F01H01.wav, F01N02.wav, ...   -> extract into target directly.
        wrapped = any(
            m.startswith(f"{name}/") or m.startswith(f"{name}\\")
            for m in members
        )
        if wrapped:
            zf.extractall(LOCAL_DATASETS_ROOT)
        else:
            os.makedirs(target, exist_ok=True)
            zf.extractall(target)

    if not os.path.isdir(target) or not os.listdir(target):
        raise RuntimeError(
            f"[colab] Extraction of {zip_path} finished, but '{target}' "
            f"is missing or empty. Check the zip's internal layout."
        )
    print(f"[colab] Dataset '{name}' ready at {target}")
    return target


def get_colab_dataset_paths():
    """Mount Drive and return (shemo_path, aut_path)."""
    mount_drive()
    return ensure_dataset("shemo"), ensure_dataset("aut")