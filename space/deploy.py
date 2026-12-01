"""Push space/ to the Hugging Face Space Rik0411/medproqa and switch its mode.

    python space/deploy.py --mode live      # Gradio app on cpu-upgrade (paid, sleeps after 15 min idle)
    python space/deploy.py --mode static    # free: static page of recorded outputs (build_static.py), no hardware
    python space/deploy.py                  # re-upload the live app code only

Gradio Spaces on free cpu-basic need a PRO plan on the owner account; without PRO the free option is
--mode static. Needs HF_TOKEN in the environment (or in a .env file passed with --env).
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

REPO = "Rik0411/medproqa"
HERE = Path(__file__).resolve().parent
LIVE_HW, SLEEP_SEC = "cpu-upgrade", 900
LIVE_FILES = ["app.py", "engine.py", "render.py", "app_samples.py", "requirements.txt", "README.md"]

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["live", "static"])
ap.add_argument("--env", help="optional .env file with HF_TOKEN")
args = ap.parse_args()
if args.env:
    from dotenv import load_dotenv
    load_dotenv(args.env)
api = HfApi(token=os.environ["HF_TOKEN"])

if args.mode == "static":
    for name in ("index.html", "README.md"):  # README header switches the Space to sdk: static
        api.upload_file(path_or_fileobj=str(HERE / "static" / name), path_in_repo=name, repo_id=REPO,
                        repo_type="space", commit_message=f"Static replay: {name}")
    try:
        api.request_space_hardware(REPO, "cpu-basic")  # static Spaces need no paid hardware
    except Exception as exc:
        print(f"[note] hardware request: {type(exc).__name__}: {str(exc)[:200]}")
else:
    for name in LIVE_FILES:
        api.upload_file(path_or_fileobj=str(HERE / name), path_in_repo=name, repo_id=REPO,
                        repo_type="space", commit_message=f"Live app: {name}")
    if any((HERE / "replay").glob("*.trace.json")):
        api.upload_folder(folder_path=str(HERE / "replay"), path_in_repo="replay", repo_id=REPO, repo_type="space",
                          allow_patterns=["*.trace.json"], commit_message="Live app: recorded sample traces")
    if args.mode == "live":
        if api.file_exists(REPO, "index.html", repo_type="space"):
            api.delete_file("index.html", repo_id=REPO, repo_type="space", commit_message="Back to live app")
        api.request_space_hardware(REPO, LIVE_HW, sleep_time=SLEEP_SEC)
        api.set_space_sleep_time(REPO, SLEEP_SEC)

rt = api.get_space_runtime(REPO)
print(f"{REPO}: stage={rt.stage} hardware={rt.hardware} requested={rt.requested_hardware} sleep_time={rt.sleep_time}")
