"""Record real timed runs of the live Space for every sample question: replay/<id>.trace.json.

    python space/record_replay.py            # Space must be in live mode and RUNNING
    python space/record_replay.py --force    # re-record questions that already have a trace

Each trace holds, per model (fine-tuned and base), the chosen option, option probabilities, and the streamed
reasoning as [seconds_since_start, text] chunks timed on the Space. The live app shows these instantly and
the static page (build_static.py) replays them at the recorded speed.
"""
import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

from gradio_client import Client

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from app_samples import SAMPLES  # noqa: E402

HW_LABEL = {"cpu-basic": "HF Space cpu-basic (2 vCPU)", "cpu-upgrade": "HF Space cpu-upgrade (8 vCPU)"}

ap = argparse.ArgumentParser()
ap.add_argument("--space", default="Rik0411/medproqa")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

hw = "cpu-upgrade"
if os.environ.get("HF_TOKEN"):
    from huggingface_hub import HfApi
    hw = HfApi(token=os.environ["HF_TOKEN"]).get_space_runtime(args.space).hardware or hw
client = Client(args.space, verbose=False)
outdir = HERE / "replay"
outdir.mkdir(exist_ok=True)
for s in SAMPLES:
    path = outdir / f'{s["id"]}.trace.json'
    if path.exists() and not args.force:
        continue
    o = s["options"]
    t = time.time()
    r = client.predict(s["question"], o["A"], o["B"], o["C"], o["D"], s["correct"], api_name="/record")
    r.update(id=s["id"], name=s["name"], hardware=HW_LABEL.get(hw, hw), space=args.space,
             recorded_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    path.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f'{s["id"]}: ft={r["ft"]["pred"]} base={r["base"]["pred"]} correct={s["correct"]} '
          f'(ft {r["ft"]["total_t"]}s, base {r["base"]["total_t"]}s, wall {time.time() - t:.0f}s)', flush=True)
print("done")
