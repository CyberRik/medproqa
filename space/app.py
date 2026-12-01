"""MedProQA demo: Phi-3.5-mini-instruct + LoRA for clinical multiple-choice questions (CPU, llama.cpp).

Sample questions show recorded real runs instantly (replay/<id>.trace.json, made by record_replay.py from this
Space). Custom questions run live and stream. DEMO_MODE=replay skips loading the model (samples only).
"""
import json
import os
import threading
import time
from pathlib import Path

import gradio as gr

from app_samples import SAMPLES
from render import CSS, card_html, header_html, status_html

HERE = Path(__file__).resolve().parent
DEMO_MODE = os.environ.get("DEMO_MODE", "live").strip().lower()
BASE_REPO, BASE_FILE = "bartowski/Phi-3.5-mini-instruct-GGUF", "Phi-3.5-mini-instruct-Q4_K_M.gguf"
LORA_REPO, LORA_FILE = "Rik0411/medproqa-phi35-lora", "medproqa-phi35-lora-f16.gguf"
GITHUB = "https://github.com/CyberRik/medproqa"

TRACES = {}
for f in sorted((HERE / "replay").glob("*.trace.json")):
    t = json.loads(f.read_text(encoding="utf-8"))
    TRACES[t["id"]] = t
BY_LABEL = {f'{s["name"]}: {s["question"]}': s for s in SAMPLES}

STATE = {"engine": None, "state": "loading", "text": "Live model warming up (loading 4-bit weights into RAM)... samples below are instant."}
LOCK = threading.Lock()


def _load():
    try:
        from huggingface_hub import hf_hub_download  # files are baked into the image via preload_from_hub

        from engine import Engine
        t = time.time()
        eng = Engine(hf_hub_download(BASE_REPO, BASE_FILE), hf_hub_download(LORA_REPO, LORA_FILE),
                     n_threads=int(os.environ.get("N_THREADS", "0")) or None)
        print(f"weights loaded in {time.time() - t:.0f} s", flush=True)
        s = SAMPLES[0]
        for which in ("ft", "base"):
            t1 = time.time()
            for kind, _ in eng.run(s["question"], s["options"], which):
                if kind == "answer":
                    break
            print(f"warm-up {which}: {time.time() - t1:.1f} s", flush=True)
        STATE.update(engine=eng, state="ready",
                     text=f"Live model ready on CPU (loaded in {time.time() - t:.0f} s). Answers take ~2 s; reasoning streams in ~15-20 s per model.")
        print(STATE["text"], flush=True)
    except Exception as exc:  # keep the recorded samples usable
        STATE.update(state="error", text=f"Live model failed to load ({type(exc).__name__}). Recorded samples still work.")
        print("load error:", repr(exc), flush=True)


if DEMO_MODE == "live":
    threading.Thread(target=_load, daemon=True).start()
else:
    STATE.update(state="error", text="Live inference is switched off. Recorded samples only.")


def _recorded_note(tr):
    return (f'<span class="replay">&#9654; Recorded run · {tr.get("hardware", "HF Space CPU")} · '
            f'{tr.get("recorded_at", "")[:10]}</span> Real output of this demo, shown instantly. '
            'Edit the question below and press <b>Run live</b> to generate a new one.')


def sample_card(s):
    tr = TRACES.get(s["id"])
    if tr:
        return card_html(tr, tag=s["name"], note=_recorded_note(tr))
    return card_html({"question": s["question"], "options": s["options"], "correct": s["correct"]},
                     tag=s["name"], note="Not recorded yet: press Run live below.")


def pick_sample(label):
    s = BY_LABEL[label]
    o = s["options"]
    return sample_card(s), s["question"], o["A"], o["B"], o["C"], o["D"], s["correct"]


def _options(a, b, c, d):
    return {k: v.strip() for k, v in zip("ABCD", [a, b, c, d]) if v and v.strip()}


def _check(question, options):
    eng = STATE["engine"]
    if eng is None:
        raise gr.Error(STATE["text"] if STATE["state"] != "loading"
                       else "The live model is still warming up; try again shortly. Recorded samples are instant.")
    if not question or not question.strip() or len(options) < 2:
        raise gr.Error("Enter a question and at least two options.")
    if list(options) != list("ABCD")[:len(options)]:
        raise gr.Error("Fill the options in order, starting from A.")
    return eng


def run_live(question, a, b, c, d, correct):
    options = _options(a, b, c, d)
    eng = _check(question, options)
    r = {"question": question.strip(), "options": options, "correct": correct if correct in options else None,
         "ft": {}, "base": {}}
    note = "Live run on this Space's CPU."
    with LOCK:
        for which in ("ft", "base"):
            m, last = r[which], 0.0
            for kind, val in eng.run(r["question"], options, which):
                if kind == "answer":
                    m.update(pred=val["pred"], probs=val["probs"], answer_t=val["t"], rationale="")
                elif kind == "chunk":
                    m["rationale"] += val[1]
                else:
                    m["total_t"] = val
                if kind != "chunk" or time.time() - last > 0.2:
                    last = time.time()
                    yield card_html(r, tag="Live result", streaming=(which,) if kind != "done" else (),
                                    reveal=False, note=note)
    yield card_html(r, tag="Live result", note=note)


def record(question, a, b, c, d, correct):
    """API-only: timed traces for both models (record_replay.py stores them as replay/<id>.trace.json)."""
    options = _options(a, b, c, d)
    eng = _check(question, options)
    with LOCK:
        out = {"question": question.strip(), "options": options, "correct": correct or None}
        for which in ("ft", "base"):
            out[which] = eng.trace(out["question"], options, which)
            print(f"record {which}: {out[which]['pred']} in {out[which]['total_t']} s", flush=True)
    return out


def tick():
    done = STATE["state"] != "loading"
    return status_html(STATE["state"], STATE["text"]), gr.Timer(active=not done)


first = next(iter(BY_LABEL))
with gr.Blocks(title="MedProQA · clinical MCQ LoRA demo", theme=gr.themes.Soft(primary_hue="blue"), css=CSS) as demo:
    gr.HTML(header_html())
    status = gr.HTML(status_html(STATE["state"], STATE["text"]))
    timer = gr.Timer(2.0)
    sample = gr.Dropdown(list(BY_LABEL), value=first, label=f"Sample questions ({len(SAMPLES)} recorded real runs, instant)")
    card = gr.HTML(sample_card(SAMPLES[0]))
    with gr.Accordion("Ask your own question (runs live on CPU)", open=False):
        question = gr.Textbox(label="Question", lines=2, value=SAMPLES[0]["question"])
        with gr.Row():
            oa = gr.Textbox(label="Option A", value=SAMPLES[0]["options"]["A"], min_width=200)
            ob = gr.Textbox(label="Option B", value=SAMPLES[0]["options"]["B"], min_width=200)
        with gr.Row():
            oc = gr.Textbox(label="Option C", value=SAMPLES[0]["options"]["C"], min_width=200)
            od = gr.Textbox(label="Option D", value=SAMPLES[0]["options"]["D"], min_width=200)
        with gr.Row():
            correct = gr.Dropdown(["", "A", "B", "C", "D"], value=SAMPLES[0]["correct"],
                                  label="Correct answer (optional, for marking)", min_width=200)
            run = gr.Button("Run live", variant="primary", min_width=200)
    gr.Markdown(
        "**How it works.** The question is formatted exactly like the training data "
        "(`Question: ... Choices: (A) ... Answer:`); each model's next-token probabilities for the option letters "
        "give its answer in one forward pass. Each model then explains its own pick in chat mode. "
        "Base: Phi-3.5-mini-instruct Q4_K_M GGUF; fine-tuned: the same plus the LoRA, via llama.cpp on CPU. "
        f"Sample questions are hand-written, not from the challenge dataset. [Source]({GITHUB}/tree/main/space)")

    timer.tick(tick, None, [status, timer], concurrency_limit=None, show_progress="hidden", api_name=False)
    demo.load(tick, None, [status, timer], concurrency_limit=None, show_progress="hidden", api_name=False)
    inputs = [question, oa, ob, oc, od, correct]
    sample.change(pick_sample, sample, [card, *inputs], concurrency_limit=None, api_name=False)
    run.click(run_live, inputs, card, api_name="answer", concurrency_limit=1)
    rec_btn = gr.Button(visible=False)
    rec_out = gr.JSON(visible=False)
    rec_btn.click(record, inputs, rec_out, api_name="record", concurrency_limit=1)

demo.queue(max_size=16).launch()
