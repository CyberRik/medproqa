"""HTML rendering shared by the Gradio app (app.py) and the static fallback page (build_static.py)."""
import html

GITHUB = "https://github.com/CyberRik/medproqa"
MODEL = "https://huggingface.co/Rik0411/medproqa-phi35-lora"
BASE = "https://huggingface.co/microsoft/Phi-3.5-mini-instruct"

CSS = """
.mpq { --mpq-accent:#2563eb; --mpq-ft:#0d9488; --mpq-base:#64748b; --mpq-ok:#16a34a; --mpq-bad:#dc2626;
  --mpq-warn-bg:#fff7ed; --mpq-warn-fg:#9a3412; --mpq-warn-bd:#fdba74;
  --mpq-fg: var(--body-text-color, #0f172a); --mpq-muted: var(--body-text-color-subdued, #64748b);
  --mpq-card: var(--block-background-fill, #ffffff); --mpq-bd: var(--border-color-primary, #e2e8f0);
  --mpq-soft: var(--background-fill-secondary, #f8fafc);
  color: var(--mpq-fg); font-size: 15px; line-height: 1.5; }
.dark .mpq, .mpq.mpq-dark { --mpq-warn-bg:#431407; --mpq-warn-fg:#fed7aa; --mpq-warn-bd:#9a3412; --mpq-accent:#60a5fa;
  --mpq-ft:#2dd4bf; --mpq-base:#94a3b8; --mpq-ok:#4ade80; --mpq-bad:#f87171; }
.mpq * { box-sizing: border-box; }
.mpq h1 { font-size: 1.6rem; margin: 0 0 .25rem; line-height: 1.25; }
.mpq .pitch { color: var(--mpq-muted); margin: 0 0 .75rem; }
.mpq .links { display:flex; flex-wrap:wrap; gap:.5rem; margin:.25rem 0 .75rem; }
.mpq .links a { text-decoration:none; border:1px solid var(--mpq-bd); border-radius:999px; padding:.25rem .75rem;
  color: var(--mpq-fg); background: var(--mpq-card); font-size:.9rem; }
.mpq .links a:hover { border-color: var(--mpq-accent); }
.mpq .chips { display:flex; flex-wrap:wrap; gap:.4rem; margin:.25rem 0 .75rem; }
.mpq .chip { font-size:.8rem; padding:.15rem .55rem; border-radius:6px; background: var(--mpq-soft);
  border:1px solid var(--mpq-bd); color: var(--mpq-muted); }
.mpq .warn { background: var(--mpq-warn-bg); color: var(--mpq-warn-fg); border:1px solid var(--mpq-warn-bd);
  border-radius:10px; padding:.6rem .85rem; font-size:.92rem; }
.mpq .card { border:1px solid var(--mpq-bd); border-radius:14px; background: var(--mpq-card); padding:1rem 1.1rem; }
.mpq .tag { display:inline-block; font-size:.75rem; font-weight:600; letter-spacing:.02em; text-transform:uppercase;
  color: var(--mpq-muted); margin-bottom:.35rem; }
.mpq .q { font-size:1.08rem; font-weight:600; margin:0 0 .75rem; }
.mpq .opt { border:1px solid var(--mpq-bd); border-radius:10px; padding:.55rem .7rem; margin:.4rem 0; background: var(--mpq-soft); }
.mpq .opt.correct { border-color: var(--mpq-ok); box-shadow: inset 3px 0 0 var(--mpq-ok); }
.mpq .opt-top { display:flex; flex-wrap:wrap; align-items:center; gap:.4rem; }
.mpq .opt-text { flex:1 1 12rem; }
.mpq .badge { font-size:.72rem; font-weight:700; padding:.1rem .45rem; border-radius:999px; color:#fff; white-space:nowrap; }
.mpq .b-ft { background: var(--mpq-ft); } .mpq .b-base { background: var(--mpq-base); } .mpq .b-ok { background: var(--mpq-ok); }
.mpq .bars { display:grid; grid-template-columns: 5.2rem 1fr 2.8rem; gap:.15rem .5rem; align-items:center; margin-top:.4rem;
  font-size:.78rem; color: var(--mpq-muted); }
.mpq .bar { height:7px; border-radius:4px; background: var(--mpq-bd); overflow:hidden; }
.mpq .bar > span { display:block; height:100%; border-radius:4px; }
.mpq .bar .f { background: var(--mpq-ft); } .mpq .bar .b { background: var(--mpq-base); }
.mpq .verdicts { display:grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap:.6rem; margin: .9rem 0 .2rem; }
.mpq .verdict { border:1px solid var(--mpq-bd); border-radius:10px; padding:.6rem .75rem; }
.mpq .verdict .who { font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.03em; }
.mpq .verdict.ft .who { color: var(--mpq-ft); } .mpq .verdict.base .who { color: var(--mpq-base); }
.mpq .verdict .ans { font-weight:600; margin:.15rem 0; }
.mpq .verdict .meta { font-size:.8rem; color: var(--mpq-muted); }
.mpq .ok { color: var(--mpq-ok); font-weight:700; } .mpq .bad { color: var(--mpq-bad); font-weight:700; }
.mpq .rat { margin:.45rem 0 0; white-space: pre-wrap; font-size:.92rem; min-height:1.4em; }
.mpq .muted { color: var(--mpq-muted); font-weight:400; font-style:italic; }
.mpq .caret { animation: mpqpulse 1s steps(2) infinite; color: var(--mpq-accent); }
.mpq .replay { display:inline-flex; align-items:center; gap:.4rem; font-size:.8rem; font-weight:600; padding:.2rem .6rem; border-radius:999px; background: var(--mpq-soft); border:1px solid var(--mpq-bd); color: var(--mpq-muted); }
.mpq .foot { font-size:.78rem; color: var(--mpq-muted); margin-top:.6rem; }
.mpq .status { display:inline-flex; align-items:center; gap:.45rem; font-size:.88rem; padding:.3rem .7rem; border-radius:999px;
  border:1px solid var(--mpq-bd); background: var(--mpq-card); }
.mpq .dot { width:.6rem; height:.6rem; border-radius:50%; background:#f59e0b; }
.mpq .dot.ready { background: var(--mpq-ok); } .mpq .dot.err { background: var(--mpq-bad); }
.mpq .dot.busy { animation: mpqpulse 1.2s ease-in-out infinite; }
@keyframes mpqpulse { 50% { opacity:.3; } }
@media (max-width: 520px) { .mpq h1 { font-size:1.3rem; } .mpq .card { padding:.8rem; } .mpq .bars { grid-template-columns: 4.6rem 1fr 2.6rem; } }
"""

DISCLAIMER = ("<b>Research demo, not medical advice.</b> A small fine-tuned language model that can be confidently wrong. "
              "Never use it for diagnosis or treatment decisions; ask a qualified clinician.")


def e(s):
    return html.escape(str(s))


def header_html():
    return f"""<div class="mpq">
<h1>MedProQA: a Phi-3.5 Mini LoRA for clinical multiple-choice questions</h1>
<p class="pitch">Parameter-efficient fine-tune (LoRA) of a 3.8B model that reads a clinical MCQ and picks an answer,
compared side by side with the untuned base model. Runs on CPU with a 4-bit llama.cpp build.</p>
<div class="links"><a href="{GITHUB}" target="_blank">GitHub: CyberRik/medproqa</a>
<a href="{MODEL}" target="_blank">Model: Rik0411/medproqa-phi35-lora</a>
<a href="{BASE}" target="_blank">Base: microsoft/Phi-3.5-mini-instruct</a></div>
<div class="chips"><span class="chip">LoRA r=16, alpha=32 on qkv_proj + o_proj</span>
<span class="chip">64k training MCQs, 4-bit NF4 base</span><span class="chip">checkpoint-6500 (~1.8 epochs)</span>
<span class="chip">Goedel Machines x IITM Clinical LLM Challenge</span></div>
<div class="warn">{DISCLAIMER}</div></div>"""


def status_html(state, text):
    cls = {"ready": "ready", "error": "err"}.get(state, "busy")
    return f'<div class="mpq"><span class="status"><span class="dot {cls}"></span>{e(text)}</span></div>'


def _pct(p):
    return f"{100 * p:.0f}%"


MODELS = (("ft", "Fine-tuned (LoRA)"), ("base", "Base Phi-3.5-mini"))


def card_html(r, tag=None, streaming=(), reveal=True, note=None):
    """r: {question, options{A..}, correct?, ft:{pred, probs, answer_t, rationale, total_t}?, base:{...}?}.
    streaming: model keys whose reasoning is still being generated. reveal: show bars and the correct answer."""
    opts, correct = r["options"], r.get("correct") if reveal else None
    rows = []
    for k, v in opts.items():
        badges, bars = [], ""
        for key, cls, label in (("ft", "b-ft", "Fine-tuned"), ("base", "b-base", "Base")):
            m = r.get(key)
            if m and m.get("pred") == k:
                badges.append(f'<span class="badge {cls}">{label}</span>')
            if m and reveal and m.get("probs"):
                p = m["probs"].get(k, 0.0)
                bars += (f'<span>{label}</span><div class="bar"><span class="{key[0]}" style="width:{100*p:.1f}%"></span></div>'
                         f'<span>{_pct(p)}</span>')
        if correct == k:
            badges.append('<span class="badge b-ok">&#10003; Correct</span>')
        rows.append(f'<div class="opt{" correct" if correct == k else ""}"><div class="opt-top"><b>({e(k)})</b>'
                    f'<span class="opt-text">{e(v)}</span>{"".join(badges)}</div>'
                    f'{f"<div class=bars>{bars}</div>" if bars else ""}</div>')
    panels = ""
    for key, who in MODELS:
        m = r.get(key)
        if not m:
            continue
        live = key in streaming
        mark = ""
        if correct and m.get("pred"):
            mark = ' <span class="ok">&#10003; correct</span>' if m["pred"] == correct else ' <span class="bad">&#10007; wrong</span>'
        ans = (f'({e(m["pred"])}) {e(opts[m["pred"]])}{mark}' if m.get("pred") else '<span class="muted">thinking...</span>')
        meta = ""
        if m.get("pred") and m.get("probs"):
            meta = f'{_pct(m["probs"][m["pred"]])} confidence &middot; answer in {m.get("answer_t", 0):.1f} s'
            if m.get("total_t") and not live:
                meta += f' &middot; reasoning done at {m["total_t"]:.0f} s'
        txt = m.get("rationale") or ""
        panels += (f'<div class="verdict {key}"><div class="who">{who}</div><div class="ans">{ans}</div>'
                   f'<div class="meta">{meta}</div>'
                   f'<p class="rat">{e(txt)}{"<span class=caret>&#9611;</span>" if live else ""}</p></div>')
    foot = note or ("Answer = the option letter with the highest next-token probability after the training prompt. "
                    "Reasoning = each model explaining its own pick in chat mode afterwards (the LoRA was trained on "
                    "answer letters only, so the text is illustrative).")
    return (f'<div class="mpq"><div class="card">{f"<div class=tag>{e(tag)}</div>" if tag else ""}'
            f'<p class="q">{e(r["question"])}</p>{"".join(rows)}'
            f'{f"<div class=verdicts>{panels}</div>" if panels else ""}<div class="foot">{foot}</div></div></div>')
