"""Build static/index.html: the free, no-model fallback. It replays the recorded real runs
(replay/<id>.trace.json) at their recorded speed, side by side, in the same look as the Gradio app.

    python space/build_static.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render import CSS, DISCLAIMER, GITHUB, header_html  # noqa: E402
from app_samples import SAMPLES  # noqa: E402

traces = []
for s in SAMPLES:  # keep the app's sample order
    f = HERE / "replay" / f'{s["id"]}.trace.json'
    if f.exists():
        t = json.loads(f.read_text(encoding="utf-8"))
        traces.append({k: t[k] for k in ("id", "name", "question", "options", "correct", "ft", "base", "hardware", "recorded_at")})
if not traces:
    sys.exit("no replay/*.trace.json yet: run record_replay.py against the live Space first")

hardware = traces[0]["hardware"]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
y, m = traces[0]["recorded_at"][:7].split("-")
when = f"{months[int(m) - 1]} {y}"
data = json.dumps(traces, ensure_ascii=False).replace("</", "<\\/")

page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MedProQA demo (recorded runs)</title>
<meta name="description" content="Phi-3.5 Mini LoRA for clinical multiple-choice questions: recorded runs of the fine-tuned and base models, replayed at real speed.">
<style>
:root { --body-text-color:#0f172a; --body-text-color-subdued:#64748b; --block-background-fill:#ffffff;
  --border-color-primary:#e2e8f0; --background-fill-secondary:#f8fafc; --page:#f1f5f9; color-scheme: light; }
@media (prefers-color-scheme: dark) { :root { --body-text-color:#e2e8f0; --body-text-color-subdued:#94a3b8;
  --block-background-fill:#111827; --border-color-primary:#334155; --background-fill-secondary:#1e293b; --page:#0b1120; color-scheme: dark; } }
html, body { margin:0; background:var(--page); font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 900px; margin: 0 auto; padding: 0 16px 48px; }
.topbar { position: sticky; top: 0; z-index: 5; background: var(--page); padding: 10px 0 8px; }
.controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin: 14px 0 10px; }
.controls select { flex: 1 1 260px; min-width: 0; font: inherit; font-size: .92rem; padding: .5rem .6rem; border-radius: 10px;
  border:1px solid var(--border-color-primary); background: var(--block-background-fill); color: var(--body-text-color); }
.btn { font: inherit; font-size:.92rem; font-weight:600; padding:.5rem 1rem; border-radius:10px; cursor:pointer;
  border:1px solid #2563eb; background:#2563eb; color:#fff; }
.btn.ghost { background: var(--block-background-fill); color: var(--body-text-color); border-color: var(--border-color-primary); }
.btn:disabled { opacity:.55; cursor: default; }
.custom { margin-top: 16px; }
.custom fieldset { min-width:0; border:1px solid var(--border-color-primary); border-radius: 14px; padding: .8rem 1rem; margin:0;
  background: var(--block-background-fill); }
.custom legend { font-weight:600; padding: 0 .3rem; color: var(--body-text-color); }
.custom input, .custom textarea { width:100%; box-sizing:border-box; font: inherit; font-size:.9rem; padding:.45rem .6rem; margin:.25rem 0;
  border-radius:8px; border:1px solid var(--border-color-primary); background: var(--background-fill-secondary); color: var(--body-text-color-subdued); }
.custom .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0 .6rem; }
.custom a, .mpq a { color: #2563eb; }
.mpq .opt .bars, .mpq .opt .badge { transition: opacity .35s ease; }
.mpq .hide { opacity: 0; }
.mpq .gone { display: none !important; }
""" + CSS + """
</style></head>
<body><main>
<div class="topbar mpq"><span class="replay" id="honest">&#9654; Replaying a recorded run &middot; """ + hardware + " &middot; " + when + """ &middot; not live</span></div>
""" + header_html() + """
<div class="controls">
  <select id="pick" aria-label="Sample question"></select>
  <button class="btn" id="run">&#9654; Run</button>
  <button class="btn ghost" id="shuffle" title="Random question">Shuffle</button>
</div>
<div id="card"></div>
<div class="custom mpq">
  <fieldset disabled>
    <legend>Ask your own question</legend>
    <p class="foot" style="margin-top:0">Live inference is off in this offline version of the demo. To run the model on your own
    questions, use the code and model on <a href="""" + GITHUB + """" target="_blank">GitHub</a>
    (<a href="https://huggingface.co/Rik0411/medproqa-phi35-lora" target="_blank">model card</a> has a usage snippet).</p>
    <textarea rows="2" placeholder="Question"></textarea>
    <div class="grid"><input placeholder="Option A"><input placeholder="Option B"><input placeholder="Option C"><input placeholder="Option D"></div>
    <button class="btn" type="button">Run live</button>
  </fieldset>
</div>
<div class="mpq"><p class="foot">How it works: each question is formatted like the training data (<code>Question: ... Choices: (A) ... Answer:</code>);
each model's answer is the option letter with the highest next-token probability, then the model explains its own pick in chat mode.
Base: Phi-3.5-mini-instruct Q4_K_M GGUF; fine-tuned: the same plus the LoRA, via llama.cpp on CPU. Every run on this page was
recorded from the live demo with real timings and is replayed at that speed. Sample questions are hand-written, not from the
challenge dataset. Source: <a href=\"""" + GITHUB + """/tree/main/space" target="_blank">space/</a>.</p></div>
</main>
<script>
const DATA = """ + data + """;
const MODELS = [["ft", "Fine-tuned (LoRA)", "Fine-tuned", "b-ft", "f"], ["base", "Base Phi-3.5-mini", "Base", "b-base", "b"]];
if (window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches) {
  document.querySelectorAll(".mpq").forEach(x => x.classList.add("mpq-dark"));
}
const $ = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const pct = p => Math.round(100 * p) + "%";
let runId = 0;

function build(t) {
  const root = $("div", "mpq" + (document.querySelector(".mpq-dark") ? " mpq-dark" : ""));
  const card = $("div", "card"); root.appendChild(card);
  card.appendChild($("div", "tag", t.name));
  card.appendChild($("p", "q", t.question));
  const ui = { opts: {}, panels: {} };
  for (const k of Object.keys(t.options)) {
    const opt = $("div", "opt"); const top = $("div", "opt-top");
    top.appendChild($("b", null, "(" + k + ")")); top.appendChild($("span", "opt-text", t.options[k]));
    const badges = {};
    for (const [key, , short, bcls] of MODELS) { const b = $("span", "badge " + bcls + " hide gone", short); top.appendChild(b); badges[key] = b; }
    const ok = $("span", "badge b-ok hide gone", "\\u2713 Correct"); top.appendChild(ok);
    opt.appendChild(top);
    const bars = $("div", "bars hide gone");
    for (const [key, , short, , bc] of MODELS) {
      const p = t[key].probs[k] || 0;
      bars.appendChild($("span", null, short));
      const bar = $("div", "bar"); const fill = $("span", bc); fill.style.width = (100 * p).toFixed(1) + "%"; bar.appendChild(fill);
      bars.appendChild(bar); bars.appendChild($("span", null, pct(p)));
    }
    opt.appendChild(bars); card.appendChild(opt);
    ui.opts[k] = { opt, badges, ok, bars };
  }
  const v = $("div", "verdicts"); card.appendChild(v);
  for (const [key, who] of MODELS) {
    const p = $("div", "verdict " + key); p.appendChild($("div", "who", who));
    const ans = $("div", "ans"); const meta = $("div", "meta"); const rat = $("p", "rat");
    p.appendChild(ans); p.appendChild(meta); p.appendChild(rat); v.appendChild(p);
    ui.panels[key] = { ans, meta, rat };
  }
  ui.foot = $("div", "foot"); card.appendChild(ui.foot);
  return { root, ui };
}

function setAnswer(t, ui, key, done) {
  const m = t[key], P = ui.panels[key];
  P.ans.textContent = "(" + m.pred + ") " + t.options[m.pred];
  if (done && t.correct) {
    const s = $("span", m.pred === t.correct ? "ok" : "bad", m.pred === t.correct ? " \\u2713 correct" : " \\u2717 wrong");
    P.ans.appendChild(document.createTextNode(" ")); P.ans.appendChild(s);
  }
  P.meta.textContent = pct(m.probs[m.pred]) + " confidence \\u00b7 answer in " + m.answer_t.toFixed(1) + " s" +
    (done ? " \\u00b7 reasoning done at " + Math.round(m.total_t) + " s" : "");
}

function reveal(t, ui) {
  for (const k of Object.keys(t.options)) {
    const o = ui.opts[k];
    for (const [key] of MODELS) if (t[key].pred === k) o.badges[key].classList.remove("gone");
    if (t.correct === k) { o.ok.classList.remove("gone"); o.opt.classList.add("correct"); }
    o.bars.classList.remove("gone");
    {
      o.bars.classList.remove("hide"); o.ok.classList.remove("hide");
      for (const [key] of MODELS) o.badges[key].classList.remove("hide");
    }
  }
  for (const [key] of MODELS) setAnswer(t, ui, key, true);
  ui.foot.textContent = "Replayed at recorded speed from a real run (" + t.hardware + ", " + t.recorded_at.slice(0, 10) +
    "). The reasoning is each model explaining its own pick afterwards; the LoRA was trained on answer letters only, so treat it as illustrative.";
}

function play(i) {
  const id = ++runId, t = DATA[i];
  const { root, ui } = build(t);
  const host = document.getElementById("card"); host.replaceChildren(root);
  const btn = document.getElementById("run"); btn.disabled = true; btn.textContent = "Replaying\\u2026";
  ui.foot.textContent = "Replaying the recorded run at its real speed\\u2026";
  const t0 = performance.now();
  const state = {};
  for (const [key] of MODELS) {
    state[key] = { i: 0, answered: false, text: "" };
    ui.panels[key].ans.appendChild($("span", "muted", "thinking\\u2026"));
  }
  const caret = () => $("span", "caret", "\\u2589");
  function frame() {
    if (id !== runId) return;
    const el = (performance.now() - t0) / 1000;
    let finished = 0;
    for (const [key] of MODELS) {
      const m = t[key], s = state[key], P = ui.panels[key];
      if (!s.answered && el >= m.answer_t) { s.answered = true; setAnswer(t, ui, key, false); }
      let grew = false;
      while (s.i < m.chunks.length && m.chunks[s.i][0] <= el) { s.text += m.chunks[s.i][1]; s.i++; grew = true; }
      const over = el >= m.total_t;
      if (grew || over || !P.rat.firstChild) {
        P.rat.textContent = s.text.replace(/^\\s+/, "");
        if (s.answered && !over) P.rat.appendChild(caret());
      }
      if (over) finished++;
    }
    if (finished === MODELS.length) { reveal(t, ui); btn.disabled = false; btn.textContent = "\\u21bb Replay"; return; }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

const pick = document.getElementById("pick");
DATA.forEach((t, i) => { const o = document.createElement("option"); o.value = i; o.textContent = t.name + ": " + t.question; pick.appendChild(o); });
pick.addEventListener("change", () => play(+pick.value));
document.getElementById("run").addEventListener("click", () => play(+pick.value));
document.getElementById("shuffle").addEventListener("click", () => {
  let j = Math.floor(Math.random() * DATA.length); if (DATA.length > 1 && j === +pick.value) j = (j + 1) % DATA.length;
  pick.value = j; play(j);
});
play(0);
</script>
</body></html>
"""
out = HERE / "static" / "index.html"
out.parent.mkdir(exist_ok=True)
out.write_text(page, encoding="utf-8")
print(f"wrote {out} ({len(page)} bytes, {len(traces)} recorded questions)")
