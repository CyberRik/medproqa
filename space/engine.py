"""CPU inference for the MedProQA demo: Phi-3.5-mini-instruct (Q4_K_M GGUF) with and without the LoRA."""
import math
import os
import time

# llama.cpp's CPU wheel uses OpenMP. On a Space the container sees all host cores (64) but gets a CPU quota of a
# few vCPUs; spinning OpenMP workers then burn the quota and a forward pass takes minutes instead of seconds.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

from llama_cpp import Llama  # noqa: E402

LETTERS = ["A", "B", "C", "D"]
# The training tokenizer (checkpoint tokenizer_config.json) has add_bos_token=false.
ADD_BOS = os.environ.get("ADD_BOS", "0") == "1"
MAX_RATIONALE_TOKENS = 150


def build_prompt(question, options):
    """Training-time prompt format (medical-llm.ipynb): the model learned to write the option letter after 'Answer: '."""
    lines = [f"({k}) {v}" for k, v in options.items()]
    return f"Question: {question.strip()}\nChoices:\n" + "\n".join(lines) + "\nAnswer:"


def rationale_messages(question, options, letter):
    opts = "\n".join(f"({k}) {v}" for k, v in options.items())
    return [{"role": "user", "content": (
        f"{question.strip()}\n{opts}\n\nYou chose ({letter}) {options[letter]}. "
        "In two short sentences, explain the clinical reasoning behind this choice.")}]


def cpu_quota():
    """vCPUs actually granted to the container. os.cpu_count() reports the host's cores on HF Spaces, and
    running llama.cpp with that many threads on a 2-8 vCPU quota makes it many times slower."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 2)


class Engine:
    def __init__(self, base_path, lora_path, n_threads=None, n_ctx=1024):
        n_threads = n_threads or cpu_quota()
        import llama_cpp
        print("llama.cpp system info:", llama_cpp.llama_print_system_info().decode(errors="replace"), flush=True)
        print(f"llama.cpp threads: {n_threads} (os.cpu_count()={os.cpu_count()})", flush=True)
        # use_mmap=False reads the weights into RAM at load time instead of page-faulting on the first request.
        kw = dict(n_ctx=n_ctx, logits_all=True, n_threads=n_threads, n_batch=256, use_mmap=False,
                  verbose=False, seed=1234)
        t = time.time()
        self.models = {"ft": Llama(model_path=base_path, lora_path=lora_path, **kw)}
        print(f"fine-tuned model loaded in {time.time() - t:.0f} s", flush=True)
        self.models["base"] = Llama(model_path=base_path, **kw)
        print(f"base model loaded in {time.time() - t:.0f} s", flush=True)
        ft = self.models["ft"]
        self.letter_ids = {L: ft.tokenize((" " + L).encode(), add_bos=False, special=False)[-1] for L in LETTERS}

    def _letter_probs(self, llm, prompt, letters):
        llm.reset()
        llm.eval(llm.tokenize(prompt.encode(), add_bos=ADD_BOS, special=False))
        logits = llm.scores[llm.n_tokens - 1]
        sel = [float(logits[self.letter_ids[L]]) for L in letters]
        m = max(sel)
        ex = [math.exp(s - m) for s in sel]
        z = sum(ex)
        return {L: x / z for L, x in zip(letters, ex)}

    def run(self, question, options, which):
        """One model, one question. Yields events as they happen:
        ("answer", {pred, probs, t}) once, then ("chunk", (t, text)) per streamed piece, then ("done", t).
        t is seconds since the start of this run."""
        llm = self.models[which]
        t0 = time.time()
        probs = self._letter_probs(llm, build_prompt(question, options), list(options))
        pred = max(probs, key=probs.get)
        yield "answer", {"pred": pred, "probs": probs, "t": round(time.time() - t0, 3)}
        for chunk in llm.create_chat_completion(messages=rationale_messages(question, options, pred),
                                                max_tokens=MAX_RATIONALE_TOKENS, temperature=0.0, stream=True,
                                                stop=["\n\n"]):  # one paragraph; the LoRA tends to run on into a new MCQ
            piece = chunk["choices"][0]["delta"].get("content") or ""
            if piece:
                yield "chunk", (round(time.time() - t0, 3), piece)
        yield "done", round(time.time() - t0, 3)

    def trace(self, question, options, which):
        """Full timed trace of run() for one model (what the replay files store)."""
        out = {"chunks": []}
        for kind, val in self.run(question, options, which):
            if kind == "answer":
                out.update(pred=val["pred"], probs=val["probs"], answer_t=val["t"])
            elif kind == "chunk":
                out["chunks"].append(list(val))
            else:
                out["total_t"] = val
        out["rationale"] = "".join(c[1] for c in out["chunks"]).strip()
        return out
