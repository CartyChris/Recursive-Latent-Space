#!/usr/bin/env python3
"""Runs a large looped model on your own computer and reads its real hidden state after every loop.

Most people start it with ./start, which sets everything up and checks it first. By hand:

  pip install torch transformers
  python engine/latent_engine.py --model dory1        or dory2, or a folder, or a Hugging Face name

Ouro-style models need --trust-remote-code, which runs Python that comes with the download: use it only if you
trust the publisher. Dory needs no such code.
"""
import argparse, json, math, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
LOOP_KEYS = ("n_recurrent_loops", "total_ut_steps")
MODELS = {"dory1": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "dory2": "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"}


class Hooked:
    """Any Transformers model that runs one block of layers several times: Dory 1.0, or Ouro. States come from hooks."""
    conditioned = False  # its loops aren't told how many loops there will be, so a longer run passes through a shorter one

    def __init__(s, model):
        s.m = model.eval(); cfg = model.config; s.device = model.device
        s.key = next((k for k in LOOP_KEYS if hasattr(cfg, k)), None)
        if not s.key: raise ValueError("This model has no loop setting that the engine knows (" + ", ".join(LOOP_KEYS) + ").")
        layers, part = model.model.layers, hasattr(cfg, "n_recurrent_layers"); s.grab, s.states = False, []
        layers[cfg.n_input_layers + cfg.n_recurrent_layers - 1 if part else len(layers) - 1].register_forward_hook(s._after)
        layers[cfg.n_input_layers if part else 0].register_forward_pre_hook(s._before, with_kwargs=True)

    def _before(s, _m, args, kwargs):
        if s.grab and not s.states: s.states.append((args[0] if args else kwargs["hidden_states"])[0].detach().float().cpu())
    def _after(s, _m, _a, out):
        if s.grab: s.states.append((out[0] if isinstance(out, tuple) else out)[0].detach().float().cpu())

    def _at(s, loops, f):
        old = getattr(s.m.config, s.key)
        try: setattr(s.m.config, s.key, loops); return f()
        finally: setattr(s.m.config, s.key, old); s.grab = False

    def run(s, ids, loops, want=False, every=False):
        s.grab, s.states = want, []
        out = s._at(loops, lambda: s.m(input_ids=ids[None], use_cache=False).logits[0].float())
        return (out if every else out[-1:]).cpu(), (s.states if want else None), None
    def generate(s, ids, loops, n, stop):
        return s._at(loops, lambda: s.m.generate(input_ids=ids[None], max_new_tokens=n, do_sample=False))[0, len(ids):].tolist()


class Native:
    """Dory 2.0, from dory2.py."""
    conditioned = True
    def __init__(s, net): s.m, s.device = net, net.device
    def run(s, ids, loops, want=False, every=False):
        states, looks = ([], []) if want else (None, None); return s.m(ids, loops, states=states, looks=looks, every=every).cpu(), states, looks
    def generate(s, ids, loops, n, stop): return s.m.generate(ids, loops, n, stop)


def flat3(rows, fit=None):
    """The three directions in which the states in `fit` differ most, from the states themselves, and where all of `rows` lie in them."""
    F = (rows if fit is None else fit).double(); mid = F.mean(0); _, S, V = torch.linalg.svd(F - mid, full_matrices=False); k = min(3, V.shape[0]); P = (rows.double() - mid) @ V[:k].T
    return torch.nn.functional.pad(P, (0, 3 - k)), (S[:3] ** 2 / (S ** 2).sum().clamp_min(1e-30)).tolist()


class Engine:
    def __init__(s, core, tok, name): s.core, s.tok, s.name, s.lock, s.check = core, tok, name, threading.Lock(), None

    def ids(s, prompt, chat=True):
        if chat and getattr(s.tok, "chat_template", None):
            r = s.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"]
        else: r = s.tok(prompt, return_tensors="pt")["input_ids"]
        if r.shape[1] > 1500: raise ValueError("That prompt is too long to read state by state. Keep it under about 1,000 words.")
        return r[0].to(s.core.device)

    def word(s, i): return s.tok.decode([int(i)])

    def _read(s, prompt, loops, chat, window):
        """Real runs at every depth up to `loops`: what the model says at each setting, and the states of the deepest run."""
        loops = max(1, min(4, int(loops))); ids = s.ids(prompt, chat); reads = []
        for k in range(1, loops + 1):
            z, states, looks = s.core.run(ids, k, want=k == loops); reads.append(z[-1].softmax(-1))
        if len(states) != loops + 1: raise RuntimeError(f"Expected {loops + 1} states and read {len(states)}.")
        n = min(max(2, int(window)), len(ids)); X = torch.stack([x[-n:] for x in states]); toks = [s.word(t) for t in ids[-n:].tolist()]; steps = []
        for k, p in enumerate(reads, 1):
            v, i = p.topk(4); a, b = X[k, -1], X[k - 1, -1]
            st = {"loop": k, "top": [{"label": s.word(t), "p": round(q, 5)} for t, q in zip(i.tolist(), v.tolist())], "entropy": float(-(p * p.clamp_min(1e-30).log2()).sum()),
                  "turn": math.degrees(math.acos(max(-1, min(1, float(torch.cosine_similarity(a, b, dim=0)))))), "move": float((a - b).norm() / (b.norm() + 1e-12)),
                  "moves": [round(x, 4) for x in ((X[k] - X[k - 1]).norm(dim=-1) / (X[k - 1].norm(dim=-1) + 1e-12)).tolist()], "changed": k > 1 and int(reads[k - 2].argmax()) != int(p.argmax())}
            if k > 1:
                d = p - reads[k - 2]; up, down = d.topk(3), (-d).topk(3)
                st["gain"] = [{"label": s.word(t), "from": round(float(reads[k - 2][t]), 5), "to": round(float(p[t]), 5)} for t in up.indices.tolist() + down.indices.tolist() if abs(float(d[t])) > .002]
            if looks and looks[k - 1] is not None: st["look"] = [round(x, 4) for x in looks[k - 1][-n:].tolist()]
            steps.append(st)
        return {"format": "rls-trace/1", "model": s.name, "width": X.shape[-1], "tokens": toks, "loops": loops, "prompt": prompt, "conditioned": s.core.conditioned, "steps": steps}, X

    @torch.inference_mode()
    def trace(s, prompt, loops=4, chat=True, window=32):
        with s.lock: t, X = s._read(prompt, loops, chat, window)
        P, share = flat3(X.reshape(-1, X.shape[-1])); P = P / (P.abs().max() + 1e-12); return {**t, "points": P.reshape(*X.shape[:2], 3).tolist(), "share": share}

    @torch.inference_mode()
    def compare(s, a, b, chat=True, window=32):
        """Two runs in one shared space, so that their distance on screen means something."""
        with s.lock: (ta, A), (tb, B) = (s._read(x["prompt"], x.get("loops", 4), chat, window) for x in (a, b))
        P, share = flat3(torch.cat([A.reshape(-1, A.shape[-1]), B.reshape(-1, B.shape[-1])]), torch.cat([A[:, -1], B[:, -1]])); P = P / (P.abs().max() + 1e-12); n = A.shape[0] * A.shape[1]
        gap = [{"loop": k, "gap": float((A[k, -1] - B[k, -1]).norm() / ((A[k, -1].norm() + B[k, -1].norm()) / 2 + 1e-12)), "angle": math.degrees(math.acos(max(-1, min(1, float(torch.cosine_similarity(A[k, -1], B[k, -1], dim=0))))))} for k in range(min(len(A), len(B)))]
        return {"a": {**ta, "points": P[:n].reshape(*A.shape[:2], 3).tolist(), "share": share}, "b": {**tb, "points": P[n:].reshape(*B.shape[:2], 3).tolist(), "share": share}, "gap": gap}

    @torch.inference_mode()
    def answer(s, prompt, loops=2, max_new=256, chat=True):
        loops = max(1, min(4, int(loops))); t0 = time.time()
        stop = {t for t in [getattr(s.tok, "eos_token_id", None)] + [s.tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>", "</s>") if hasattr(s.tok, "convert_tokens_to_ids")] if isinstance(t, int)}
        with s.lock: out = s.core.generate(s.ids(prompt, chat), loops, min(2048, int(max_new)), stop)
        return {"text": s.tok.decode(out, skip_special_tokens=True), "loops": loops, "model": s.name, "tokens": len(out), "seconds": round(time.time() - t0, 1)}


TEXT = "The capital of France is Paris. Water freezes at zero degrees Celsius, and the Earth goes around the Sun once a year."


@torch.inference_mode()
def self_check(e, text=TEXT):
    """Does the loaded model make sense at each depth? Random guessing costs about 17 bits a word piece here; English costs a real model a few."""
    ids, rows, notes = e.ids(text, chat=False), [], []; most = math.log2(e.core.run(ids[:2], 1)[0].shape[-1])
    for k in (1, 2, 3, 4):
        t = time.time(); z, _, _ = e.core.run(ids, k, every=True); bits = float(torch.nn.functional.cross_entropy(z[:-1], ids[1:].cpu()) / math.log(2)); rows.append({"loops": k, "bits": round(bits, 2), "seconds": round(time.time() - t, 2)})
    _, st, _ = e.core.run(ids, 4, want=True); moved = [float((b - a).norm() / (a.norm() + 1e-12)) for a, b in zip(st, st[1:])]
    if any(not math.isfinite(r["bits"]) for r in rows) or not all(map(math.isfinite, moved)): notes.append("Some of the numbers it produced aren't numbers. This usually means the computer's graphics chip can't run this format. Start it again with --device cpu.")
    elif min(r["bits"] for r in rows) > most * .55: notes.append("It loaded, but it can't follow plain English, so something about the model or this engine is wrong. Don't trust its pictures, and send this report back.")
    elif max(moved) < 1e-4: notes.append("The loops don't change its state, so there would be nothing to see. Send this report back.")
    return {"ok": not notes, "notes": notes or [f"It reads plain English well: {min(r['bits'] for r in rows):.1f} bits a word piece, where guessing would be {most:.0f}."], "depths": rows, "moved": [round(x, 3) for x in moved], "model": e.name, "device": str(e.core.device)}


def serve(engine, port):
    JOBS = {"/trace": (engine.trace, ("prompt", "loops", "chat", "window")), "/answer": (engine.answer, ("prompt", "loops", "chat", "max_new")), "/compare": (engine.compare, ("a", "b", "chat", "window"))}
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def _send(self, code, body):
            b = json.dumps(body).encode(); self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def _ok(self):  # only the harness on this computer talks to the engine, never a web page
            return self.headers.get("origin") is None and (self.headers.get("host") or "").split(":")[0] in ("127.0.0.1", "localhost")
        def do_GET(self): self._send(200, {"model": engine.name, "loops": [1, 2, 3, 4], "conditioned": engine.core.conditioned, "check": engine.check}) if self._ok() else self._send(403, {"error": "Not allowed."})
        def do_POST(self):
            if not self._ok(): return self._send(403, {"error": "Not allowed."})
            try:
                b = json.loads(self.rfile.read(min(200000, int(self.headers.get("content-length") or 0))) or b"{}"); job = JOBS.get(self.path)
                if not job: return self._send(404, {"error": "Not here."})
                self._send(200, job[0](**{k: b[k] for k in job[1] if k in b}))
            except Exception as e: self._send(500, {"error": "The model ran out of memory. Close other apps or use a shorter prompt." if "out of memory" in str(e).lower() else str(e)[:300]})
    return ThreadingHTTPServer(("127.0.0.1", port), H)


def build(model, device=None, trust=False):
    """Downloads if needed, then loads. Only data files are fetched: no code from the model page."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = MODELS.get(model, model); dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    if Path(name).is_dir(): folder = name
    else:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(name, ignore_patterns=None if trust else ["*.py", "*.pt", "*.bin", "*.gguf"])
    kind = json.loads((Path(folder) / "config.json").read_text()).get("model_type"); half = torch.bfloat16
    if kind == "dory2":
        # AutoTokenizer would read config.json, whose layer names Transformers refuses for a model it doesn't know.
        import dory2; from transformers import PreTrainedTokenizerFast; tok = PreTrainedTokenizerFast.from_pretrained(folder); core = Native(dory2.load(folder, dev, half))
    else: tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=trust); core = Hooked(AutoModelForCausalLM.from_pretrained(folder, dtype=half, trust_remote_code=trust).to(dev))
    return Engine(core, tok, name if name in MODELS.values() else Path(name).name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="dory1"); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--device"); ap.add_argument("--trust-remote-code", action="store_true"); ap.add_argument("--report"); a = ap.parse_args()
    from doctor import explain
    try:
        print("Getting the model ready. The first time, this downloads about 9 GB.", flush=True); e = build(a.model, a.device, a.trust_remote_code)
        print("Checking that it works...", flush=True); e.check = self_check(e)
    except Exception as x: print("\nIt didn't start. " + explain(x), flush=True); sys.exit(1)
    if a.report: Path(a.report).write_text(json.dumps(e.check, indent=1))
    print(("Ready. " if e.check["ok"] else "Careful. ") + " ".join(e.check["notes"]) + "\nKeep this window open while you use the app.", flush=True); serve(e, a.port).serve_forever()
