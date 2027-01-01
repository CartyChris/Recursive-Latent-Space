#!/usr/bin/env python3
"""Runs a large looped model on your own computer and reads its real hidden state after every loop.

  pip install torch transformers
  python engine/latent_engine.py --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16

Tested with the Transformers "dory" class and random weights. Ouro-style models need --trust-remote-code,
which runs Python that comes with the download: use it only if you trust the publisher.
"""
import argparse, json, math, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

LOOP_KEYS = ("n_recurrent_loops", "total_ut_steps")


class Engine:
    def __init__(self, model, tok, name):
        self.m, self.tok, self.name, self.lock = model.eval(), tok, name, threading.Lock()
        cfg = model.config
        self.key = next((k for k in LOOP_KEYS if hasattr(cfg, k)), None)
        if not self.key:
            raise SystemExit("This model has no loop setting that the engine knows (" + ", ".join(LOOP_KEYS) + ").")
        layers = model.model.layers
        # The last layer inside the loop: its output is the state a loop ends with.
        last = cfg.n_input_layers + cfg.n_recurrent_layers - 1 if hasattr(cfg, "n_recurrent_layers") else len(layers) - 1
        first = cfg.n_input_layers if hasattr(cfg, "n_recurrent_layers") else 0
        self.grab, self.states = False, []
        layers[last].register_forward_hook(self._after)
        layers[first].register_forward_pre_hook(self._before, with_kwargs=True)

    def _before(self, _m, args, kwargs):
        if self.grab and not self.states:
            x = args[0] if args else kwargs["hidden_states"]
            self.states.append(x[0].detach().float().cpu())

    def _after(self, _m, _a, out):
        if self.grab:
            self.states.append((out[0] if isinstance(out, tuple) else out)[0].detach().float().cpu())

    def _ids(self, prompt, chat):
        if chat and getattr(self.tok, "chat_template", None):
            r = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
            return r["input_ids"].to(self.m.device)
        return self.tok(prompt, return_tensors="pt")["input_ids"].to(self.m.device)

    @torch.inference_mode()
    def trace(self, prompt, loops=4, chat=True, window=32):
        loops = max(1, min(4, int(loops)))
        with self.lock:
            ids = self._ids(prompt, chat)
            old, reads = getattr(self.m.config, self.key), []
            try:
                for k in range(1, loops + 1):  # a real run at every depth: what the model says if it stops there
                    setattr(self.m.config, self.key, k)
                    self.grab, self.states = k == loops, []
                    reads.append(self.m(input_ids=ids, use_cache=False).logits[0, -1].float().cpu())
                    self.grab = False
                states = self.states
            finally:
                self.grab = False
                setattr(self.m.config, self.key, old)
        if len(states) != loops + 1:
            raise RuntimeError(f"Expected {loops + 1} states and read {len(states)}.")
        n = min(window, ids.shape[1])
        toks = [self.tok.decode([t]) for t in ids[0, -n:].tolist()]
        X = torch.stack([s[-n:] for s in states])                    # loops+1, tokens, width
        flat = X.reshape(-1, X.shape[-1]); flat = flat - flat.mean(0)
        _, S, V = torch.linalg.svd(flat.double(), full_matrices=False)
        P = flat.double() @ V[:3].T
        if P.shape[1] < 3: P = torch.nn.functional.pad(P, (0, 3 - P.shape[1]))
        P = P / (P.abs().max() + 1e-12)
        per = []
        for k, z in enumerate(reads, 1):
            p = z.softmax(-1); v, i = p.topk(4); a, b = X[k, -1], X[k - 1, -1]
            per.append({"loop": k, "top": [{"label": self.tok.decode([t]), "p": round(q, 5)} for t, q in zip(i.tolist(), v.tolist())],
                        "entropy": float(-(p * p.clamp_min(1e-30).log2()).sum()),
                        "turn": math.degrees(math.acos(max(-1, min(1, float(torch.cosine_similarity(a, b, dim=0)))))),
                        "move": float((a - b).norm() / (b.norm() + 1e-12)),
                        "changed": k > 1 and int(reads[k - 2].argmax()) != int(z.argmax())})
        return {"format": "rls-trace/1", "model": self.name, "width": X.shape[-1], "tokens": toks, "loops": loops, "prompt": prompt,
                "points": P.reshape(loops + 1, n, 3).tolist(), "share": (S[:3] ** 2 / (S ** 2).sum()).tolist(), "steps": per}

    @torch.inference_mode()
    def answer(self, prompt, loops=2, max_new=256, chat=True):
        loops = max(1, min(4, int(loops)))
        with self.lock:
            ids = self._ids(prompt, chat); old = getattr(self.m.config, self.key)
            try:
                setattr(self.m.config, self.key, loops)
                out = self.m.generate(input_ids=ids, max_new_tokens=min(2048, int(max_new)), do_sample=False)
            finally:
                setattr(self.m.config, self.key, old)
        return {"text": self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True), "loops": loops, "model": self.name}


def serve(engine, port):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def _send(self, code, body):
            b = json.dumps(body).encode(); self.send_response(code); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def _ok(self):  # only the harness on this computer talks to the engine, never a web page
            return self.headers.get("origin") is None and (self.headers.get("host") or "").split(":")[0] in ("127.0.0.1", "localhost")
        def do_GET(self):
            if not self._ok(): return self._send(403, {"error": "Not allowed."})
            self._send(200, {"model": engine.name, "loops": [1, 2, 3, 4]})
        def do_POST(self):
            if not self._ok(): return self._send(403, {"error": "Not allowed."})
            try:
                b = json.loads(self.rfile.read(min(200000, int(self.headers.get("content-length") or 0))) or b"{}")
                f = {"/trace": engine.trace, "/answer": engine.answer}.get(self.path)
                if not f: return self._send(404, {"error": "Not here."})
                self._send(200, f(**{k: b[k] for k in ("prompt", "loops", "chat", *(("max_new",) if self.path == "/answer" else ())) if k in b}))
            except Exception as e:
                self._send(500, {"error": str(e)[:300]})
    s = ThreadingHTTPServer(("127.0.0.1", port), H); return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--device"); ap.add_argument("--trust-remote-code", action="store_true"); a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=a.trust_remote_code).to(dev)
    print(f"{a.model} is ready on {dev}. Keep this open and use the app.", flush=True); serve(Engine(m, tok, a.model), a.port).serve_forever()
