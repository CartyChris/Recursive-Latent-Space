"""Checks the engine against the real Transformers Dory class with small random weights. No download."""
import json, sys, threading, urllib.request, pathlib, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from transformers import DoryConfig, DoryForCausalLM
from latent_engine import Engine, serve

class Tok:
    chat_template = None
    def __call__(s, t, return_tensors=None): return {"input_ids": torch.tensor([[ord(c) % 90 for c in t]])}
    def decode(s, i, **k): return "".join(chr(33 + int(x) % 90) for x in i)

torch.manual_seed(0)
cfg = DoryConfig(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=6, n_input_layers=2, n_output_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=8)
m = DoryForCausalLM(cfg).eval()
with torch.no_grad():
    for p in m.parameters():
        if p.dim() > 1: p.normal_(0, 1 / 8)
e = Engine(m, Tok(), "random-test")
t = e.trace("Who has the parcel now?", 4)
assert len(t["points"]) == 5 and len(t["steps"]) == 4 and len(t["points"][0]) == len(t["tokens"]) == 23
# A deeper run must pass through the same states as a shallower one, or a loop-by-loop picture would be fiction.
S = {}
for k in (1, 2, 3, 4):
    m.config.n_recurrent_loops, e.grab, e.states = k, True, []
    m(input_ids=e._ids("Who has the parcel now?", False), use_cache=False); S[k] = e.states; e.grab = False
for k in (1, 2, 3):
    for i in range(k + 1): assert torch.allclose(S[k][i], S[4][i], atol=1e-5), (k, i)
assert not torch.allclose(S[4][1], S[4][4], atol=1e-3), "loops must change the state"
# The readout at loop k is the model's own answer when it is set to k loops.
m.config.n_recurrent_loops = 3
own = m(input_ids=e._ids("Who has the parcel now?", False), use_cache=False).logits[0, -1].softmax(-1).max().item()
assert abs(own - t["steps"][2]["top"][0]["p"]) < 1e-4
m.config.n_recurrent_loops = 2
assert e.answer("abc", 3, 5)["loops"] == 3 and m.config.n_recurrent_loops == 2
s = serve(e, 0); threading.Thread(target=s.serve_forever, daemon=True).start()
u = f"http://127.0.0.1:{s.server_port}"
r = urllib.request.Request(u + "/trace", json.dumps({"prompt": "hello there", "loops": 2}).encode())
assert len(json.load(urllib.request.urlopen(r))["steps"]) == 2
try: urllib.request.urlopen(urllib.request.Request(u + "/trace", b"{}", {"origin": "https://evil.example"})); raise SystemExit("a web page reached the engine")
except urllib.error.HTTPError as x: assert x.code == 403
print("engine ok")
