"""Checks the engine against the real Transformers Dory class with small random weights. No download."""
import json, sys, threading, urllib.error, urllib.request, pathlib, torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from transformers import DoryConfig, DoryForCausalLM
import latent_engine as L, doctor, dory2, json as J, tempfile
from latent_engine import Engine, Hooked, Native, serve, self_check, build

class Tok:
    chat_template = None
    def __call__(s, t, return_tensors=None): return {"input_ids": torch.tensor([[ord(c) % 90 for c in t]])}
    def decode(s, i, **k): return "".join(chr(33 + int(x) % 90) for x in i)

torch.manual_seed(0)
cfg = DoryConfig(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=6, n_input_layers=2, n_output_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=8)
def one():
    m = DoryForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1: p.normal_(0, 1 / 8)
    return m
RAW = dict(model_type="dory2", vocab_size=97, hidden_size=48, num_hidden_layers=12, layer_types=["linear_attention", "mlp", "full_attention", "mlp"] * 3, n_input_layers=4, n_recurrent_layers=4, n_output_layers=4, num_attention_heads=4, num_key_value_heads=2,
           head_dim=12, intermediate_size=96, linear_num_value_heads=6, linear_value_head_dim=8, linear_num_key_heads=2, linear_key_head_dim=12, loop_conditioning_hidden_size=16, loop_adapter_rank=8)
def two():
    m = dory2.Dory2(dory2.Config(**RAW))
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1: p.normal_(0, .1)
    return m
Q = "Who has the parcel now?"
for core in (Hooked(one()), Native(two())):
    e = Engine(core, Tok(), "random-test"); t = e.trace(Q, 4); ids = e.ids(Q, False)
    assert len(t["points"]) == 5 and len(t["steps"]) == 4 and len(t["points"][0]) == len(t["tokens"]) == 23 and len(t["steps"][0]["moves"]) == 23
    for k in (1, 2, 3, 4):  # the readout at k is the model's own answer when it is set to k loops
        own = core.run(ids, k)[0][-1].softmax(-1); assert abs(float(own.max()) - t["steps"][k - 1]["top"][0]["p"]) < 1e-4
    a, b = core.run(ids, 2, want=True)[1], core.run(ids, 4, want=True)[1]; same = all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a, b))
    assert same == (not core.conditioned) == (not t["conditioned"]), "the app says whether a longer run passes through a shorter one, so that has to be true"
    assert not torch.allclose(b[1], b[4], atol=1e-3)
    g = t["steps"][1]["gain"]; p1, p2 = (core.run(ids, k)[0][-1].softmax(-1) for k in (1, 2)); assert all(abs((x["to"] - x["from"])) > .0019 for x in g); assert abs(max((x["to"] - x["from"] for x in g), default=0) - max(float((p2 - p1).max()), 0)) < 1e-3 or not g
    c = e.compare({"prompt": Q, "loops": 2}, {"prompt": Q, "loops": 4}); assert c["gap"][0]["gap"] < 1e-5 and (c["gap"][2]["gap"] < 1e-5) == same
    c = e.compare({"prompt": Q, "loops": 2}, {"prompt": "Who has the parcel then?", "loops": 2}); assert c["gap"][1]["gap"] > 1e-4 and len(c["a"]["points"]) == 3
    r = self_check(e, "Who has the parcel?"); assert not r["ok"] and "plain English" in r["notes"][0]
    assert e.answer("abc", 3, 5)["loops"] == 3
# The self-check has to be able to pass too: teach a tiny Dory 2.0 one sentence and check it on that.
m = two().train(); S = "the quick brown fox jumps over the lazy dog"; x = Tok()(S)["input_ids"][0]; opt = torch.optim.Adam(m.parameters(), 3e-3)
for i in range(160): loss = F.cross_entropy(m(x, 1 + i % 4, every=True)[:-1], x[1:]); opt.zero_grad(); loss.backward(); opt.step()
r = self_check(Engine(Native(m.eval()), Tok(), "taught"), S); assert r["ok"], r
# From a folder on disk, as ./start does it, with a real tokenizer.
from tokenizers import Tokenizer, models, pre_tokenizers; from transformers import PreTrainedTokenizerFast; from safetensors.torch import save_file
d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()); words = {w: i for i, w in enumerate(["<unk>"] + sorted(set(L.TEXT.replace(".", " .").replace(",", " ,").split())))}
tk = Tokenizer(models.WordLevel(words, "<unk>")); tk.pre_tokenizer = pre_tokenizers.Whitespace(); tk = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>")
for name in ("one", "two"):
    f = d / name; f.mkdir(parents=True, exist_ok=True); tk.save_pretrained(f)
    if name == "one": one().save_pretrained(f)
    else: (f / "config.json").write_text(J.dumps(RAW)); save_file({k: v.clone() for k, v in two().state_dict().items()}, f / "model.safetensors")
    e = build(str(f), "cpu"); assert e.core.conditioned == (name == "two") and len(e.trace("The capital of France", 3)["steps"]) == 3, name
s = serve(e, 0); threading.Thread(target=s.serve_forever, daemon=True).start(); u = f"http://127.0.0.1:{s.server_port}"
post = lambda p, b, h={}: json.load(urllib.request.urlopen(urllib.request.Request(u + p, json.dumps(b).encode(), h)))
assert len(post("/trace", {"prompt": "the Earth", "loops": 2})["steps"]) == 2 and len(post("/compare", {"a": {"prompt": "Sun"}, "b": {"prompt": "Earth"}})["gap"]) == 5
try: post("/trace", {}, {"origin": "https://evil.example"}); raise SystemExit("a web page reached the engine")
except urllib.error.HTTPError as x: assert x.code == 403
# Errors come out in words that say what to do.
for err, say in ((OSError(28, "No space left on device"), "disk is full"), (RuntimeError("MPS backend out of memory"), "memory"), (ConnectionError("HTTPSConnectionPool: Max retries exceeded"), "internet"), (ModuleNotFoundError("No module named 'torch'"), "--repair"), (ValueError("zzz"), "Send this line back: ValueError: zzz")): assert say in doctor.explain(err), err
assert doctor.look(py=(3, 9))[0][0] is False and all(len(r) == 3 for r in doctor.look())
print("engine ok")
