"""Checks Dory 2.0 without its weights: against a token by token reference, against itself, and through a save and load."""
import json, pathlib, sys, tempfile, torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import dory2
from dory2 import Config, Dory2, delta_product, load

# The recurrence one token and one write at a time, adapted from NVIDIA-NeMo/Automodel gdp.py (Apache-2.0).
def reference(q, k, v, g, beta, state=None):
    T, m, H, dv = v.shape; rep = H // k.shape[2]; n = lambda x: x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
    q = n(q).repeat_interleave(rep, 1) * k.shape[-1] ** -0.5; k = n(k).repeat_interleave(rep, 2); S = torch.zeros(H, k.shape[-1], dv, dtype=v.dtype) if state is None else state; out = []
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        for j in range(m): S = S + torch.einsum("hk,hv->hkv", k[t, j], beta[t, j, :, None] * (v[t, j] - torch.einsum("hk,hkv->hv", k[t, j], S)))
        out.append(torch.einsum("hk,hkv->hv", q[t], S))
    return torch.stack(out), S

torch.manual_seed(1); T, m, H, Hk, dk, dv = 150, 3, 12, 4, 16, 8
a = [torch.randn(T, Hk, dk), torch.randn(T, m, Hk, dk), torch.randn(T, m, H, dv), -F.softplus(torch.randn(T, H) - 2), torch.sigmoid(torch.randn(T, m, H) + 1)]
r, rs = reference(*a)
for chunk in (1, 7, 64, 500):
    o, s = delta_product(*a, chunk=chunk); assert torch.allclose(o, r, atol=2e-4) and torch.allclose(s, rs, atol=2e-4), (chunk, (o - r).abs().max(), (s - rs).abs().max())
o1, s1 = delta_product(*[x[:40] for x in a]); o2, s2 = delta_product(*[x[40:] for x in a], state=s1); assert torch.allclose(torch.cat([o1, o2]), r, atol=2e-4)

kinds = ["linear_attention", "mlp", "full_attention", "mlp"]
raw = dict(model_type="dory2", vocab_size=97, hidden_size=48, num_hidden_layers=12, layer_types=kinds * 3, n_input_layers=4, n_recurrent_layers=4, n_output_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=12,
           intermediate_size=96, linear_num_value_heads=6, linear_value_head_dim=8, linear_num_key_heads=2, linear_key_head_dim=12, loop_conditioning_hidden_size=16, loop_adapter_rank=8)
net = Dory2(Config(**raw)).eval(); ids = torch.randint(0, 97, (21,))
with torch.no_grad():
    for p in net.parameters():
        if p.dim() > 1: p.normal_(0, .12)
    for n, p in net.named_parameters():
        if n.endswith("bias") and p.dim() == 1: p.normal_(0, .05)
    full = net(ids, 3, every=True)
    # Nothing later may change what came before, and going token by token must give the same answers as all at once.
    assert torch.allclose(net(ids[:12], 3, every=True), full[:12], atol=1e-4)
    cache = {}; step = torch.cat([net(ids[:5], 3, cache)] + [net(i[None], 3, cache) for i in ids[5:]]); assert torch.allclose(step, full[4:], atol=1e-4), (step - full[4:]).abs().max()
    S = {}
    for k in (1, 2, 3, 4): S[k] = []; net(ids, k, states=S[k]); assert len(S[k]) == k + 1
    assert torch.allclose(S[2][0], S[4][0]) and not torch.allclose(S[2][1], S[4][1], atol=1e-4), "each loop is told the loop count, so the same loop of a longer run has to differ"
    looks = []; net(ids, 2, looks=looks); assert len(looks) == 2 and abs(float(looks[0].sum()) - 1) < 1e-4 and looks[0].shape == (21,)
    gen = net.generate(ids, 2, 6); slow = list(ids.tolist())
    for _ in range(6): slow.append(int(net(torch.tensor(slow), 2)[-1].argmax()))
    assert gen == slow[21:]
# With every conditioning weight at zero the formulas have known results: later loops are closed, so 4 loops equal 1.
with torch.no_grad():
    z = Dory2(Config(**raw)).eval(); z.load_state_dict(net.state_dict())
    for n, p in z.named_parameters():
        if any(t in n for t in ("_head.", "adapter_gate", "entry_gamma", "entry_beta", "exit_gate", "input_mix")): p.zero_()
    assert torch.allclose(z(ids, 1), z(ids, 4), atol=1e-5) and not torch.allclose(net(ids, 1), net(ids, 4), atol=1e-3)
# The size and the names of the released model, without its weights.
with torch.device("meta"): big = Dory2(Config())
N = sum(p.numel() for p in big.parameters()); names = big.state_dict(); print(f"released shape: {N / 1e9:.2f} billion weights, {len(names)} tensors"); assert 3.5e9 < N < 5e9
from safetensors.torch import save_file
with tempfile.TemporaryDirectory() as d:
    p = pathlib.Path(d); (p / "config.json").write_text(json.dumps(raw)); sd = {k: v.clone() for k, v in net.state_dict().items()}; save_file(sd, p / "model.safetensors")
    again = load(p, "cpu", torch.float32); assert torch.allclose(again(ids, 3, every=True), full, atol=1e-5)
    sd.pop("model.norm_f.weight"); save_file(sd, p / "model.safetensors")
    try: load(p, "cpu"); raise SystemExit("a missing weight went unnoticed")
    except ValueError as e: assert "1 missing" in str(e)
print("dory 2.0 ok")
