"""Dory 2.0 in plain PyTorch, written to run on a Mac and to hand back its hidden state after every loop.

Transformers has no Dory 2.0 class yet, and the forks that run it don't expose the states. This follows the
published equations and the parameter names of NVIDIA's Apache-2.0 reference (NVIDIA-NeMo/Automodel,
nemo_automodel/components/models/dory2), so the official weights load as they are. No code from the model page runs.

Two things matter for reading its loops:
  * The state is state_t = state + gate * step * (block(state + input) - state), with the same block every time.
  * Each loop is told how many loops were asked for. So loop 2 of 4 is NOT the same as loop 2 of 2.
"""
import json, math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
KIND = {"M": "linear_attention", "*": "full_attention", "-": "mlp"}
DEFAULTS = dict(
    vocab_size=131072, hidden_size=3072, num_hidden_layers=52, layer_types=None, n_input_layers=14, n_recurrent_layers=24, n_output_layers=14,
    n_recurrent_loops=4, num_attention_heads=24, num_key_value_heads=8, head_dim=128, intermediate_size=12288, linear_num_value_heads=96,
    linear_value_head_dim=32, linear_num_key_heads=8, linear_key_head_dim=64, linear_conv_kernel_dim=4, linear_num_householder=3,
    loop_conditioning_hidden_size=256, loop_conditioning_max_loops=4, loop_adapter_rank=256, loop_input_mixing=True, rms_norm_eps=1e-5,
    hidden_act="relu2", tie_word_embeddings=False)


class Config:
    def __init__(self, **kw):
        self.__dict__.update({k: kw.get(k, v) for k, v in DEFAULTS.items()})
        self.layer_types = self.layer_types or [KIND[c] for c in PATTERN]
        if len(self.layer_types) != self.num_hidden_layers or self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError("The model's layer list doesn't add up.")
        if set(self.layer_types) - set(KIND.values()) or self.hidden_act != "relu2" or self.tie_word_embeddings:
            raise ValueError("This version of the model has parts that the engine doesn't know.")


class Norm(nn.Module):
    def __init__(s, d, eps): super().__init__(); s.weight, s.eps = nn.Parameter(torch.ones(d)), eps
    def forward(s, x):
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + s.eps)).to(x.dtype) * s.weight


def unit(x): return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def delta_product(q, k, v, log_decay, beta, state=None, chunk=64):
    """Gated delta product over a whole stretch of tokens at once.

    q [T, Hk, dk], k [T, m, Hk, dk], v [T, m, H, dv], log_decay [T, H], beta [T, m, H], state [H, dk, dv].
    One token: S = exp(g) S, then m times S = S + k (beta (v - S'k))', then it reads S'q / sqrt(dk).
    The writes w = beta (v - S'k) depend on each other only through earlier ones, which makes them the solution of a
    triangular system. Solving that replaces the token by token loop and gives the same numbers.
    """
    T, m, H, dv = v.shape; rep = H // k.shape[2]; dk = k.shape[-1]
    q = unit(q.float()) * dk ** -0.5; k = unit(k.float()); v, beta, g = v.float(), beta.float(), log_decay.float()
    S = v.new_zeros(H, dk, dv) if state is None else state.float()
    outs = []
    for a in range(0, T, chunk):
        b = min(T, a + chunk); n = (b - a) * m
        kk = k[a:b].reshape(n, -1, dk).transpose(0, 1)                                 # Hk, n, dk
        cum = g[a:b].cumsum(0).T                                                       # H, t : decay so far in this stretch
        cw = cum.repeat_interleave(m, 1)                                               # H, n
        B, V = beta[a:b].reshape(n, H).T, v[a:b].reshape(n, H, dv).transpose(0, 1)     # H, n  /  H, n, dv
        KK = (kk @ kk.transpose(1, 2)).repeat_interleave(rep, 0)                       # H, n, n
        K = kk.repeat_interleave(rep, 0)                                               # H, n, dk
        fade = (cw[:, :, None] - cw[:, None, :]).clamp(max=0).exp()                    # from write j to write i, j <= i
        L = torch.tril(B[:, :, None] * KK * fade, -1) + torch.eye(n, device=v.device)
        W = solve_lower(L, B[:, :, None] * (V - cw.exp()[:, :, None] * (K @ S)))       # H, n, dv
        Q = q[a:b].transpose(0, 1).repeat_interleave(rep, 0)                           # H, t, dk
        seen = (torch.arange(n, device=v.device)[None] // m) <= torch.arange(b - a, device=v.device)[:, None]
        R = (Q @ K.transpose(1, 2)) * (cum[:, :, None] - cw[:, None, :]).clamp(max=0).exp() * seen
        outs.append((R @ W + cum.exp()[:, :, None] * (Q @ S)).transpose(0, 1))
        S = cum[:, -1].exp()[:, None, None] * S + (K * (cum[:, -1:] - cw).exp()[:, :, None]).transpose(1, 2) @ W
    return torch.cat(outs), S


def solve_lower(L, R):
    try:
        return torch.linalg.solve_triangular(L, R, upper=False, unitriangular=True)
    except (NotImplementedError, RuntimeError):  # not every Mac build has this one on the GPU
        return torch.linalg.solve_triangular(L.cpu(), R.cpu(), upper=False, unitriangular=True).to(R.device)


class DeltaProduct(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; m, d = c.linear_num_householder, c.hidden_size
        s.vd, s.kd = c.linear_num_value_heads * c.linear_value_head_dim, c.linear_num_key_heads * c.linear_key_head_dim
        s.z_proj, s.v_proj, s.k_proj, s.q_proj = (nn.Linear(d, n, bias=False) for n in (s.vd, m * s.vd, m * s.kd, s.kd))
        s.b_proj, s.a_proj = nn.Linear(d, m * c.linear_num_value_heads, bias=False), nn.Linear(d, c.linear_num_value_heads, bias=False)
        n = m * s.vd + (m + 1) * s.kd
        s.conv1d = nn.Conv1d(n, n, c.linear_conv_kernel_dim, groups=n, padding=c.linear_conv_kernel_dim - 1, bias=False)
        s.dt_bias, s.A_log = nn.Parameter(torch.ones(c.linear_num_value_heads)), nn.Parameter(torch.zeros(c.linear_num_value_heads))
        s.norm = nn.Module(); s.norm.weight = nn.Parameter(torch.ones(s.vd)); s.out_proj = nn.Linear(s.vd, d, bias=False)

    def forward(s, x, memo, look=None):
        c, T, m = s.c, x.shape[0], s.c.linear_num_householder
        mixed = torch.cat([s.v_proj(x), s.k_proj(x), s.q_proj(x)], -1).float(); w = s.conv1d.weight.squeeze(1).float(); n = w.shape[1]
        past = memo.get("conv") if memo is not None else None
        long = torch.cat([mixed.new_zeros(n - 1, mixed.shape[1]) if past is None else past, mixed])
        y = F.silu(sum(long[i:i + T] * w[:, i] for i in range(n)))
        v, k, q = y.split([m * s.vd, m * s.kd, s.kd], -1)
        out, state = delta_product(q.view(T, -1, c.linear_key_head_dim), k.reshape(T, m, -1, c.linear_key_head_dim), v.reshape(T, m, -1, c.linear_value_head_dim),
                                   -s.A_log.float().exp() * F.softplus(s.a_proj(x).float() + s.dt_bias.float()), torch.sigmoid(s.b_proj(x)).view(T, m, -1),
                                   memo.get("state") if memo is not None else None)
        if memo is not None: memo["conv"], memo["state"] = long[-(n - 1):], state
        o = (out.reshape(T, s.vd) * F.silu(s.z_proj(x).float())).view(T, c.linear_num_key_heads, -1)
        o = (o * torch.rsqrt(o.square().mean(-1, keepdim=True) + c.rms_norm_eps)).view(T, s.vd) * s.norm.weight.float()
        return s.out_proj(o.to(x.dtype))


class Attention(nn.Module):
    """Causal attention without position embedding: order comes from the delta products."""
    def __init__(s, c):
        super().__init__(); s.h, s.g, s.d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        s.q_proj, s.k_proj, s.v_proj = (nn.Linear(c.hidden_size, n * s.d, bias=False) for n in (s.h, s.g, s.g)); s.o_proj = nn.Linear(s.h * s.d, c.hidden_size, bias=False)

    def forward(s, x, memo, look=None):
        T = x.shape[0]; q = s.q_proj(x).view(T, s.h, s.d).transpose(0, 1); k, v = (p(x).view(T, s.g, s.d).transpose(0, 1) for p in (s.k_proj, s.v_proj))
        if memo is not None:
            if "k" in memo: k, v = torch.cat([memo["k"], k], 1), torch.cat([memo["v"], v], 1)
            memo["k"], memo["v"] = k, v
        k, v = k.repeat_interleave(s.h // s.g, 0), v.repeat_interleave(s.h // s.g, 0); n = k.shape[1]
        mask = torch.ones(T, n, dtype=torch.bool, device=x.device).tril(n - T)
        if look is not None:  # what the last token reads, averaged over the heads
            look.append(((q[:, -1:].float() @ k.float().transpose(1, 2)) * s.d ** -0.5).softmax(-1).mean(0)[0].cpu())
        return s.o_proj(F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask[None])[0].transpose(0, 1).reshape(T, -1))


class MLP(nn.Module):
    def __init__(s, c): super().__init__(); s.up_proj, s.down_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False), nn.Linear(c.intermediate_size, c.hidden_size, bias=False)
    def forward(s, x, memo, look=None): return s.down_proj(F.relu(s.up_proj(x)).square())


class Conditioning(nn.Module):
    def __init__(s, c):
        super().__init__(); d, n, r = c.hidden_size, c.loop_conditioning_hidden_size, c.loop_adapter_rank
        s.gamma_head, s.beta_head, s.gate_head = (nn.Linear(n, d) for _ in range(3))
        s.adapter_gate = nn.Linear(n, r) if r else None
        s.down_proj, s.up_proj = (nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)) if r else (None, None)

    def forward(s, x, cond):
        x = (1 + s.gamma_head(cond)) * x + s.beta_head(cond)
        if s.adapter_gate is not None: x = x + s.up_proj(s.adapter_gate(cond) * s.down_proj(x))
        return x, 1 + s.gate_head(cond)


class Layer(nn.Module):
    def __init__(s, c, i):
        super().__init__(); s.norm = Norm(c.hidden_size, c.rms_norm_eps)
        s.mixer = {"linear_attention": DeltaProduct, "full_attention": Attention, "mlp": MLP}[c.layer_types[i]](c)
        s.loop_conditioning = Conditioning(c) if i >= c.n_input_layers else None

    def forward(s, x, cond, memo, look):
        y = s.norm(x)
        if s.loop_conditioning is None: return x + s.mixer(y, memo, look)
        y, gate = s.loop_conditioning(y, cond); return x + s.mixer(y, memo, look) * gate


class Conditioner(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n; s.mlp = nn.Sequential(nn.Linear(2 * n, n), nn.SiLU(), nn.Linear(n, n))
    def forward(s, loops, most):
        w = s.mlp[0].weight; at = torch.tensor([(t + 1) / loops for t in range(loops)] + [1.0], device=w.device); half = s.n // 2
        f = torch.exp(-math.log(100.0) * torch.arange(half, device=w.device, dtype=torch.float32) / half)
        wave = lambda x: torch.cat([torch.cos(x[:, None] * f * 100), torch.sin(x[:, None] * f * 100)], -1)
        return s.mlp(torch.cat([wave(at), wave(torch.full_like(at, min(loops, most) / most))], -1).to(w.dtype))


class Seam(nn.Module):
    def __init__(s, c):
        super().__init__(); d, n = c.hidden_size, c.loop_conditioning_hidden_size; s.entry_norm = Norm(d, c.rms_norm_eps)
        s.entry_gamma, s.entry_beta, s.exit_gate = (nn.Linear(n, d) for _ in range(3)); s.input_mix = nn.Linear(n, d) if c.loop_input_mixing else None


class StateUpdate(nn.Module):
    def __init__(s, c): super().__init__(); s.proj = nn.Linear(c.hidden_size, c.hidden_size); s.base_alpha_raw = nn.Parameter(torch.zeros(c.hidden_size))


class Body(nn.Module):
    def __init__(s, c):
        super().__init__(); s.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size); s.layers = nn.ModuleList(Layer(c, i) for i in range(c.num_hidden_layers))
        s.norm_f, s.loop_conditioner, s.loop_seam, s.state_update = Norm(c.hidden_size, c.rms_norm_eps), Conditioner(c.loop_conditioning_hidden_size), Seam(c), StateUpdate(c)


class Dory2(nn.Module):
    conditioned = True

    def __init__(s, c): super().__init__(); s.config = c; s.model = Body(c); s.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
    @property
    def device(s): return s.lm_head.weight.device

    def forward(s, ids, loops, cache=None, states=None, looks=None, every=False):
        """ids [T]. Returns the last token's logits. `states` collects the state before the first loop and after each one."""
        c, b = s.config, s.model; A, B = c.n_input_layers, c.n_input_layers + c.n_recurrent_layers
        slot = lambda key: None if cache is None else cache.setdefault(key, {})
        x = b.embed_tokens(ids)
        for i in range(A): x = b.layers[i](x, None, slot((0, i)), None)
        h = state = x; cond = b.loop_conditioner(loops, c.loop_conditioning_max_loops)
        if states is not None: states.append(state.float().cpu())
        for t in range(loops):
            inp = state + h; seam, e = b.loop_seam, cond[t]; x = inp; look = [] if looks is not None else None
            if t: x = (1 + seam.entry_gamma(e)) * seam.entry_norm(inp) + seam.entry_beta(e) + (seam.input_mix(e) * h if seam.input_mix is not None else 0)
            for i in range(A, B): x = b.layers[i](x, e, slot((t, i)), look)
            new = state + torch.sigmoid(b.state_update.proj(inp)) * F.softplus(b.state_update.base_alpha_raw) * (x - state)
            state = state + ((0.0 if t else 1.0) + seam.exit_gate(e)) * (new - state)
            if states is not None: states.append(state.float().cpu())
            if looks is not None: looks.append(torch.stack(look).mean(0) if look else None)
        x = state
        for i in range(B, c.num_hidden_layers): x = b.layers[i](x, cond[loops], slot((0, i)), None)
        x = b.norm_f(x); return s.lm_head(x if every else x[-1:]).float()

    @torch.inference_mode()
    def generate(s, ids, loops, max_new, stop=()):
        cache, out = {}, []; nxt = s(ids, loops, cache)[-1].argmax()
        while len(out) < max_new and int(nxt) not in stop:
            out.append(int(nxt)); nxt = s(nxt.view(1), loops, cache)[-1].argmax()
        return out


def load(folder, device, dtype=torch.bfloat16):
    """Loads the official weights. Every name and size has to match, or it says which don't."""
    from safetensors import safe_open
    folder = Path(folder); raw = json.loads((folder / "config.json").read_text())
    if raw.get("model_type") != "dory2": raise ValueError("That folder doesn't hold Dory 2.0.")
    with torch.device("meta"): net = Dory2(Config(**raw))
    want = {k: tuple(v.shape) for k, v in net.state_dict().items()}; got, wrong = {}, []
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(f, "pt") as z:
            for k in z.keys():
                if k.endswith("_extra_state"): continue
                if want.get(k) != tuple(z.get_slice(k).get_shape()): wrong.append(k); continue
                got[k] = z.get_tensor(k).to(dtype).to(device)
    missing = sorted(set(want) - set(got))
    if missing or wrong: raise ValueError(f"The downloaded weights don't match this engine: {len(missing)} missing, {len(wrong)} unknown. First: {(missing + wrong)[0]}")
    net.load_state_dict(got, assign=True); return net.eval()
