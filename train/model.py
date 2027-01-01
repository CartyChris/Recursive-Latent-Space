"""A small looped transformer. One block of layers is reused 1 to 4 times, as in Dory and Ouro."""
import torch, torch.nn as nn, torch.nn.functional as F

N = 12        # cards (and names)
HOPS = 6      # longest chain asked about


class Layer(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.h = h
        s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        s.up, s.down = nn.Linear(d, 3 * d), nn.Linear(3 * d, d)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + s.down(F.relu(s.up(s.n2(x))))


class LoopNet(nn.Module):
    def __init__(s, d=64, h=4, inner=2):
        super().__init__()
        s.src, s.dst = nn.Embedding(N, d), nn.Embedding(N, d)        # a card "Ann -> Raj" is src[Ann] + dst[Raj]
        s.start, s.hop = nn.Embedding(N, d), nn.Embedding(HOPS + 1, d)  # the question is start[x] + hop[h]
        s.inp = nn.ModuleList([Layer(d, h)])
        s.rec = nn.ModuleList([Layer(d, h) for _ in range(inner)])
        s.norm, s.head = nn.LayerNorm(d), nn.Linear(d, N, bias=False)

    def forward(s, cards, start, hop, loops):
        """Returns the readout after every loop, so depth can be chosen when it runs."""
        x = torch.cat([s.src(cards[..., 0]) + s.dst(cards[..., 1]), (s.start(start) + s.hop(hop))[:, None]], 1)
        for l in s.inp: x = l(x)
        h0, out = x, []
        for _ in range(loops):
            x = x + 0.5 * h0 if out else x                       # the input is put back in at each later loop
            for l in s.rec: x = l(x)
            out.append(s.head(s.norm(x[:, -1])))
        return out


def batch(B, g=None, hops=None, maxhop=HOPS):
    """Twelve people in one circle of passes. Who holds the parcel after h passes? Worked out by following the cards."""
    order = torch.rand(B, N, generator=g).argsort(1)
    nxt = torch.zeros(B, N, dtype=torch.long).scatter_(1, order, order.roll(-1, 1))
    perm = torch.rand(B, N, generator=g).argsort(1)
    cards = torch.stack([perm, nxt.gather(1, perm)], -1)
    start = torch.randint(0, N, (B,), generator=g)
    hop = torch.full((B,), hops) if hops else torch.randint(1, maxhop + 1, (B,), generator=g)
    path = [start]
    for _ in range(HOPS): path.append(nxt.gather(1, path[-1][:, None])[:, 0])
    path = torch.stack(path, 1)
    return cards, start, hop, path.gather(1, hop[:, None])[:, 0], path
