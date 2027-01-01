"""Writes a few puzzles with PyTorch's own answers, so the JavaScript version can be held to them."""
import sys, json, torch
from model import *
s = torch.load(sys.argv[1]); net = LoopNet(d=s['d'], inner=s['inner']); net.load_state_dict({k: v.half().float() for k, v in s['sd'].items()}); net.eval()
c, st, h, y, _ = batch(12, torch.Generator().manual_seed(5))
with torch.no_grad(): o = [x.softmax(-1) for x in net(c, st, h, 4)]
json.dump([{'cards': c[i].tolist(), 'start': st[i].item(), 'hops': h[i].item(), 'answer': y[i].item(), 'probs': [[round(v, 5) for v in x[i].tolist()] for x in o]} for i in range(12)], open(sys.argv[2], 'w'))
