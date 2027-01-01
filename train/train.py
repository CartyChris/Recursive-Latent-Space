import sys, time, json, torch, torch.nn.functional as F
from model import *
steps, d, inner, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.manual_seed(int(sys.argv[5]) if len(sys.argv) > 5 else 0); torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 2)
net = LoopNet(d=d, inner=inner); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.01, betas=(.9, .98))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=steps, pct_start=.1)
W = [.1, .2, .3, .4]   # every depth is trained, later loops count more
def table(n=2000):
    net.eval(); g = torch.Generator().manual_seed(999); r = []
    with torch.no_grad():
        for h in range(1, HOPS + 1):
            c, s, hp, y, _ = batch(n, g, h); r.append([round((o.argmax(-1) == y).float().mean().item(), 3) for o in net(c, s, hp, 4)])
    net.train(); return r
t = time.time()
for i in range(steps):
    mh = min(HOPS, 1 + int(i / steps * 1.6 * HOPS)); c, s, h, y, _ = batch(256, maxhop=mh)
    loss = sum(w * F.cross_entropy(o, y) for w, o in zip(W, net(c, s, h, 4)))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step()
    if (i + 1) % max(1, steps // 6) == 0: print(i + 1, round(loss.item(), 3), round(time.time() - t), 's', table(500), flush=True)
torch.save({'sd': net.state_dict(), 'd': d, 'inner': inner, 'table': table(4000)}, out)
print('FINAL', sum(p.numel() for p in net.parameters()), json.dumps(table(4000)))
