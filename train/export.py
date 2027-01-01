import sys, json, base64, numpy as np, torch
s = torch.load(sys.argv[1]); sd = s['sd']; names = list(sd)
raw = b''.join(sd[n].numpy().astype('<f2').tobytes() for n in names)
json.dump({'format': 'rls-loopnet/1', 'd': s['d'], 'heads': 4, 'n': 12, 'maxHops': 6, 'input': 1, 'inner': s['inner'], 'params': sum(v.numel() for v in sd.values()),
           'accuracy': s['table'], 'tensors': [[n, list(sd[n].shape)] for n in names], 'data': base64.b64encode(raw).decode()}, open(sys.argv[2], 'w'))
