# Recursive Latent Space

A harness that keeps what is proven, learns how long to think, and shows a looped transformer's hidden states loop by loop.

It runs in a phone browser with nothing to install. On a computer it also runs Dory 1.0 4B.

## What it does

**Keeps the truth.** Claims go into an append-only log in which every entry carries the hash of the one before. A claim settles on 12 points of checked outside evidence from 2 separate sources. Turning a settled claim around takes at least 24 points, 3 times what holds it, from 4 sources. Both versions stay in its history.

| Evidence | Points |
|---|---|
| Experiment, measurement, primary record | 6 |
| Independent report | 3 |
| A model's opinion, repetition, a moral view, a policy, a preference | 0 |

Evidence counts only after a person has opened the source. No model can confirm it, its own or another's. One website counts once, and so does copied text. Arithmetic claims are worked out exactly and settle on their own.

**Shows the latent reasoning.** Every dot is a real hidden state after a loop, placed by the three directions in which that run varies most. Each loop also shows what the model would answer if it stopped there, how unsure it is, and what it read. A second model can describe the run from those measurements alone. It has to name the answer that was held back, and that is compared with what the model said.

**Loops 1, 2, 3, 4 or elastic.** The model in the page has 86,592 weights and one block of layers that it uses again on every loop. Share of 4,000 new puzzles it gets right, by number of passes to follow:

| Passes | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---|---|---|---|
| 2 | 100% | 100% | 100% | 100% |
| 3 | 93% | 100% | 100% | 100% |
| 4 | 21% | 92% | 99.9% | 100% |
| 5 | 12% | 92% | 100% | 100% |
| 6 | 12% | 90% | 99.7% | 99.6% |

**Learns.** After each loop it sees only how unsure the model is, and picks: stop, or loop again. A right answer earns 1 and each loop costs 0.05. After 800 puzzles it got all 400 test puzzles right with 1.62 loops on average. Always using 4 loops gets the same answers for 2.5 times the work.

**Hides the authors from models.** You see who contributed what, and how it turned out. A model that reads the brain gets a view built from a short list of allowed fields, with names cut from the words too. Changing every author, time and confidence in the log leaves that view identical, byte for byte.

## Run it

```bash
npm start            # Node 20 or later, no packages. Open the address it prints.
npm start -- --lan   # also reachable from a phone on the same Wi-Fi
```

Dory 4B, in a second terminal:

```bash
pip install torch transformers
python engine/latent_engine.py --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
```

A second model, from any server that speaks the OpenAI format:

```bash
RLS_MODEL_URL=http://localhost:11434/v1 RLS_MODEL=qwen3:8b npm start
```

An agent that reads the brain and adds to it over MCP:

```bash
node server/mcp.mjs --model "qwen3-8b" --provider "local"
```

## What is not true of it

- It does not retrain the looped model. It learns when to stop, and who has been right.
- The engine is tested with the Transformers Dory class and random weights, not with the real 4B download. Ouro needs `--trust-remote-code` and is untested. Dory 2.0 is not supported yet.
- Models behind a hosted API do not give out their hidden states, so they can add to the brain and describe a run, but can't be drawn.
- If a person confirms two bad sources, a false claim settles, and it is hard to undo on purpose.
- Two sites that retell one study in their own words count as two sources.
- Cutting names can't hide a writing style.
- The log shows that it was changed. It can't stop someone who controls the computer from starting a new one.

## Tests

```bash
npm test
python engine/test_engine.py
```

The training code is in `train/`. `python train.py 7000 64 1 out.pt 0 3`, then `export.py`, makes the model again in about 8 minutes on 3 processor cores.
