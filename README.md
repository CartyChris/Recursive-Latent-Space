# Recursive Latent Space

A harness that keeps what is proven, learns how long to think, and shows a looped transformer's hidden states loop by loop.

It runs in a phone browser with nothing to install. On a computer it also runs Dory 1.0 4B and Dory 2.0 4B.

## What it does

**Keeps the truth.** Claims go into an append-only log in which every entry carries the hash of the one before. A claim settles on 12 points of checked outside evidence from 2 separate sources. Turning a settled claim around takes at least 24 points, 3 times what holds it, from 4 sources. Both versions stay in its history.

| Evidence | Points |
|---|---|
| Experiment, measurement, primary record | 6 |
| Independent report | 3 |
| A model's opinion, repetition, a moral view, a policy, a preference | 0 |

Evidence counts only after a person has opened the source. No model can confirm it, its own or another's. Arithmetic claims are worked out exactly and settle on their own.

Two sources only count as two when they are. Every check says where the source has its facts from:

| The source | How it counts |
|---|---|
| Did the work itself | As a source of its own |
| Repeats another source | As that source. Fifty sites that retell one study are one source |
| Doesn't say | All of these together count as one |
| Same website, or copied text | As one |

Every claim shows why it is or isn't settled, and every piece of evidence shows what it adds and why. When two counted sources give the same unusual figure, the app asks whether one has it from the other. A check on a settled claim can be corrected for 24 hours. A correction can open a claim again. It never flips it.

**Shows the latent reasoning.** Every dot is a real hidden state after a loop, placed by the three directions in which that run varies most. Each loop also shows what the model would answer if it stopped there, how unsure it is, and what it read. Each loop also shows which answers it made more or less likely, and which token it changed most.

Two runs can be drawn in one shared space: two loop counts, or two puzzles or prompts that differ in one thing. The distance between them is measured on the full states, not on the picture. Three tests go further on the small model, each made of real runs:

- **Put one run's state into the other.** With 5 passes and one person moved, the second run's answer came out in 26 of 80 runs after loop 1, in 76 after loop 2 and in all 80 after loop 3. So that is where the answer gets fixed in the state.
- **Take away each card in turn.** Over 150 puzzles with 5 passes, losing a card on the real path cost the answer 93 points of probability on average. Losing any other card cost 2.
- **Stop earlier or later.** The model isn't told how many loops it gets, so a 2-loop run and a 4-loop run share their first two states exactly.

A second model can describe a run from those measurements alone. It has to name the answer that was held back, and that is compared with what the model said.

**Loops 1, 2, 3, 4 or elastic.** The model in the page has 86,592 weights and one block of layers that it uses again on every loop. Share of 4,000 new puzzles it gets right, by number of passes to follow:

| Passes | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---|---|---|---|
| 2 | 100% | 100% | 100% | 100% |
| 3 | 93% | 100% | 100% | 100% |
| 4 | 21% | 92% | 99.9% | 100% |
| 5 | 12% | 92% | 100% | 100% |
| 6 | 12% | 90% | 99.7% | 99.6% |

**Learns.** After each loop it sees only how unsure the model is, and picks: stop, or loop again. A right answer earns 1 and each loop costs 0.05. After 800 puzzles it got all 400 test puzzles right with 1.62 loops on average. Always using 4 loops gets the same answers for 2.5 times the work.

**Hides the authors from models.** You see who contributed what, and how it turned out. A model that reads the brain gets a view built from a short list of allowed fields, with names cut from the words too. Claims are also put into one house style, so that typography, emoji, stock openers, short forms and ways to write a unit stop pointing to their writer. In a test with seven invented writers, a simple guesser fell from 100% right to 14%, which is chance. Changing every author, time and confidence in the log leaves that view identical, byte for byte.

## Run it

On a Mac, paste this into the Terminal app. It looks at the computer first, says in plain words what is missing, and asks before it downloads anything.

```bash
mkdir -p ~/rls && curl -fsSL https://github.com/CartyChris/Recursive-Latent-Space/archive/main.tar.gz | tar xz -C ~/rls --strip-components 1 && ~/rls/start
```

After that:

```bash
~/rls/start            # Dory 1.0 4B
~/rls/start dory2      # Dory 2.0 4B
~/rls/start small      # only the small model and the truth store, no Python needed
~/rls/start --check    # look at the computer, change nothing
~/rls/start --lan      # also open it from a phone on the same Wi-Fi
```

It needs Node 20, Python 3.10, about 15 GB of free disk and 16 GB of memory. Once a model is loaded, the engine checks that it can follow plain English at 1, 2, 3 and 4 loops, and the Setup tab shows the result.

Dory 2.0 runs on an engine written for this project (`engine/dory2.py`), because Transformers doesn't have it. No code from a model page is run unless you ask for it with `--trust-remote-code`.

A second model, from any server that speaks the OpenAI format:

```bash
RLS_MODEL_URL=http://localhost:11434/v1 RLS_MODEL=qwen3:8b ~/rls/start
```

An agent that reads the brain and adds to it over MCP:

```bash
node ~/rls/server/mcp.mjs --model "qwen3-8b" --provider "local"
```

## What is not true of it

- It does not retrain the looped model. It learns when to stop, and who has been right.
- The engine is tested with small stand-in models, and Dory 2.0's math against NVIDIA's published reference. The real 4B downloads have not been run yet, and neither has the set-up on a Mac. Ouro needs `--trust-remote-code` and is untested.
- Models behind a hosted API do not give out their hidden states, so they can add to the brain and describe a run, but can't be drawn.
- If a person confirms two bad sources, a false claim settles, and it is hard to undo on purpose.
- Whether a source repeats another is the person's word. The app points out shared figures and copied text, and can't find every shared origin.
- Word order and word choice can still hint at a claim's writer, and quotes keep their words.
- The log shows that it was changed. It can't stop someone who controls the computer from starting a new one.

## Tests

```bash
npm test
python engine/test_engine.py
python engine/test_dory2.py
```

The training code is in `train/`. `python train.py 7000 64 1 out.pt 0 3`, then `export.py`, makes the model again in about 8 minutes on 3 processor cores.
