# Hidden Loss

![Two simulated brains that both score 12 out of 12, although one has lost 45% of its connections](cover.png)

**[Live demo](https://garima-shalvi.github.io/hidden-loss/)** · **[Paper](paper.pdf)** · **[Video](https://youtu.be/k3_UO3vXzs4)**

A person can get full marks on a memory test while their brain is already damaged. This project uses simulated brains to find out which kind of memory test notices sooner. Made for NeuroQuest 2026.

Open the live demo, or open `index.html` in a browser. It needs no server or install, and the simulation runs live.

## Try it

**Guess which brain is damaged.** Both get every answer right, but the damaged one takes longer.

![The game after the speed test, with taller bars for the damaged brain](speed_test.png)

**Test your own memory.** A one-minute word version, for demonstration only.

![A look-alike question from the word test, where two words fit the same letters](word_test.png)

## Result

Share of brain connections (synapses) lost before each test notices a problem in half of 300 simulated people. Lower is better.

| Test | Connections lost |
|---|---|
| Normal test: count right answers | 53% |
| Look-alike test: tell similar memories apart | 43% |
| Speed test: compare with the person's own first visit | 41% |
| Look-alike and speed tests together | 34% |

![Share of simulated people noticed by each test as connections are lost](figure_detection.png)

**The look-alike test is the hardest to fool.** When healthy people were made 20% slower, the speed test wrongly flagged 43% of them and the look-alike test flagged none. When damage hit some cells harder than others, the normal test noticed half the people at 41% loss, look-alikes at 38%, and both better tests together at 33%.

The speed test also misses brains that cover up damage very well.

This is a computer model, not a medical test.

In the code, the normal, speed and look-alike tests are called `strong`, `faint` and `lure`.

## Reproduce it

Needs Python 3 with NumPy, and gcc.

```
gcc -O3 -march=native -ffast-math -shared -fPIC engine.c -o engine.so -lm
python3 experiment.py 300      # about 5 minutes on 2 cores, writes raw.npz
python3 baseline.py            # first visits, writes base.npz
python3 analyse.py             # tables and results.json
python3 theory.py              # mean-field check
python3 uneven.py              # damage concentrated in 30% of neurons
python3 controls.py            # slow-day and uneven-damage checks
python3 longer.py              # does a longer test help?
```

Shorter-trial check: `STEPS=60 OUT=raw60.npz python3 experiment.py 300`, then `python3 analyse.py short`.

To skip the simulation, run `analyse.py` on the saved `.npz` files. `node check_browser_model.js 100` tests the browser version of the model.

## Files

- `model.py`, `engine.c`: the network, damage, compensation and tests
- `experiment.py`, `baseline.py`: the two groups of 300 people
- `analyse.py`, `theory.py`: detection limits, intervals, robustness, theory
- `uneven.py`, `controls.py`, `longer.py`: attempts to break the main result
- `index.html`: the interactive page, with its own copy of the model in JavaScript
