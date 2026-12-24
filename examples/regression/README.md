# Node graph learning demo

`NodeGraphLearningDemo.py` learns a directed graph over continuous variables with Tsetlin Machines, and compares it
with the true graph of synthetic data.

Every variable x_j gets its own regression TM (TM_j), which predicts x_j from all the other variables. If TM_j needs
x_i to predict well, the graph gets the edge i -> j. The method is implemented in
[`tmu.models.graph.TMNodeGraph`](../../tmu/models/graph/node_graph.py).

## Running the demo

Install TMU from this branch first, since the demo needs its C code. From the root of the repository:

```bash
pip install -e .
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py
```

A message that `pycuda` is missing can be ignored: this method runs on the CPU only.

More examples:

```bash
# additive nonlinear data, 30 epochs
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --sem gp-add --epochs 30

# linear data: use --strength raw, see "Edge directions"
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --sem linear --strength raw

# without the cycle penalty
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --feedback online

# measure the edges by shuffling variables
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --feedback shuffle

# the same, with the cycle penalty
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --feedback cycle_shuffle
```

## Reading the output

After every epoch, and for the final graph, the demo logs a line such as:

```
final graph: 57 edges (skeleton TP 19 FP 18 FN 1; direction right 3 both 16 wrong 0; SHD 35; moral TP 25 FP 12 FN 1 F1 0.79)
```

| Term | Meaning |
|---|---|
| skeleton TP | true connections found, ignoring their direction |
| skeleton FP | connections that are not in the true graph |
| skeleton FN | true connections that were missed |
| direction right / both / wrong | found connections that point the right way, both ways, or the wrong way |
| moral TP / FP / FN / F1 | the same counts against the moral graph: the true connections plus a link between every two parents of the same child, ignoring directions. This is what "which variables does x_j need" can recover, so a co-parent link is correct here but a skeleton FP. On dense graphs the moral graph links most pairs, so compare F1 with that of connecting everything |
| SHD | structural Hamming distance: variable pairs whose edge is missing, extra, reversed or found both ways. Lower is better, 0 is a perfect graph |

The final graph has the same edges as the last epoch's line: none are deleted after training.

### Comparison with PC

After training, the demo also runs the PC algorithm from the [causal-learn](https://github.com/py-why/causal-learn)
package on the same training data (`pip install causal-learn`). PC uses
no Tsetlin Machine: it removes the link between two variables if they are independent given some of the others.

| Line | Meaning |
|---|---|
| directions that conditional independence can determine | the most edges PC could direct with unlimited data. The directions of the others need an extra assumption, such as equal noise variance or nonlinear relations |
| PC graph | PC's score. `open` means that the link was found without a direction, and it counts as an error in SHD |
| only PC | true links that the data does show and the TMs missed |
| neither | true links that both missed, probably too weak for this number of samples |

PC looks for the true connections, not the moral graph, so compare it with the skeleton counts. Its test assumes linear
Gaussian data, so on nonlinear data a link that PC misses may still be recoverable.

## How it works

**1. Edge strength W.** On every training sample, TM_j's error is compared with the error it would have if the literals
of x_i were ignored. The average relative rise over the epoch is `W[i, j]`: a value of 0.30 means that the error rises
by about 30% without x_i.

**2. Drop probability P.** Every edge has a drop probability, which starts at 0 and changes on every sample where x_i is
tested (g is the relative rise on that sample):

```
P[i, j] += gradient_lr / samples * (min_gain - g)
```

An edge that does not lower the error by more than `min_gain` is gradually closed. While the edges are tested,
variables are also hidden at random with probability P, so that two variables with the same information are not both
judged unneeded.

**3. Feedback.** With probability P, Type Ia feedback does not reinforce the literals of x_i in TM_j, and Type II
feedback on them is skipped. They then leave the clauses through Type Ib feedback.

**4. Cycles** (`--feedback cycle` and `cycle_shuffle`). An edge on a cycle is compared with the way back, which is as strong as its weakest
edge. A penalty C builds up on the edge if it is the weaker one, and the feedback uses `max(P, C)`:

```
C[i, j] += cycle_lr * (way_back - W[i, j]) / (way_back + W[i, j])
```

With `--cycle_decay`, C falls by `cycle_lr` per epoch once there is no way back any more, so an edge that was closed by
mistake can return. It is off by default: it finds more true edges in dense graphs, but adds false ones in sparse graphs.

**5. Shuffling** (`--feedback shuffle` and `cycle_shuffle`). P is learned as in step 2, but g is measured by giving x_i its value from a random
training sample, instead of ignoring its literals. A small random group of other variables, at most a share `shuffle_q`
of them, is shuffled at the same time. `shuffle` has no cycle penalty; `cycle_shuffle` adds the one of step 4, computed from the
shuffled W.

**6. Final graph.** An edge is kept if P and C are below 0.5 and TM_j still uses x_i. No edge is
deleted to break cycles, so the graph may have some with every feedback; `cycle` and `cycle_shuffle` only discourage them during training.
For a DAG, call `break_cycles(tm.strength_, tm.edges_)`, which removes the weakest edge on a cycle until none is left.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--sem` | `mlp` | how a variable depends on its parents: `linear`, `gp-add`, `mim`, `mlp` or `gp` |
| `--d`, `--n` | 20, 1000 | number of variables and of training samples |
| `--edges_per_node` | 4 | density of the true graph: the average number of parents per variable, at most (d - 1) / 2 |
| `--epochs` | 100 | training epochs |
| `--feedback` | `cycle` | `online`: learn P; `cycle`: P and the cycle penalty; `shuffle`: learn P by shuffling variables; `cycle_shuffle`: `shuffle` and the cycle penalty. The graph may have cycles with all of them |
| `--strength` | `ratio` | how edge directions are compared, see below |
| `--min_gain` | 0.05 | relative error rise an edge must be worth. Lower finds weaker edges, but adds false ones |
| `--gradient_lr` | 1.0 | step size of P |
| `--cycle_lr` | 0.2 | with `cycle` and `cycle_shuffle`: step size of the cycle penalty |
| `--cycle_decay` | off | with `cycle` and `cycle_shuffle`: let the cycle penalty fall again, see step 4. For dense graphs, together with `--min_gain 0.01` |
| `--shuffle_q` | 0.03 | with `shuffle` and `cycle_shuffle`: largest share of the other variables shuffled at the same time |
| `--s` | 1.0 | TM specificity. Keep it low: literals of closed edges only leave through Type Ib feedback |
| `--no-bipolar` | off | use positive clauses only. Not recommended, since every variable then tends to look needed |
| `--standardize` | off | scale every variable to variance 1. Do not combine it with `--strength raw` |

`--help` lists all options.

## Edge directions

- **`ratio`** compares relative error rises, so it does not depend on the units of the variables. It finds directions
  from the nonlinearity of the relations and **cannot find them in linear Gaussian data**.
- **`raw`** compares absolute error rises. It also works on linear data, but **assumes that all variables have equal
  noise variance**. That holds for the data in this demo, and may not hold for real data.

## Results

20 variables, 20 true edges, 1000 training samples, `--feedback cycle`, averages over seeds 1 to 3:

| Data | Strength | Correct | Reversed | False | Missed | SHD |
|---|---|---|---|---|---|---|
| gp-add | ratio | 18.7 | 0.3 | 0.7 | 1.0 | 2.0 |
| gp | ratio | 17.3 | 0.3 | 1.0 | 2.3 | 3.7 |
| linear | raw | 17.7 | 1.7 | 3.7 | 0.7 | 6.0 |
| mlp | ratio | 13.3 | 1.0 | 2.7 | 5.7 | 9.3 |

These runs use `--edges_per_node 1`, 30 epochs and `--gradient_lr 2`, which differ from the defaults. To reproduce one of them:

```bash
PYTHONPATH=. python3 examples/regression/NodeGraphLearningDemo.py --sem gp-add --seed 2 --edges_per_node 1 --epochs 30 --gradient_lr 2
```

Three seeds is a small sample, so small differences between rows should not be over-interpreted.

## Known limitations

- **Weak parents are often missed** when the same variable also has a strong parent. This is most visible on `mlp`
  data, where some true edges also have almost no measurable effect.
- **False edges between co-parents:** two variables with a common child can be connected by mistake, mostly on linear
  data.
- **A wrong direction can win** when both directions of an edge have a similar strength.
- **Many edges are found in both directions** with `--feedback shuffle`, since each direction is judged on its own.

## Using it on your own data

```python
from tmu.models.graph import TMNodeGraph

tm = TMNodeGraph(number_of_clauses=100, T=500, s=1.0, max_included_literals=32, feedback="cycle", seed=42)
for epoch in range(30):
    tm.fit(X)              # X: (samples, variables), continuous values

tm.graph_                  # graph_[i, j] = 1 for the edge i -> j
tm.strength_               # W, the edge strengths
tm.predict(X_new)          # each variable predicted from the others
```

`fit` holds out a third of `X` for the validation error, unless you pass `X_val`.
