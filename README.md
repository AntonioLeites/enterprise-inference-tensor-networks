# Beyond Prediction: Tensor Networks for Enterprise Inference

Companion code for a LinkedIn article series on what comes *after* predictive AI
for enterprise tabular data — and why exact probabilistic inference over a real
business graph is a problem of **topology**, not just modeling.

The series argues a simple thesis in three movements:

1. **Tabular Foundation Models solved prediction, not inference.** Models like
   TabPFN and SAP RPT-1 give fast, high-quality predictions — but they are not
   explicit representations of the joint distribution, so they cannot answer
   arbitrary "what if X, given Y, with Z missing?" questions.
2. **Tensor networks can answer those questions exactly — at a price.** That
   price is paid in topology: exact inference is exponential in the *treewidth*
   of the graph, and real business graphs are full of cycles.
3. **The toy model.** Code that demonstrates the full spine — Knowledge Graph →
   probabilistic factors → tensor network → exact inference — validated against
   brute force, and shows exactly where the cost wall appears.

Each notebook is self-contained, runs end to end, and is validated against a
brute-force ground truth wherever an exact answer exists. No hand-waving.

---

## The series

| Part | Article | Code |
|------|---------|------|
| 1 | [*Tabular Foundation Models Solved Prediction. What About Inference?*](https://www.linkedin.com/pulse/tabular-foundation-models-solved-prediction-what-inference-leites-yenge/) | [`part1-prediction-vs-inference/`](part1-prediction-vs-inference/) |
| 2 | [*The Price of Exactness: Tensor Networks Meet the Knowledge Graph*](https://www.linkedin.com/pulse/price-exactness-tensor-networks-meet-knowledge-graph-antonio-leites-iwx3f/) | *(theory — the proof is in Part 3)* |
| 3 | *The Toy Model* | [`part3-toy-model/`](part3-toy-model/) |

*(Part 3's article link will be added when published.)*

---

## What each notebook shows

### Part 1 — `mps_demo.ipynb`
The intuition behind Matrix Product States (MPS): why a state with structure is
compressible and a random one is not.
- The GHZ state as an **exact** MPS with bond dimension 2.
- TT-SVD compression of a physical ground state vs. a random state, making the
  **area law** visible in the Schmidt spectrum — the reason tensor networks
  work at all.

### Part 3 — `part3_toy_model.ipynb`
The full pipeline, end to end, on a six-node toy supply-chain graph:
- A Knowledge Graph with business variables and hand-specified probabilistic
  factors.
- The factor graph **is** the tensor network — contraction as exact inference.
- The planner's query from Part 1, answered exactly and **validated against
  brute-force enumeration to machine precision**.
- One innocent business fact closes a cycle; the treewidth rises from 1 to 2 and
  the contraction cost follows the Markov–Shi bound exactly.
- The **tree decomposition** (Route A) recovers exactness — the super-node is
  found automatically.
- A synthetic scaling experiment where the exponential treewidth wall appears
  in the data, exactly where the theorem says it should.

**Deliberately out of scope:** the Tabular Foundation Model. In the full
architecture the TFM provides the feature map from messy real data to the tensor
indices; here, factors are hand-specified. These notebooks prove the *spine* of
the architecture, not the learned front-end.

---

## Running the notebooks

```bash
git clone https://github.com/AntonioLeites/enterprise-inference-tensor-networks.git
cd enterprise-inference-tensor-networks
pip install -r requirements.txt
jupyter notebook
```

Everything is pure NumPy / SciPy / NetworkX with Matplotlib for the figures — no
GPUs, no exotic dependencies. Each notebook runs in seconds on a laptop.

---

## A note on scope

This is **a blueprint, not a benchmark.** The notebooks demonstrate that the
mathematics works and measure what it costs. They do **not** claim that this
approach beats a strong Tabular Foundation Model or a probabilistic Graph Neural
Network on real predictive tasks — as of today, that comparative benchmark does
not exist. The interesting questions are open, and the code is here so you can
check the claims yourself.

## License

MIT — see [LICENSE](LICENSE).
