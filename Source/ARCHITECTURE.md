# Memory-Integrated Knowledge Tracing (MIKT) — Architectural Blueprint

This blueprint defines the phased architecture, data pipeline, baseline Knowledge Tracing (KT) models, and the **Three-Hook Cognitive Memory Interface** (`on_pre_step`, `on_read`, `on_write`) for the **MIKT** project.

---

## 1. Project Organization

```text
MIKT
├── Data/
│   ├── ASSIST2017.csv                # Raw dataset
│   ├── ASSIST2009-10SB.csv                # Raw dataset
│   └── processed/                    # Cached Vocabulary, transition graphs, train/val/test splits
├── Papers/                           # Reference papers (DKT.pdf, DKVMN.pdf, GKT.pdf)
└── Source/
    ├── config.py                     # Hyperparameters & experiment configurations
    ├── data/
    │   ├── dataset.py                # ASSIST2017 preprocessing, sequence chunking, PyTorch Dataset
    │   └── graph_builder.py          # Transition / dependency graph builder for GKT
    ├── memory/
    │   ├── base.py                   # Abstract MemoryModule with 3-hook cognitive lifecycle
    │   ├── no_memory.py              # Phase 1/2a: Pure identity pass-through on all 3 hooks
    │   ├── ebbinghaus.py             # Phase 2b: Ebbinghaus exponential decay (Hook 1: on_pre_step)
    │   ├── wickelgren.py             # Power-law decay (Hook 1: on_pre_step)
    │   ├── act_r.py                  # ACT-R base-level activation (Hook 2: on_read)
    │   ├── minerva2.py               # MINERVA 2 cubic echo retrieval (Hook 2: on_read)
    │   ├── sam.py                    # Search of Associative Memory cue probing (Hook 2: on_read)
    │   ├── tcm.py                    # ATHENA / Temporal Context Model (Hook 2 & 3)
    │   ├── atkinson_shiffrin.py      # Multi-store STS/LTS consolidation (Hook 1 & 3)
    │   ├── craik_lockhart.py         # Levels of processing depth encoding (Hook 3: on_write)
    │   ├── baddeley.py               # Working memory executive load gating (Hook 2 & 3)
    │   └── anderson_synthesis.py     # Neuromathematical structural synthesis (Hook 3: on_write)
    ├── models/
    │   ├── base_kt.py                # Common step-wise cognitive loop for KT architectures
    │   ├── dkt.py                    # Deep Knowledge Tracing (Piech et al., 2015)
    │   ├── dkvmn.py                  # Dynamic Key-Value Memory Networks (Zhang et al., 2017)
    │   └── gkt.py                    # Graph-based Knowledge Tracing (Nakagawa et al., 2019)
    ├── trainers/
    │   ├── metrics.py                # AUC, Accuracy, RMSE, MAE (masked for padded steps)
    │   └── trainer.py                # Unified training, validation, and cross-validation loop
    └── run_experiment.py             # CLI entry point to run (KT Architecture x Memory Module) experiments
```

---

## 2. Data Pipeline

Following standard skill-level KT evaluation:
1. **Filtering & Sorting**:
   - Filter out rows with missing/empty `skill` values.
   - Group by `studentId` and sort chronologically by `startTime` and `action_num`.
   - Filter out sequences with fewer than `min_seq_len` (default `3`) interactions.
2. **Skill Indexing**:
   - Map unique `skill` strings to contiguous IDs `0..C-1` with an explicit step mask tensor `mask_t`.
3. **Temporal & History Metadata (`history_meta`)**:
   - At each step $t$, `history_meta` provides the cognitive context needed by any hook:
     - `delta_t_global`: Elapsed time $\Delta t_t$ since the previous interaction $t-1$ (normalized/scaled in seconds or hours).
     - `delta_t_skill`: Elapsed time since the student last encountered the current skill $c_t$.
     - `lag_buffer`: Recent practice lag times $\{t_{c, j}\}$ for skill $c_t$ (used by ACT-R base-level learning).
     - `rep_count`: Cumulative repetition/rehearsal count $n_{t, c_t}$ (used by Ebbinghaus stability & Atkinson-Shiffrin STS $\rightarrow$ LTS transfer).
     - `depth_signals`: Behavioral processing signals (`timeTaken`, `attemptCount`, `hintCount`, `scaffold`) for Craik-Lockhart and Baddeley working-memory load.
4. **Sequence Chunking & Padding**:
   - Truncate or fold sequences into fixed maximum length $L = 200$ , with an 80/10/10 train/val/test split (and support for cross-validation).

---

## 3. Three-Hook Cognitive Lifecycle Architecture

Every KT step $t$ follows the universal cognitive sequence:
$$\text{Time Elapses } (\text{Hook 1}) \longrightarrow \text{Probe / Retrieve } (\text{Hook 2}) \longrightarrow \text{Predict} \longrightarrow \text{Encode / Consolidate } (\text{Hook 3})$$

By standardizing the latent memory state representation as a tensor $\mathcal{S}_t \in \mathbb{R}^{B \times K \times d_s}$ (where $K=1$ for DKT's hidden state, $K=N$ latent slots for DKVMN, and $K=C$ concept nodes for GKT), every memory module operates cleanly across all three architectures. Unused hooks default to an **identity pass-through**.

```mermaid
flowchart LR
    subgraph StepT["Cognitive Step t"]
        direction LR
        S_prev["State 𝒮_{t-1}"] --> H1["Hook 1: on_pre_step\n(Passive Temporal Decay)\n𝒮_t^- = on_pre_step(𝒮_{t-1}, Δt_t, meta)"]
        H1 --> H2["Hook 2: on_read\n(Probe / Retrieve)\nr_t, logit_bias = on_read(q_t, 𝒮_t^-, w_t, meta)"]
        H2 --> Pred["Predict Mastery\nŷ_t = Predict(r_t, q_t) + logit_bias"]
        H1 --> H3["Hook 3: on_write\n(Encode / Consolidate)\n𝒮_t = on_write(𝒮_t^-, x_t, w_t, Δt_t, meta, default_update_fn)"]
        H3 --> S_next["State 𝒮_t"]
    end
```

### Abstract Base Class: `MemoryModule` (`Source/memory/base.py`)

```python
class MemoryModule(nn.Module):
    """
    Three-hook cognitive memory interface for Knowledge Tracing architectures.
    State S has unified shape [B, K, D] across architectures:
      - DKT:   K = 1, D = d_h (or tuple (h, c) each [B, 1, d_h])
      - DKVMN: K = N (latent memory slots), D = d_v
      - GKT:   K = C (concept graph nodes), D = d_h
    Unused hooks default to identity pass-throughs.
    """

    def init_state(self, base_state: torch.Tensor) -> Any:
        """Optional wrapper to initialize auxiliary state (e.g., STS/LTS split or TCM context)."""
        return base_state

    def on_pre_step(
        self,
        state: torch.Tensor,
        delta_t: torch.Tensor,
        history_meta: dict,
    ) -> torch.Tensor:
        """
        Hook 1: Passive temporal decay between t-1 and t before observing question q_t.
        Default: Identity pass-through (returns state unchanged).
        """
        return state

    def on_read(
        self,
        query: torch.Tensor,
        state: torch.Tensor,
        weights: torch.Tensor,
        history_meta: dict,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Hook 2: Cognitive cue-probing, echo retrieval, or activation bias during retrieval.
        Args:
            query:        [B, D_q] target skill/question probe embedding q_t
            state:        [B, K, D] pre-step decayed state S_t^-
            weights:      [B, K] addressing/attention weights w_t over the K slots
            history_meta: step metadata (lag_buffer, context, etc.)
        Returns:
            read_vector:  [B, D] retrieved memory summary r_t
            logit_bias:   Optional [B, 1] additive activation bias (e.g., ACT-R B_c)
        Default: Standard weighted sum r_t = sum_i w_t(i) * S_t^-(i), logit_bias = None.
        """
        read_vector = torch.bmm(weights.unsqueeze(1), state).squeeze(1)
        return read_vector, None

    def on_write(
        self,
        state_pre: torch.Tensor,
        interaction_emb: torch.Tensor,
        weights: torch.Tensor,
        delta_t: torch.Tensor,
        history_meta: dict,
        default_write_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """
        Hook 3: Memory encoding, interference, and consolidation after observing (q_t, r_t).
        Default: Delegates to the KT architecture's native state update `default_write_fn`.
        """
        return default_write_fn(state_pre, interaction_emb, weights)
```

---

## 4. How the Three Hooks Slot into Each KT Architecture

To guarantee that **Hook 1** decays $\mathcal{S}_{t-1}$ over $\Delta t_t$, **Hook 2** probes $\mathcal{S}_t^-$ with the target question $\mathbf{q}_t$, and **Hook 3** encodes the observed interaction $\mathbf{x}_t = (q_t, r_t)$ into $\mathcal{S}_t$, all three KT architectures execute a unified step-by-step recurrence over $t = 1 \dots L$:

### 4.1 Deep Knowledge Tracing (`DKT`)
- **State Representation**: $\mathcal{S}_{t-1} = \mathbf{h}_{t-1} \in \mathbb{R}^{B \times 1 \times d_h}$ (and cell state $\mathbf{c}_{t-1}$ for LSTM, or baseline prior $\mathbf{h}_0 = \mathbf{0}$).
- **Step $t$ Execution**:
  1. **Hook 1 (`on_pre_step`)**: Applies passive decay to $\mathbf{h}_{t-1}$ (and $\mathbf{c}_{t-1}$) using $\Delta t_t$:
     $$\mathbf{h}_t^- = \text{memory.on\_pre\_step}(\mathbf{h}_{t-1}, \Delta t_t, \text{meta}_t)$$
  2. **Hook 2 (`on_read`)**: With $K=1$ and $w_t = [1.0]$, queries $\mathbf{h}_t^-$ using the target skill embedding $\mathbf{q}_t \in \mathbb{R}^{B \times d_q}$:
     $$\mathbf{r}_t, b_{\text{act}} = \text{memory.on\_read}(\mathbf{q}_t, \mathbf{h}_t^-, w_t=\mathbf{1}, \text{meta}_t)$$
  3. **Predict**: Projects $\mathbf{r}_t$ to skill logits and gathers target skill $q_t$ (matching standard DKT when `NoMemory` is used):
     $$\hat{y}_t = \sigma\left((\mathbf{W}_y \text{Dropout}(\mathbf{r}_t) + \mathbf{b}_y)[q_t] + b_{\text{act}}\right)$$
  4. **Hook 3 (`on_write`)**: Updates state from $\mathbf{h}_t^-$ given interaction embedding $\mathbf{x}_t = \text{Emb}(q_t + r_t \cdot C)$:
     $$\mathbf{h}_t = \text{memory.on\_write}(\mathbf{h}_t^-, \mathbf{x}_t, w_t=\mathbf{1}, \Delta t_t, \text{meta}_t, \text{default\_write\_fn}=\text{RNNCell})$$

> [!NOTE]
> In standard DKT (Piech et al., 2015), step $t-1$'s hidden state $\mathbf{h}_{t-1}$ predicts step $t$'s skill $q_t$, and then $\mathbf{h}_{t-1}$ is updated with $(q_t, r_t)$ to form $\mathbf{h}_t$. Framing step $t$ as `pre_step(h_{t-1}) -> on_read(q_t, h_t^-) -> predict(q_t) -> on_write(h_t^-, x_t)` makes DKT's step lifecycle 100% aligned with DKVMN and GKT!

### 4.2 Dynamic Key-Value Memory Networks (`DKVMN`)
- **State Representation**: Dynamic value matrix $\mathcal{S}_{t-1} = \mathbf{M}_{t-1}^v \in \mathbb{R}^{B \times N \times d_v}$ with static key matrix $\mathbf{M}^k \in \mathbb{R}^{N \times d_k}$ and learnable initial prior $\mathbf{M}_0^v$.
- **Step $t$ Execution**:
  1. **Hook 1 (`on_pre_step`)**: Attenuates $\mathbf{M}_{t-1}^v$ toward the baseline prior $\mathbf{M}_0^v$:
     $$\mathbf{M}_t^{v,-} = \mathbf{M}_0^v + \text{memory.on\_pre\_step}(\mathbf{M}_{t-1}^v - \mathbf{M}_0^v, \Delta t_t, \text{meta}_t)$$
  2. **Addressing & Hook 2 (`on_read`)**: Computes correlation weights $w_t(i) = \text{Softmax}(\mathbf{q}_t^\top \mathbf{M}^k(i))$ and calls `on_read`:
     $$\mathbf{r}_t, b_{\text{act}} = \text{memory.on\_read}(\mathbf{q}_t, \mathbf{M}_t^{v,-}, \mathbf{w}_t, \text{meta}_t)$$
  3. **Predict**:
     $$\mathbf{f}_t = \tanh(\mathbf{W}_1 [\mathbf{r}_t \oplus \mathbf{q}_t] + \mathbf{b}_1), \quad \hat{y}_t = \sigma(\mathbf{W}_2 \mathbf{f}_t + b_2 + b_{\text{act}})$$
  4. **Hook 3 (`on_write`)**: Wraps the Erase-Add update with interaction value embedding $\mathbf{v}_t$:
     $$\text{default\_write}(\mathbf{M}_t^{v,-}, \mathbf{v}_t, \mathbf{w}_t) = \mathbf{M}_t^{v,-} \odot (\mathbf{1} - \mathbf{w}_t^\top \mathbf{e}_t) + \mathbf{w}_t^\top \mathbf{a}_t$$

### 4.3 Graph-based Knowledge Tracing (`GKT`)
- **State Representation**: Concept node hidden states $\mathcal{S}_{t-1} = \mathbf{H}_{t-1} \in \mathbb{R}^{B \times C \times d_h}$ over the transition graph $\mathbf{A} \in \mathbb{R}^{C \times C}$.
- **Step $t$ Execution**:
  1. **Hook 1 (`on_pre_step`)**: Attenuates all concept node states $\mathbf{H}_{t-1}$ over elapsed time $\Delta t_t$:
     $$\mathbf{H}_t^- = \text{memory.on\_pre\_step}(\mathbf{H}_{t-1}, \Delta t_t, \text{meta}_t)$$
  2. **Hook 2 (`on_read`)**: Using neighborhood addressing weights $\mathbf{w}_t$ centered on target concept $c_t$ (one-hot at $c_t$ or normalized graph neighborhood $\mathbf{A}_{c_t, :}$), retrieves target/neighborhood representation:
     $$\mathbf{r}_t, b_{\text{act}} = \text{memory.on\_read}(\mathbf{q}_{c_t}, \mathbf{H}_t^-, \mathbf{w}_t, \text{meta}_t)$$
  3. **Predict**:
     $$\hat{y}_t = \sigma(\mathbf{W}_p \mathbf{r}_t + b_p + b_{\text{act}})$$
  4. **Hook 3 (`on_write`)**: Wraps the GKT self/neighbor message-passing ($f_{\text{self}}, f_{\text{in}}, f_{\text{out}}$) and GRU update:
     $$\mathbf{H}_t = \text{memory.on\_write}(\mathbf{H}_t^-, \mathbf{x}_t, \mathbf{w}_t, \Delta t_t, \text{meta}_t, \text{default\_write\_fn}=\text{GKT\_GNN\_GRU})$$

---

## 5. Mathematical Formulations of Memory Modules Across the 3 Hooks

| Memory Module | Active Hook(s) | Mathematical Mechanism |
| :--- | :---: | :--- |
| **`NoMemory`** (Phase 1 / 2a) | None (Identity) | All 3 hooks act as exact pass-throughs. Guarantees mathematical equivalence with original DKT, DKVMN, and GKT papers. |
| **`Ebbinghaus`** (Phase 2b) | **Hook 1** (`on_pre_step`) | $\mathcal{S}_t^- = \mathcal{S}_{t-1} \odot \exp(-\Delta t_t / S_k)$, where slot stability $S_k = \text{Softplus}(\mathbf{W}_s \mathcal{S}_{t-1} + b_s)$ is learned per slot (and optionally scaled by repetition count). |
| **`Wickelgren`** | **Hook 1** (`on_pre_step`) | Power-law trace decay: $\mathcal{S}_t^- = \mathcal{S}_{t-1} \odot (1 + \beta \Delta t_t)^{-\psi}$ with learnable rate $\beta > 0$ and power exponent $\psi > 0$. |
| **`AtkinsonShiffrin`** | **Hook 1 & Hook 3** (`on_pre_step`, `on_write`) | Splits state into fast-decaying $\mathcal{S}^{\text{STS}}$ and slow-decaying $\mathcal{S}^{\text{LTS}}$. Hook 1 decays $\mathcal{S}^{\text{STS}}$ rapidly; Hook 3 encodes into $\mathcal{S}^{\text{STS}}$ and consolidates a rehearsal-gated fraction into $\mathcal{S}^{\text{LTS}}$: $\mathcal{S}_t^{\text{LTS}} = \mathcal{S}_{t-1}^{\text{LTS}} + \mathbf{w}_t \odot \sigma(\mathbf{W}_c [\mathcal{S}_t^{\text{STS}}; \mathbf{x}_t]) \odot \tanh(\mathbf{W}_a \mathbf{x}_t)$. |
| **`CraikLockhart`** | **Hook 3** (`on_write`) | Levels of Processing: computes processing depth $d_{\text{proc}, t} = \sigma(\mathbf{w}_d^\top [\text{timeTaken}_t, \text{hints}_t, \text{attempts}_t])$ from `history_meta` to gate encoding strength and slow subsequent decay. |
| **`Baddeley`** | **Hook 2 & Hook 3** (`on_read`, `on_write`) | Working Memory Central Executive: tracks concurrent skill switching load in a capacity-limited phonological/visuospatial buffer, modulating attentional focus on `on_read` and bounding encoding on `on_write`. |
| **`MINERVA2`** | **Hook 2** (`on_read`) | Parallel cubic echo retrieval: replaces linear attention with $\mathbf{r}_t = \sum_{i=1}^K \left(\frac{\mathbf{q}_t \cdot \mathcal{S}_t^-(i)}{\|\mathbf{q}_t\| \|\mathcal{S}_t^-(i)\|}\right)^3 \mathcal{S}_t^-(i)$. |
| **`SAM`** | **Hook 2** (`on_read`) | Modulates addressing weights $\mathbf{w}_t(i)$ via a learned context-item-inter-item association product $S(\text{Context}_t, \mathbf{q}_t, \mathcal{S}_t^-(i))$ before reading. |
| **`ACTR`** | **Hook 2** (`on_read`) | Base-level learning activation $B_c = \ln\left(\sum_j t_{c,j}^{-d}\right)$ computed from `history_meta["lag_buffer"]`, injected as `logit_bias` or a read-vector gate. |
| **`TCM` (ATHENA)** | **Hook 2 & Hook 3** | Maintains drifting temporal context $\mathbf{c}_t = \rho \mathbf{c}_{t-1} + \sqrt{1 - \rho^2}\mathbf{c}^{\text{IN}}$, augmenting $\mathbf{q}_t$ during `on_read` and binding context during `on_write`. |
| **`AndersonSynthesis`** | **Hook 3** (`on_write`) | Neuromathematical synthesis: controls information integration rate via a differential update gate bounded by current working-memory cognitive load. |

---

## 6. Phased Implementation Plan

- **Phase 1 — Baseline KT Models & Three-Hook Infrastructure**:
  1. Verify/configure Python environment (`torch`, `numpy`, `pandas`, `scikit-learn`).
  2. Implement `Source/data/dataset.py` and `Source/data/graph_builder.py` on [ASSIST2017.csv](file:///C:/Users/Parker/PycharmProjects/MIKT/Data/ASSIST2017.csv) (extracting sequences, $\Delta t_t$, and `history_meta`).
  3. Implement `MemoryModule` base class (`Source/memory/base.py`) and `NoMemory` (`Source/memory/no_memory.py`).
  4. Implement step-wise `DKT`, `DKVMN`, and `GKT` in `Source/models/` wired with `on_pre_step`, `on_read`, and `on_write`.
  5. Implement `Source/trainers/trainer.py` and verify baseline metrics (AUC, Accuracy, RMSE) for all 3 architectures with `NoMemory`.
- **Phase 2 — Ebbinghaus Forgetting Integration (`Hook 1: on_pre_step`)**:
  1. Implement `EbbinghausMemory` in `Source/memory/ebbinghaus.py` ($\mathcal{S}_t^- = \mathcal{S}_{t-1} \odot \exp(-\Delta t_t / S_k)$, $S_k = \text{Softplus}(\mathbf{W}_s \mathcal{S}_{t-1} + b_s)$).
  2. Benchmark `(DKT, DKVMN, GKT) × (NoMemory, Ebbinghaus)` and compare performance.
- **Phase 3 — Multi-Store, Retrieval & Consolidation Memory Models (`Hooks 1, 2, 3`)**:
  1. Implement the remaining memory modules (`AtkinsonShiffrin`, `CraikLockhart`, `Baddeley`, and optional extensions `Wickelgren`, `MINERVA2`, `SAM`, `ACTR`, `TCM`, `AndersonSynthesis`).
  2. Execute the full comparative experiment matrix and generate evaluation summaries.
