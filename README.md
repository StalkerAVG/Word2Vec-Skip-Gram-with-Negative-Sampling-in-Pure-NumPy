# Word2Vec Skip-Gram with Negative Sampling — Pure NumPy Implementation

Implementation of the Word2Vec Skip-Gram model with Negative Sampling from scratch using only NumPy. No PyTorch, TensorFlow, or other ML frameworks were used for the training procedure.

## Dataset

Trained on **WikiText-2** (~1M tokens). The dataset should be placed in `data/train.txt`.

## Project Structure

```
├── clearing_training_pipeline.ipynb   # Full pipeline with preprocessing, training, checkpointing
├── test.ipynb                         # Evaluation by nearest neighbors
├── count_dict.json                    # Vocabulary with word frequencies and indices
├── data/                              # WikiText-2 dataset (not included)
├── requirements.txt
└── README.md
```

### Checkpoints

Training was done in two phases. Checkpoint files (`W_*.npy`, `W_c_*.npy`) store the embedding matrices at different epochs:

- `W.npy` / `W_c.npy` — End of Phase 1 (epoch 50, fixed learning rate)
- `W_54.npy` ... `W_69.npy` — Phase 2 checkpoints with learning rate decay

## Approach

### Text Preprocessing

- Removed WikiText section headers (`= = Title = =`)
- Stripped punctuation, numbers, and special characters
- Handled contractions (`'s`, `'t`, `s'`)
- Split text into sentences on sentence-ending punctuation
- Filtered single-token sentences (no usable skip-gram pairs)

### Vocabulary & Subsampling

- Built frequency-based vocabulary with word-to-index mapping
- Implemented subsampling of frequent words using the formula from the original paper: `P(keep) = min(1, (sqrt(f/t) + 1) * t/f)` with threshold `t = 0.001`

### Negative Sampling

- Noise distribution: unigram frequencies raised to the 3/4 power (`P(w)^0.75`), following Mikolov et al.
- 5 negative samples per positive context word
- No filtering of positive samples from the negative pool (collision probability is negligible at vocabulary scale; this matches the original C implementation)

### Training Loop

- Context window size: 5
- Embedding dimension: 100
- Loss function: full SGNS objective — `log σ(w·c_pos) + Σ log σ(-w·c_neg)`
- Gradient updates: accumulate `EH` across all context and negative samples before updating the center word vector
- Vectorized inner loop using NumPy broadcasting (matrix operations over all context + negative samples per center word instead of a Python loop, that was used at first)

### Training Phases

**Phase 1 — Fixed learning rate (50 epochs)**
- Learning rate: 0.025 (matches original Word2Vec paper)
- Loss decreased from ~11M to ~4.4M
- Checkpointed final weights

**Phase 2 — Linear learning rate decay (20 epochs)**
- Loaded Phase 1 weights and continued training
- LR decayed linearly from 0.015 to ~0.0001
- Best qualitative results around epoch 10 of this phase (epoch 60 overall)
- At very low learning rates, stochastic noise from negative sampling dominated gradient signal, causing loss to increase

## Results

Nearest neighbor evaluation on the best checkpoint (cosine similarity):

**"king"** → reign, kingdom, henry, lord, emperor, james, kamehameha, viii
**"war"** → world, civil, conflict, outbreak, wars, army, wwii
**"york"** → new, jersey, times, city, virginia, manchester, oakland, knicks

The model successfully captures semantic relationships.

## Setup

```bash
pip install numpy pandas
```

Download WikiText-2 and place `train.txt` in the `data/` directory.

To train from scratch, run all cells in `clearing_training_pipeline.ipynb`.
To evaluate existing checkpoints, run `test.ipynb`.

## Key References

- Mikolov et al., "Distributed Representations of Words and Phrases and their Compositionality" (2013)
- Goldberg & Levy, "word2vec Explained: Deriving Mikolov et al.'s Negative-Sampling Word-Embedding Method" (arXiv:1402.3722)
- Rong, "word2vec Parameter Learning Explained" (arXiv:1411.2738)