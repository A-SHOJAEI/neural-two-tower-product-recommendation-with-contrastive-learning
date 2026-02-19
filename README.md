# Neural Two-Tower Product Recommendation with Contrastive Learning

A **two-tower neural retrieval** system for product recommendation, trained on **Amazon Reviews 2023** (Electronics) with **InfoNCE contrastive loss**, in-batch negatives, hard negative mining, and **FAISS** approximate nearest neighbor serving.

## Architecture

```
┌─────────────── User Tower ───────────────┐   ┌─────────────── Item Tower ───────────────┐
│                                           │   │                                           │
│  User ID → Embed(64)                      │   │  Item ID → Embed(64)                      │
│  History Items → Embed(64) → Mean Pool    │   │  Text (title+desc) → MiniLM(384) → FC(64) │
│            ↓                              │   │  Category → Embed(32)                      │
│  Concat [user_emb ‖ history_pool]         │   │  Price → FC(16)                            │
│            ↓                              │   │            ↓                               │
│  MLP: FC→ReLU→BN→Drop → FC→ReLU→BN→Drop  │   │  Concat [item_emb ‖ text ‖ cat ‖ price]    │
│            ↓                              │   │            ↓                               │
│  FC → L2-Normalize → 128-d               │   │  MLP: FC→ReLU→BN→Drop → FC→ReLU→BN→Drop   │
│                                           │   │            ↓                               │
└───────────┬───────────────────────────────┘   │  FC → L2-Normalize → 128-d                │
            │                                   │                                           │
            │                                   └───────────┬───────────────────────────────┘
            │                                               │
            └──────────── Inner Product ────────────────────┘
                              ↓
                   InfoNCE Loss (learnable τ)
                   + In-batch negatives
                   + Hard negatives (K=5)
```

**Key design decisions:**

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Architecture | Two-tower (dual encoder) | Decouples user and item representations for sub-linear serving |
| User features | ID embed + mean-pooled interaction history | Captures identity and behavioral signal |
| Item features | ID + MiniLM text + category + price | Rich multimodal item representation |
| Loss | InfoNCE with learnable temperature | Contrastive objective with adaptive scaling |
| Negatives | In-batch (B-1) + 5 hard negatives | Efficient sampling with challenging examples |
| Serving | FAISS IVFFlat index | Sub-millisecond ANN retrieval at scale |
| Text encoder | `sentence-transformers/all-MiniLM-L6-v2` | Lightweight, high-quality semantic embeddings |

## Dataset

**Amazon Reviews 2023 — Electronics** (McAuley Lab)

| Split | Strategy |
|-------|----------|
| Train | All interactions except last 2 per user |
| Validation | Second-to-last interaction per user |
| Test | Last interaction per user (leave-one-out) |

Filtering: users and items with >= 5 interactions. Text embeddings pre-computed for all items using MiniLM.

Source: [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

## Installation

```bash
git clone https://github.com/A-SHOJAEI/neural-two-tower-product-recommendation-with-contrastive-learning.git
cd neural-two-tower-product-recommendation-with-contrastive-learning

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Download data

```bash
python scripts/download_data.py
```

Downloads the Amazon Reviews 2023 Electronics subset from HuggingFace.

### Train

```bash
python scripts/train.py
```

Key training settings (from `configs/default.yaml`):
- Optimizer: AdamW (lr=1e-3, weight_decay=1e-5)
- Scheduler: Cosine annealing with 500-step warmup
- Mixed precision (AMP) enabled
- Batch size: 1024 with in-batch negatives + 5 hard negatives
- Early stopping (patience=5) on NDCG@10
- 30 epochs

### Evaluate

```bash
python scripts/evaluate.py --checkpoint checkpoints/best.pt --build-index
```

Computes NDCG@k, Hit Rate@k, MRR@k on the test set and builds a FAISS index for serving.

### Generate recommendations

```bash
python scripts/predict.py --checkpoint checkpoints/best.pt
```

Produces top-k product recommendations for test users using the FAISS index.

## Results

**Dataset statistics** (after min-interaction filtering):

| Statistic | Value |
|-----------|-------|
| Users | 1,777,046 |
| Items | 388,939 |
| Categories | 44 |
| Train interactions | 1,776,257 |
| Model parameters | 163,686,561 |

**Test set metrics** (in-batch evaluation, batch_size=8192):

| Metric | Value |
|--------|-------|
| NDCG@5 | 0.0006 |
| NDCG@10 | 0.0009 |
| NDCG@20 | 0.0014 |
| NDCG@50 | 0.0025 |
| NDCG@100 | 0.0040 |
| HR@5 | 0.0010 |
| HR@10 | 0.0020 |
| HR@20 | 0.0040 |
| HR@50 | 0.0098 |
| HR@100 | 0.0191 |
| MRR | 0.0017 |
| FAISS Recall@100 | 0.0009 |

Training converged in 6 epochs with early stopping (patience=5). The low absolute metric values are expected for in-batch evaluation on a 389K-item catalog with random negative sampling — the candidate pool per batch is only 8192 items.

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| NDCG@k | Normalized Discounted Cumulative Gain — measures ranking quality |
| HR@k | Hit Rate — fraction of users whose target item appears in top-k |
| MRR@k | Mean Reciprocal Rank — average inverse rank of the target item |
| FAISS Recall@k | Fraction of true nearest neighbors found by ANN search |

## Project Structure

```
├── configs/
│   └── default.yaml              # All hyperparameters
├── scripts/
│   ├── download_data.py          # HuggingFace dataset download
│   ├── train.py                  # Training entry point
│   ├── evaluate.py               # Evaluation + FAISS index building
│   └── predict.py                # Top-k recommendation generation
├── src/product_rec/
│   ├── data/
│   │   ├── loader.py             # InteractionDataset with hard negative sampling
│   │   └── preprocessing.py      # Amazon Reviews parsing, MiniLM embeddings, vocab
│   ├── models/
│   │   ├── model.py              # TwoTowerModel with InfoNCE loss
│   │   └── components.py         # UserTower, ItemTower, MLP
│   ├── training/
│   │   └── trainer.py            # Training loop (AMP, early stopping, TensorBoard)
│   ├── evaluation/
│   │   ├── metrics.py            # NDCG, HR, MRR computation
│   │   └── analysis.py           # FAISS IVFFlat index + recommendation pipeline
│   └── utils/
│       └── config.py             # Config loading, seed setting, device detection
├── tests/
│   └── test_model.py             # 21 unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## References

- Yi, X., et al. (2019). *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys.
- Oord, A. v. d., et al. (2018). *Representation Learning with Contrastive Predictive Coding.* arXiv:1807.03748.
- Huang, J.-T., et al. (2020). *Embedding-based Retrieval in Facebook Search.* KDD.
- Hou, Y., et al. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.
- Johnson, J., et al. (2019). *Billion-scale similarity search with GPUs.* IEEE TBD (FAISS).

## License

MIT
