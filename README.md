# Multi-Depth Connectors for Frozen Vision–Language Models

When a model answers a question about an image, does it help to give the language model visual features from several layers of the image encoder? This project compares three ways to connect a frozen [SigLIP image encoder](https://huggingface.co/google/siglip-base-patch16-224) to a frozen [Qwen2.5-0.5B language model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Only the connector is trained, and the three connectors are within **0.321%** of one another in trainable parameters.

**What we found.** The multi-depth connector had the lowest validation loss and the highest fine-grained visual score by **0.10 percentage points** over the two-layer MLP. The MLP scored **1.71 points higher overall**. The cross-attention resampler trained fastest and had the lowest held-out score.

![Grouped bars comparing the three connectors on fine-grained visual questions, high-level reasoning questions, and the full test split](docs/figures/accuracy-comparison.png)

## How the connectors work

SigLIP splits the image into patches and represents each patch as a vector. The connector turns those vectors into visual tokens that Qwen can read alongside the question. The language model then generates the answer.

![Diagram of a frozen SigLIP encoder feeding a trainable connector and a frozen Qwen model, with the question entering Qwen directly](docs/figures/connector-workflow.png)

| Connector | Visual features it reads | Visual tokens sent to Qwen | Trainable parameters |
| --- | --- | ---: | ---: |
| Two-layer MLP | Final SigLIP layer, projected patch by patch | 196 | 6,327,896 |
| Cross-attention resampler | Final SigLIP layer, summarized by 64 learned queries | 64 | 6,348,224 |
| Multi-depth connector | Layers 4, 8, and 12, weighted by a learned gate for each patch and then projected | 196 | 6,337,595 |

The runs use the same frozen backbones, data splits, seed, and three-epoch schedule. The parameter budget is matched, while the number of visual tokens and the shape of the projection layers vary.

## Held-out results

The test split includes 3,017 image–question pairs. The project evaluator averages per-question scores using choice matching for multiple-choice questions and normalized answer matching or annotator-based partial credit for open-ended questions.

| Connector | Fine-grained visual (1,726) | High-level reasoning (1,291) | Overall (3,017) | Final validation loss | Training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-layer MLP | 39.34% | **60.34%** | **48.33%** | 0.5034 | 13.56 min |
| Cross-attention resampler | 37.06% | 52.59% | 43.71% | 0.5510 | **8.93 min** |
| Multi-depth connector | **39.44%** | 56.24% | 46.62% | **0.5005** | 13.62 min |

<details>
<summary>Scores by dataset and training curves</summary>

| Connector | ScienceQA (2,017) | VQA v2 (500) | TextVQA (500) |
| --- | ---: | ---: | ---: |
| Two-layer MLP | **60.29%** | 38.80% | 9.60% |
| Cross-attention resampler | 54.29% | 35.73% | 9.00% |
| Multi-depth connector | 57.56% | **39.47%** | **9.67%** |

![Training and validation loss for all three connectors over three epochs](docs/figures/training-curves.png)

Training times are from the reported run on a single RTX 5070 with 12 GB of VRAM.

</details>

### What the connectors retain

Linear centered kernel alignment (CKA) measures how similarly two representations organize the same examples. On 500 held-out examples, the multi-depth output had higher similarity to early and middle SigLIP features than the MLP output. The gate assigned about **62%** of its average weight to layers 4 and 8 combined. These diagnostics describe the representations and leave open which architectural differences account for the test scores.

![Heatmaps of representation similarity across the vision encoder, connectors, and language model, alongside separate results for the two question groups](docs/figures/representation-similarity.png)

The results come from one seed on a sampled mix of benchmarks. The 0.10-point visual difference needs repeated runs to establish whether it is reliable. A follow-up could hold the projection width and visual token count fixed while varying the input layers. [Aggregate evaluation results](results/evaluation_summary.json) · [Representation diagnostics](results/representation_summary.json)

## Data and reproduction

| Dataset | Training pairs | Validation pairs | Test pairs |
| --- | ---: | ---: | ---: |
| ScienceQA image subset | 6,218 | 2,097 | 2,017 |
| VQA v2 | 5,000 | 500 | 500 |
| TextVQA | 5,000 | 500 | 500 |
| **Total** | **16,218** | **3,097** | **3,017** |

The release includes code, configurations, aggregate results, and charts. The preparation script obtains data from upstream and writes local images and manifests to `data/`. Checkpoints and per-example predictions live under `outputs/`. Follow the source terms when obtaining the data. [ScienceQA](https://scienceqa.github.io/) · [VQA v2](https://visualqa.org/download.html) · [TextVQA](https://textvqa.org/)

From the repository root, create a Python 3.12 environment and run the parameter check. The check needs no model weights or dataset.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_params.py
```

For the full run, use a CUDA-capable GPU with bfloat16 support and allow downloads for the source datasets and frozen backbones.

```bash
python scripts/prepare_data.py
python scripts/sanity_overfit.py

python scripts/train.py --config configs/mlp_2layer.yaml
python scripts/train.py --config configs/xattn_resampler.yaml
python scripts/train.py --config configs/multidepth_connector.yaml

python scripts/evaluate.py
python scripts/run_diagnostics.py --cka-samples 500 --skip-attn
```

Start with [the connector implementations](src/connectors/connectors.py), [the model that combines the backbones](src/models/vlm.py), or [the answer-scoring code](src/datasets/eval_buckets.py).
