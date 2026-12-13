# CARMM

**Cross-Granularity Adaptation via Prompt-Resource and Message Modulation for Few-Shot Graph Learning**

Zhijie Zou, Xin He, and Xin Wang · Jilin University  
Zhijie Zou and Xin He contributed equally.

CARMM connects input context, prompt composition, and feature-wise message modulation for few-shot node and graph classification. CAMP adapts shared prompts using compatible multi-depth context. PCMM uses the composed prompts for bounded feature-wise modulation and additive prompt injection. The pre-trained encoder remains fixed.

CARMM achieves the highest mean accuracy in **36 of 40 dataset–pre-training configurations** across ten datasets and four pre-training strategies.

## Installation

The experiments used Python 3.9, PyTorch 2.4.1, CUDA 12.1, and PyTorch Geometric 2.5.1.

```sh
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## Data and pretrained encoders

| Task | Datasets | Encoder |
| --- | --- | --- |
| Node classification | Cora, CiteSeer, PubMed, ogbn-arxiv, Flickr | Two-layer GCN |
| Graph classification | ENZYMES, DD, NCI1, NCI109, Mutagenicity | Five-layer GIN |

Fixed splits for seeds 0–4 and all 40 pretrained encoder checkpoints are included. From the repository root, prepare the datasets to run.

```sh
python prepare_data.py --dataset Cora --with-encoders
python prepare_data.py --dataset ENZYMES --with-encoders
# Prepare all ten datasets
python prepare_data.py --all --with-encoders
```

Preparation downloads public data, verifies the processed inputs and bundled splits, and checks encoder SHA-256 checksums. The supported pre-training strategies are `GraphCL`, `SimGRACE`, `EP-GPPT`, and `EP-GraphPrompt`.

<details>
<summary>Custom input paths</summary>

Prepared inputs are stored in `node-inputs/` or `graph-inputs/`. Use `--data-root` with a single dataset to prepare another directory. With `--with-encoders`, missing checkpoints are copied from the repository. During training, use the same `--data-root`; `--split` and `--pretrained` can override individual input files.

</details>

## Run the experiments

```sh
# 5-shot node classification
python node/main/run.py --dataset Cora --pretrain GraphCL --seed 0 \
  --data-root node-inputs --output runs/node/Cora/GraphCL/seed0

# 50-shot graph classification
python graph/main/run.py --dataset ENZYMES --pretrain GraphCL --seed 0 \
  --data-root graph-inputs --output runs/graph/ENZYMES/GraphCL/seed0
```

Repeat with seeds 0–4, using a separate output directory for each run. Each run trains for 200 epochs and records its highest test accuracy. Report the mean and population standard deviation across the five seeds using `python summarize.py` followed by their five `result.json` paths. Append `--device cpu` for CPU training.

The following entry points are available under both `node/` and `graph/`.

| Experiment | Entry point | Additional options |
| --- | --- | --- |
| Module ablation | `ablation/run.py` | `--variant full`, `camp_only`, or `pcmm_only` |
| Label budget | `label budget/run.py` | `--shots`: 1, 5, 10, 20 for nodes; 5, 10, 20, 50 for graphs |
| Controlled corruptions | `corruption/run.py` | `--checkpoint` with a clean-data checkpoint |

Run an entry point with `--help` for its options, for example `python "node/label budget/run.py" --help`.

## License

Original CARMM contributions are available under the [MIT License](LICENSE). See [licensing scope](NOTICE.md#licensing-scope) for third-party code, data, and pretrained checkpoints.

## Citation

If you use CARMM in your research, please cite the manuscript.

```bibtex
@unpublished{zou2026carmm,
  title  = {{CARMM}: Cross-Granularity Adaptation via Prompt-Resource
            and Message Modulation for Few-Shot Graph Learning},
  author = {Zou, Zhijie and He, Xin and Wang, Xin},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/zouzj26/CARMM}
}
```

[Project information](NOTICE.md) · [Citation metadata](CITATION.cff)
