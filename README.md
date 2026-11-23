# CARMM

**Cross-Granularity Adaptation via Prompt-Resource and Message Modulation for Few-Shot Graph Learning**

Zhijie Zou, Xin He, and Xin Wang · Jilin University  
Zhijie Zou and Xin He contributed equally.

CARMM is a cross-granularity graph prompt-tuning framework for few-shot node and graph classification. It uses the context of each input to guide how individual features are transmitted along its edges while keeping the pre-trained encoder fixed.

- **Compatibility-Aware Multi-Scale Prompting (CAMP)** weights summaries from different propagation depths according to their compatibility and uses them to adapt a shared prompt bank to the input. For each directed message, the source and target representations determine how the adapted anchors are combined into a prompt.
- **Prompt-Conditioned Message Modulation (PCMM)** uses the composed prompt to scale each source-node feature by a bounded factor and injects the same prompt additively into the message.

In the main experiments, CARMM achieves the highest mean accuracy in 36 of the 40 combinations of dataset and pre-training strategy.

## Installation

The experiments used Python 3.9, PyTorch 2.4.1 with CUDA 12.1, and PyTorch Geometric 2.5.1. From the repository root, run

```sh
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## Data and pretrained encoders

| Task | Datasets | Frozen encoder |
| --- | --- | --- |
| Node classification | [Cora, CiteSeer, PubMed](https://github.com/kimiyoung/planetoid), [ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv), [Flickr](https://pytorch-geometric.readthedocs.io/en/2.5.1/generated/torch_geometric.datasets.Flickr.html) | Two-layer GCN |
| Graph classification | [ENZYMES, DD, NCI1, NCI109, Mutagenicity](https://chrsmrrs.github.io/datasets/docs/datasets/) | Five-layer GIN |

The fixed splits used in the paper are included in [paper_inputs](paper_inputs/). From the repository root, prepare the datasets you want to run:

```sh
python prepare_data.py --dataset Cora --with-encoders
python prepare_data.py --dataset ENZYMES --with-encoders
# Or prepare all ten datasets
python prepare_data.py --all --with-encoders
```

The command downloads and processes public data on first use, verifies the ordered features, edges and labels against the paper inputs, and installs the corresponding training, test, and unused indices. Subsequent runs reuse the verified processed files. The splits cover seeds 0–4 on all ten datasets at the main shot settings. They also cover every label budget in Figure 3 on Cora, CiteSeer, ENZYMES, and DD. Each seed keeps the same ordered test set across label budgets.

The repository includes all 40 pretrained encoder checkpoints, one for each dataset and pre-training strategy. For each selected dataset, `--with-encoders` verifies the SHA-256 checksums of the GraphCL, SimGRACE, EP-GPPT, and EP-GraphPrompt checkpoints. With a custom `--data-root`, it copies any missing checkpoints from the repository into that directory. Training selects the file using `--dataset` and `--pretrain`. For example, Cora with GraphCL uses `node-inputs/pretrained_gnns/Cora_GraphCL_GCN_0.pth`, and ENZYMES with GraphCL uses `graph-inputs/pretrained_gnns/ENZYMES_GraphCL_GIN_5.pth`. If you already have the matching checkpoint, you can omit `--with-encoders` during preparation and pass its path with `--pretrained` when training.

<details>
<summary>Input directory layout</summary>

```text
node-inputs/
  data/Planetoid/<dataset>/processed/data.pt
  data/Flickr/processed/data.pt
  data/ogb/ogbn_arxiv/processed/geometric_data_processed.pt
  splits/<dataset>/seed<seed>/<shots>.json
  pretrained_gnns/
graph-inputs/
  data/TUDataset/<dataset>/processed/data.pt
  splits/<dataset>/seed<seed>/<shots>.json
  pretrained_gnns/
```

</details>

## Run the experiments

The main experiments use five labeled nodes per class for node classification and 50 labeled graphs per class for graph classification. The four pre-training strategies are GraphCL, SimGRACE, EP-GPPT, and EP-GraphPrompt. We train the prompt modules and classifier with Adam for 200 epochs per seed, record the highest test accuracy for each of the five random seeds, and report the mean and population standard deviation of those five values.

After preparing the inputs, run one seed on Cora or ENZYMES. Each command selects the paper split by dataset, seed, and shot count. Use `--split` to supply a different ordered split explicitly.

```sh
# 5-shot node classification on Cora
python node/main/run.py --dataset Cora --pretrain GraphCL --seed 0 \
  --data-root node-inputs \
  --output runs/node/Cora/GraphCL/seed0

# 50-shot graph classification on ENZYMES
python graph/main/run.py --dataset ENZYMES --pretrain GraphCL --seed 0 \
  --data-root graph-inputs \
  --output runs/graph/ENZYMES/GraphCL/seed0
```

The examples use CUDA by default. For CPU training, append `--device cpu` to the training command. Use a new output directory for each run. To summarize five runs, pass their `result.json` files to `python summarize.py`.

| Paper section | Entry point under `node/` or `graph/` | Options |
| --- | --- | --- |
| 5.2 Overall Performance | `main/run.py` | Use `--dataset` and `--pretrain` as in the examples above. |
| 5.3 Ablation Study | `ablation/run.py` | `--variant` takes `full` (CARMM), `pcmm_only` (w/o CAMP), `camp_only` (w/o PCMM), or `neither`. |
| 5.4 Effect of Label Budget | `label budget/run.py` | Use `--shots` with 1, 5, 10, or 20 for nodes and 5, 10, 20, or 50 for graphs. |
| 5.5 Performance under Controlled Corruptions | `corruption/run.py` | Pass the checkpoint trained on clean data with `--checkpoint`. |

For all options of a given experiment, run its entry point with `--help`, for example `python "node/label budget/run.py" --help`.

## Author contributions

Zhijie Zou and Xin He conceived the study, developed the methodology, and wrote the original draft. Zhijie Zou implemented CARMM, conducted the experiments, performed the formal analysis, and prepared the figures. Xin He reviewed and edited the manuscript. Xin He and Xin Wang supervised the work.

## Competing interests

The authors declare that they have no competing interests.

## Citation

If you use CARMM in your research, please cite the paper. [Citation metadata](CITATION.cff)

```bibtex
@unpublished{zou_carmm,
  author = {Zou, Zhijie and He, Xin and Wang, Xin},
  title  = {{CARMM}: Cross-Granularity Adaptation via Prompt-Resource and Message Modulation for Few-Shot Graph Learning},
  note   = {Manuscript}
}
```

[CARMM project statement](NOTICE.md)
