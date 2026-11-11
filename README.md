# Katalyst: LLM-Guided Semantic Alignment via Contrastive Learning for Enzyme Turnover Prediction

## Overview
Katalyst: 
LLM-guided semantic alignment framework based on contrastive learning for $k_{cat}$ prediction. 
Katalyst integrating multichannel feature encoders to project heterogeneous modalities 
including protein text, enzyme sequences, substrates, and products SMILES into a unified latent space via specialized adapters.
To bridge the gap between these diverse data sources, Katalyst employs a multi-stage contrastive learning strategy.
Finally, Katalyst utilizes an interaction-driven fusion module combining Multi-Head Attention and CNN architectures to capture complex cross-modal correlations.

![image](./pic/model.jpg)


## Datasets
The dataset employed in this study was initially sourced from [MMKcat](https://github.com/ProEcho1/MMKcat), 
which collects data from BRENDA and SABIO-RK and undergoes specific preprocessing. 
Furthermore, we augmented this dataset with textual enzyme descriptions extracted from the uniprot_sprot.dat file 
in the UniProtKB database to enhance semantic representation (see this `[documentation] (./text_datasets/README.md)` for further details).

Note: 


You can download the data from this [repository](https://doi.org/10.5281/zenodo.19809168).

- `data.zip` contains the processed data for model training and testing; please extract it into the project's `data/` directory.

- `text_datasets.zip` contains the raw, unprocessed textual data. If you are interested in the detailed text processing workflow, 
please download and extract it into the `text_datasets/` directory.
## Dependencies

### 1. Install dependencies
The package depends on the Python==3.10.16. Install all dependencies via `pip`:
```
pip install -r requirements.txt
```

### 2. Download models and files
After installing the dependencies, you need to download the feature encoder models 
[ESM-2](https://huggingface.co/facebook/esm2_t33_650M_UR50D) and [PubMedBERT](https://huggingface.co/NeuML/pubmedbert-base-embeddings). 
Specifically, we utilize the `ESM2_t33_650M_UR50D` variant for our experiments. For detailed setup instructions, please refer to the [official guide](https://github.com/facebookresearch/esm).

Note: 
We also provide pre-downloaded model weights for **ESM2**, **PubMedBERT**, and **Katalyst**.
You can download the model files from this [repository](https://doi.org/10.5281/zenodo.19809168).
- `ckpt.zip` contains the model weights of **PubMedBERT** and **Katalyst**. Please download and extract it into the `ckpt/` directory
- `ESM2.zip` contains the model weights for **ESM2**.


## Running the Experiment
To run our model based on the default conditions:
```bash
$ python train.py 
```
The following parameters can be used to customize our model:

`mode` specifies whether to run in train or test mode.

`epoch` sets the maximum number of training iterations.

`nhead` determines the number of attention heads in the Multi-Head Attention (MHA) module.

`dropout` defines the probability for dropout layers to prevent overfitting.

`lambda_1` specifies the weight coefficient for the auxiliary predictor loss.

`lambda_2` denotes the weight coefficient for the primary $k_{cat}$ predictor loss.

`lambda_3` sets the weight coefficient for the text-based semantic alignment loss.

`batch_size` determines the number of samples processed per training batch.

`lr` sets the initial learning rate for the optimizer.

`t_max` defines the maximum number of iterations for the CosineAnnealingLR scheduler.

`early_stop_patience` specifies the number of epochs to wait for improvement before terminating training early.

Use the command <code>python train.py -h</code>to check the meaning of other parameters.


## Citation

If you find this repository helpful, please cite our paper:

```
@article{li2026katalyst,
  title={Katalyst: knowledge-guided semantic alignment via contrastive learning for enzyme turnover prediction},
  author={Li, Ruilin and Tang, Senyu and Deng, Jiaqi and Qiu, Taixing and Guo, Fei and Tang, Jijun and Liu, Xiaoyi},
  journal={Bioinformatics},
  volume={42},
  number={10},
  pages={btag709},
  year={2026},
  publisher={Oxford University Press}
}
```


