# Project Presentation Guide

## Title slide details

- **Project title:** *Auditable Learning Pipelines for Drug–Target Affinity Prediction and Target-Aware Molecular Generation: A Reproduction, Repair, and Stress-Testing Study*
- **Course / affiliation:** Statistical Learning, BML Munjal University
- **Authors:** Divyam Joshi, Amrit Parashar, Siddharth Jain
- **Mentor:** Dr. Arijit Maitra

## Suggested presentation outline

1. **Title and team** — project title, course, authors, and mentor.
2. **Why drug–target affinity matters** — estimate how strongly a compound binds a protein target.
3. **Project goals** — reproduce affinity prediction, compare molecular representations, and test target-aware molecule generation.
4. **Datasets and evaluation** — Davis and KIBA; affinity metrics and split protocols.
5. **Model overview** — sequence CNN, molecular graph network, joint predictor/generator.
6. **DeepDTA** — architecture, objective, tuning, and result.
7. **GraphDTA** — architecture, objective, tuning, and result.
8. **DeepDTAGen** — architecture, multitask objective, tuning, and generation results.
9. **Hyperparameter tuning and reproducibility** — search methods, seed confirmation, and split checks.
10. **Results** — compare affinity performance, then generation quality.
11. **Limitations and audit findings** — label-scale issue, generalization, and generation gates.
12. **Conclusion and references**.

## Project context

- **Davis:** raw \(K_d\) values are transformed to \(pK_d = 9-\log_{10}(K_d\text{ in nM})\).
- **KIBA:** already on a composite, pKd-like scale; **do not apply the Davis transform again**. The project found and corrected a double-transform error.
- **Affinity metrics:** MSE/RMSE measure prediction error; concordance index (CI) measures ranking agreement.

  \[
  CI=\frac{\text{correctly ordered pairs}+0.5(\text{ties})}
  {\text{comparable pairs}}
  \]

- **Generation metrics:** validity, novelty, uniqueness/diversity, QED, synthetic accessibility (SA), and target enrichment.
- Random pair splits test interpolation among familiar drugs and targets. Drug- or target-held-out splits are more demanding cold-start tests.

## 1. DeepDTA

### Model origin

Öztürk, Özgür and Ozkirimli, *DeepDTA: deep drug-target binding affinity prediction*, *Bioinformatics* (2018). DOI: [10.1093/bioinformatics/bty593](https://doi.org/10.1093/bioinformatics/bty593).

### Working of the model

DeepDTA treats both inputs as sequences: a drug's SMILES string and a protein's amino-acid sequence. Separate embedding and CNN branches learn a vector for each. The vectors are concatenated and passed to a dense regression head that predicts affinity.

### Formulae

\[
h^{(l)}=\operatorname{ReLU}(\operatorname{Conv1D}_l(h^{(l-1)}))
\]

\[
r_{\text{drug}}=\operatorname{GlobalMaxPool}(h_{\text{SMILES}}),\quad
r_{\text{protein}}=\operatorname{GlobalMaxPool}(h_{\text{protein}})
\]

\[
\hat y=\operatorname{MLP}([r_{\text{drug}};r_{\text{protein}}])
\]

### Workflow image

![DeepDTA workflow](presentation_assets/deepdta_workflow.svg)

File: [`presentation_assets/deepdta_workflow.svg`](presentation_assets/deepdta_workflow.svg)

### Loss function

Mean squared error:

\[
L_{\mathrm{MSE}}=\frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2
\]

### Hyperparameters

- Embedding dimension: 128
- Three CNN layers per input; filters: 32, 64, 96
- Kernel sizes: protein 8; SMILES 4
- Global max pooling
- Dense head: 1024 → 1024 → 512 → 1
- Dropout: 0.1
- Tuned training configuration: AdamW, learning rate \(10^{-4}\), batch size 128, weight decay \(10^{-5}\); up to 70 epochs with early stopping

### Hyperparameter tuning

- Learning-rate range test, followed by ASHA: 12 trials, promoted through 12/30/70-epoch rungs.
- Selected learning rate \(10^{-4}\), batch size 128, weight decay \(10^{-5}\), dropout 0.1.
- Confirmed with three independent seeds.

### Project result

Davis test CI: **0.8805 ± 0.0012**; RMSE: **0.5134 ± 0.0056 pKd**.

## 2. GraphDTA

### Model origin

Nguyen et al., *GraphDTA: predicting drug-target binding affinity with graph neural networks*, *Bioinformatics* (2021). DOI: [10.1093/bioinformatics/btaa921](https://doi.org/10.1093/bioinformatics/btaa921).

### Working of the model

Instead of reading SMILES characters, GraphDTA converts each drug into an atom-and-bond graph. A GIN network repeatedly aggregates information from neighboring atoms. A protein CNN encodes the target sequence. The two representations are combined for affinity regression.

### Formulae

\[
h_v^{(0)}=x_v,\quad
h_v^{(k)}=\operatorname{MLP}_k\left((1+\epsilon_k)h_v^{(k-1)}
+\sum_{u\in N(v)}h_u^{(k-1)}\right)
\]

\[
g_{\text{drug}}=\sum_v h_v^{(5)},\quad
\hat y=\operatorname{MLP}([g_{\text{drug}};g_{\text{protein}}])
\]

Here \(N(v)\) denotes the atoms connected to atom \(v\).

### Workflow image

![GraphDTA workflow](presentation_assets/graphdta_workflow.svg)

File: [`presentation_assets/graphdta_workflow.svg`](presentation_assets/graphdta_workflow.svg)

### Loss function

Mean squared error, as in DeepDTA.

### Hyperparameters

- Drug graph: 78-dimensional atom features; five GIN layers in this project implementation
- GIN hidden dimension: 32; global **add** pooling; projection to 128 dimensions
- Protein sequence: embedding dimension 128; CNN with 32 filters and kernel size 8; projection to 128 dimensions
- Regression head: 1024 → 256 → 1
- Dropout: tuned to 0.1
- Tuned training configuration: AdamW, learning rate \(10^{-4}\), batch size 128, weight decay \(10^{-4}\); up to 40 epochs

### Hyperparameter tuning

- ASHA search: eight trials, promoted through 8/20/40-epoch rungs.
- Selected learning rate \(10^{-4}\), batch size 128, weight decay \(10^{-4}\), dropout 0.1.
- The same setting was then evaluated over six KIBA folds.

### Project results

- Davis test CI: **0.8651**; RMSE: **0.5395 pKd**.
- Corrected KIBA six-fold CI: **0.8118**, versus **0.5** for the constant baseline.

> **Implementation note:** the workflow image follows the code in `deepdta/graphdta.py`—**five GIN layers and global-add pooling**. The paper's methods draft describes a different layer count and pooling operation, so align that text before presenting.

## 3. DeepDTAGen

### Model origin

Shah et al., *DeepDTAGen: a multitask deep learning framework for drug-target affinity prediction and target-aware drugs generation*, *Nature Communications* (2025). DOI: [10.1038/s41467-025-59917-6](https://doi.org/10.1038/s41467-025-59917-6).

### Working of the model

DeepDTAGen combines two tasks:

- **Affinity prediction:** a graph encoder creates a drug vector; a gated CNN creates a protein vector; a dense head predicts their affinity.
- **Molecule generation:** the graph encoder also produces a variational latent representation. Protein context and a desired affinity condition that representation. A Transformer decoder then generates a SMILES string token by token.

### Formulae

Graph convolution, schematically:

\[
H^{(l+1)}=\operatorname{ReLU}\left(
\tilde D^{-1/2}\tilde A\tilde D^{-1/2}H^{(l)}W_l
\right)
\]

Variational sampling:

\[
z=\mu+\exp\left(\tfrac12\log\sigma^2\right)\odot\epsilon,\quad
\epsilon\sim\mathcal N(0,I)
\]

Gated protein convolution:

\[
h_l=\operatorname{ReLU}\left(
\operatorname{Conv}_l(h_{l-1})\odot
\sigma(\operatorname{Gate}_l(h_{l-1}))
\right)
\]

Autoregressive generation:

\[
P(S\mid G,P,y)=\prod_t P(s_t\mid s_{<t},z,C(P),y)
\]

### Workflow image

![DeepDTAGen workflow](presentation_assets/deepdtagen_workflow.svg)

File: [`presentation_assets/deepdtagen_workflow.svg`](presentation_assets/deepdtagen_workflow.svg)

### Loss functions

\[
L=\lambda_{\mathrm{aff}}L_{\mathrm{MSE}}
+\lambda_{\mathrm{LM}}L_{\mathrm{token\ CE}}
+\beta L_{\mathrm{KL}}
\]

- \(L_{\mathrm{MSE}}\): affinity prediction error
- \(L_{\mathrm{token\ CE}}\): next-SMILES-token cross-entropy
- \(L_{\mathrm{KL}}\): regularizes the learned latent distribution toward a normal prior

For unconditional ChEMBL pretraining, the objective is token cross-entropy plus weighted KL loss.

### Hyperparameters

- Drug graph features: 94 dimensions; three graph-convolution layers, hidden widths 188 → 282 → 376
- Protein gated CNN: embedding 128; 32 base filters; kernel size 8; three gated layers
- Transformer: model dimension 376; 8 attention heads; 8 encoder and 8 decoder layers; feed-forward dimension 1024; maximum length 128
- Affinity head: 1024 → 512 → 256 → 1
- Transformer dropout: 0.1; graph-encoder dropout: 0.2; affinity-head dropout: 0.3
- Conditional fine-tuning: learning rate \(10^{-4}\), batch size 64, weight decay \(10^{-5}\), affinity and language-model weights 1 each, KL weight \(\beta=0.01\), two frozen epochs
- Corrected ChEMBL pretraining: learning rate \(10^{-4}\), batch size 64, \(\beta=0.1\), weight decay 0, 30 epochs

### Hyperparameter tuning

- Six fine-tuning configurations were compared with ASHA on 25,000 KIBA interactions, through 1/2/5-epoch rungs.
- The selected setting used learning rate \(10^{-4}\), batch size 64, KL weight 0.01, affinity/language-model weights 1/1, weight decay \(10^{-5}\), and two frozen epochs.
- Checkpoint selection based on validation MSE alone was not enough to ensure useful generated molecules.

### Project results and caveat

- With official affinity weights: Davis CI **0.9014**; KIBA CI **0.8860**.
- In the final generator repair, validity was **67.19%**, just below the project's 70% threshold; novelty was **70.41%**, QED **0.607**, and SA **2.571**.
- Target-enrichment rank was **5.5/10**, essentially chance. The project therefore does **not** support a claim that the generator reliably produces target-enriched molecules.

## Results comparison

| Model / evaluation | Result |
|---|---:|
| DeepDTA — Davis, three seeds | CI **0.8805 ± 0.0012** |
| GraphDTA — Davis test | CI **0.8651**, RMSE **0.5395** |
| GraphDTA — corrected KIBA six-fold | CI **0.8118**; constant baseline CI **0.5000** |
| DeepDTAGen official weights — Davis | CI **0.9014** |
| DeepDTAGen official weights — KIBA | CI **0.8860** |

Label the DeepDTAGen affinity values as results from the **official released checkpoints**; they are not directly comparable to the project's separately fine-tuned generator results.

## Main takeaway

The project reproduced strong affinity prediction results and made the evaluation pipeline more auditable. It also found that good affinity metrics alone do not establish generation quality: the final generation validity gate and target-enrichment test were not passed.

## Suggested references slide

- Öztürk et al. (2018), DeepDTA, *Bioinformatics*. DOI: [10.1093/bioinformatics/bty593](https://doi.org/10.1093/bioinformatics/bty593)
- Nguyen et al. (2021), GraphDTA, *Bioinformatics*. DOI: [10.1093/bioinformatics/btaa921](https://doi.org/10.1093/bioinformatics/btaa921)
- Shah et al. (2025), DeepDTAGen, *Nature Communications*. DOI: [10.1038/s41467-025-59917-6](https://doi.org/10.1038/s41467-025-59917-6)
- Project repository: [github.com/sjreal/deepdta](https://github.com/sjreal/deepdta)
