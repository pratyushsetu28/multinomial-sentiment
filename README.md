![Multimodal emotion classification architecture](docs/assets/banner.svg)

# Multimodal Emotion Classification

**TensorFlow/Keras · fastText · CNNs · Facial expressions · Late fusion**

[Open the notebook](https://github.com/pratyushsetu28/multinomial-sentiment/blob/main/Multinomial_Sentiment.ipynb) · [Open in Colab](https://colab.research.google.com/github/pratyushsetu28/multinomial-sentiment/blob/main/Multinomial_Sentiment.ipynb) · [Portfolio](https://pratyushsetu28.github.io/pratyushsetu28/)

## What this project actually does

This research notebook explores combining three inputs — a text message, an image,
and an emoji image — into one of seven emotion labels. It trains an image CNN,
trains a separate text CNN on pretrained word vectors, and combines their output
scores with a simple averaging rule. The emoji is passed through the same image
classifier as the photograph; there is no independently trained emoji model.

The historical repository name is **multinomial-sentiment**. The current code is a **multimodal CNN emotion-classification experiment**, not a Multinomial Naive Bayes implementation.

The code is an archived prototype. The datasets and trained model files are not
included, and the run blockers below must be addressed before an end-to-end rerun.
No benchmark accuracy or production readiness is claimed by this README.

## Architecture and data flow

```mermaid
flowchart TD
  Image["Image"] --> ImagePrep["Grayscale / resize 48 x 48"]
  Emoji["Emoji image"] --> ImagePrep
  ImagePrep --> ImageCNN["6-layer Conv2D classifier"]
  ImageCNN --> ImageScores["7 image / emoji emotion scores"]
  Text["Text message"] --> Tokens["Clean / tokenize / pad to 500 tokens"]
  Vectors["Pretrained 300-dimensional fastText vectors"] --> Embedding["Frozen embedding lookup"]
  Tokens --> Embedding
  Embedding --> TextCNN["Conv1D / global max pool / dense"]
  TextCNN --> TextScores["5 text emotion scores"]
  TextScores --> Align["Align text labels into 7 slots"]
  Align --> Fusion["L2-normalize and average modality scores"]
  ImageScores --> Fusion
  Fusion --> Label["Argmax emotion label"]
```

### Image branch

Input is `48 × 48 × 1`. The image model contains three convolution blocks:

| Block | Operations in the notebook |
| --- | --- |
| 1 | Two 64-filter `5×5` Conv2D layers, each with ELU + batch normalization; max pooling; dropout 0.4 |
| 2 | Two 128-filter `3×3` Conv2D layers; ELU + batch normalization; max pooling; dropout 0.4 |
| 3 | Two 256-filter `3×3` Conv2D layers; ELU + batch normalization; max pooling; dropout 0.5 |
| Head | Flatten → Dense(128, ELU) → batch normalization → dropout 0.6 → Dense(7, softmax) |

Training divides pixel values by 255, uses categorical cross-entropy and selects
Adam at learning rate 0.001 from the notebook's optimizer list. Images are split
90/10 using a stratified split and random seed 42. Augmentation includes rotation,
translation, shear, zoom and horizontal flip. The configured epoch limit in this
repository is **100**; this is a configuration value, not a verified training result.
Early stopping and learning-rate reduction monitor validation accuracy.

### Text branch

The text branch removes usernames and hashtags, tokenizes with NLTK, and pads
sequences to 500 tokens. It builds a vocabulary-to-vector matrix from
`wiki-news-300d-1M.vec`, then uses:

```text
Token IDs [500]
  → Embedding [vocabulary_size, 300], trainable=False
  → Conv1D [256 filters, kernel width 3, ReLU]
  → GlobalMaxPooling1D
  → Dense [256, ReLU]
  → Dense [5, softmax]
```

The text model uses Adam, categorical cross-entropy, a batch size of 256 and a
six-epoch configuration. Its labels are `joy`, `fear`, `anger`, `sadness`, `neutral`.
The `.vec` loader performs dictionary lookup; absent words receive zero vectors.
It does not use a live fastText subword model to construct new OOV vectors.

### Fusion and label alignment

The image labels are `anger`, `disgust`, `fear`, `happiness`, `sadness`, `surprise`,
`neutral`. Text probabilities are reordered into these seven positions, with zero
entries for `disgust` and `surprise`. Each modality vector is divided by its L2
norm, the three vectors are averaged, and the largest entry determines the label.
These L2-normalized scores are **not calibrated probabilities**. There is no
learned cross-modal attention, shared embedding objective or end-to-end fusion loss.

This variant additionally multiplies the fused `disgust` and `surprise` entries by
1.5 before choosing the final label. That is a hand-written adjustment, not a
learned weight.

## Repository map

| Location in `Multinomial_Sentiment.ipynb` | Responsibility |
| --- | --- |
| First major code cell | Read FER2013 CSV, create image tensors, train image CNN and save JSON/weights |
| Second major code cell | Read text CSVs, prepare fastText embeddings, train text CNN and write artifacts |
| Third major code cell | Load models, preprocess sample inputs, align labels and combine scores |

The notebook contains the implementation; this repository does not ship a
separate training CLI, packaged inference server or pretrained checkpoint.

## Inputs and artifacts you need

| Input | Required shape / schema |
| --- | --- |
| `fer2013.csv` | Columns `emotion` and `pixels`; pixels are 2,304 whitespace-separated grayscale values for a 48×48 image |
| Text training and evaluation CSVs | Columns `Text` and `Emotion`; emotion values must match the five text labels above |
| fastText vectors | 300-dimensional `wiki-news-300d-1M.vec`; the notebook contains a download step |
| Example photograph and emoji | Local image paths you are authorized to use |

The original paths point into `/content/drive/MyDrive/dataset_project/`. Mount your
own Google Drive or replace every path with a local path. Dataset provenance and
licenses must be checked independently; the exact text dataset is not identified
or distributed by the source.

## How to reproduce the experiment

### 1. Start a compatible notebook environment

```sh
git clone https://github.com/pratyushsetu28/multinomial-sentiment.git
cd multinomial-sentiment
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas scipy matplotlib seaborn scikit-learn nltk pillow opencv-python-headless
# Install a TensorFlow/Keras 2.x combination supported by your OS and Python.
jupyter lab Multinomial_Sentiment.ipynb
```

This is a bootstrap, not a tested dependency lock. The source mixes standalone
Keras and `tensorflow.keras` and uses older APIs. Current Keras 3 / pandas / SciPy
releases need the compatibility repairs in the next section. A legacy Linux
Python 3.10 + TensorFlow/Keras 2.x environment is a starting point for archival
reproduction; it has not been validated in this documentation pass.

### 2. Repair the source-level run blockers

| Observed issue | Required action before a credible rerun |
| --- | --- |
| `keras.utils.np_utils` and legacy preprocessing imports | Use the equivalent imports from your installed Keras/TensorFlow version, consistently |
| `DataFrame.append` | Replace with `pd.concat` on modern pandas |
| `fit_generator` and non-integer `steps_per_epoch` | Use `model.fit` and an integer step count supported by the installed version |
| Image training writes `fer1.json` / `fer1.h5`, inference reads `fer.json` / `fer.h5` | Make training and inference artifact paths match |
| Text JSON writing uses `fer_json` instead of `text_json` | Write the text architecture, not the image architecture |
| `save_weights` is followed by `load_model` for the text model | Reconstruct architecture then load weights, or save/load a complete model consistently |
| Inference image preprocessing omits training's `/255` scaling | Apply the same normalization at training and inference |
| Tokenizer is fitted again during inference | Persist and reload the training tokenizer, along with class mapping and preprocessing |

### 3. Supply data, then run the three sections in order

Download/prepare your own data, change the file paths, initialize the NLTK tokenizer
resources required by your NLTK release, train the image branch, then the text
branch. Verify that artifacts can be loaded independently before running fusion.
Use a small smoke run before attempting full training; the configured epoch limits
can require substantial compute and do not establish convergence.

## Evaluation and limitations

- The tokenizer is currently fitted using concatenated training and test texts.
  For a clean evaluation, fit it on training data only and keep held-out test data
  separate from tuning and model selection.
- The source assigns `data_train` from a file named `data_test.csv`, and vice versa.
  Verify the actual split semantics rather than trusting variable/file names.
- Emoji images are out-of-domain relative to facial-expression training data;
  useful emoji performance is not demonstrated by using the same CNN.
- The three branches are trained/used independently. An averaged score does not
  demonstrate that multimodal fusion improves over unimodal baselines.
- Report per-class precision/recall/F1, confusion matrices, class balance and
  held-out results before claiming effectiveness. No fresh training or benchmark
  evaluation was performed during this README audit.

## References and relationship to this code

These are references for the methods and data family used here, **not a claim
that this notebook reproduces the papers' experiments or reported results**.

1. [Bojanowski et al. — Enriching Word Vectors with Subword Information, TACL 2017](https://aclanthology.org/Q17-1010/): background for fastText embeddings. This notebook consumes exported word vectors.
2. [Kim — Convolutional Neural Networks for Sentence Classification, EMNLP 2014](https://aclanthology.org/D14-1181/): background for classifying token sequences with pretrained embeddings and convolution/pooling.
3. [Goodfellow et al. — Challenges in Representation Learning: A report on three machine learning contests, 2013](https://arxiv.org/abs/1307.0414): reference for the FER2013 facial-expression data family.
4. [Ioffe and Szegedy — Batch Normalization, ICML 2015](https://proceedings.mlr.press/v37/ioffe15.html): background for the normalization layers in the image model.

## Verification record

Documentation was written after inspecting the notebook's source cells. Model
shapes, paths, hyperparameters and blockers above are source observations. The
notebook has **not** been retrained, its compatibility fixes have **not** been
executed here, and its historical outputs are not treated as independently
reproduced results.
