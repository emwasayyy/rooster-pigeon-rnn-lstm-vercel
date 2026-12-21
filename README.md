# Deep Learning Semester Project — Part B: RNN vs. LSTM Sequence Classification

**Student:** Muhammad Wasay Rafiq (SU92-BCSFM-F24-002) **Instructor:** Dr. Munir Ahmad **Institution:** Superior University Lahore

**Live demo:** https://rooster-pigeon-cnn-vercel.vercel.app **Part A repository:** [https\://github.com/emwasayyy/rooster-pigeon-cnn-vercel](https://github.com/emwasayyy/rooster-pigeon-cnn-vercel)

---

## 1\. Project Overview

This is Part B of a two-part Deep Learning semester project. Part A trained a custom CNN and a MobileNetV2 transfer-learning model to classify images as **Rooster** or **Pigeon**. Part B continues with the **same dataset**, reframed as a sequence-classification problem: each image is converted into a row-by-row sequence of pixel values, and a **basic RNN** and an **LSTM** are trained and compared on that sequence representation.

## 2\. Dataset

- **Source:** Same dataset used in Part A — [Google Drive link](https://drive.google.com/drive/folders/1E4AzB4EPuMQ5bczxTejZ2s0moncJtGzL?usp=sharing), scraped from public websites and organized into `Rooster/` and `Pigeon/` folders inside `Dataset_for_CNN_model`.  
- **Class counts:** 4,450 Rooster images, 4,267 Pigeon images (8,717 total).  
- **Sequence preparation:**  
  1. Convert each image to grayscale.  
  2. Resize to 64×64.  
  3. Scale pixel values to the 0–1 range.  
  4. Treat the resulting 64×64 array as a **sequence of 64 timesteps**, each timestep being a 64-value row of pixel intensities — this is the input shape `(64, 64)` that both the RNN and LSTM consume.  
- **Split:** 70% train / 15% validation / 15% test, stratified by class, fixed with `random_state=42` so both models are trained and evaluated on identical splits.

## 3\. Models

| Model | Architecture | Loss | Output |
| :---- | :---- | :---- | :---- |
| Basic RNN | `SimpleRNN(64)` → `Dense(1, sigmoid)` | `binary_crossentropy` | Rooster (0) vs. Pigeon (1) |
| LSTM | `LSTM(64)` → `Dense(1, sigmoid)` | `binary_crossentropy` | Rooster (0) vs. Pigeon (1) |

Both models were compiled with the Adam optimizer and trained for 15 epochs, batch size 32, with `np.random.seed(42)` and `tf.random.set_seed(42)` fixed at the top of the notebook for a fair, reproducible comparison.

## 4\. Results

| Model | Test Accuracy | Test Loss |
| :---- | :---- | :---- |
| Basic RNN | 49.77% | 0.7068 |
| LSTM | 51.07% | 0.6959 |

**Honest finding:** both models perform close to random-chance level on this near-balanced binary dataset. Training curves (`training_curves.png`) show training accuracy drifting slowly upward while validation accuracy fluctuates without a clear upward trend — evidence that neither model is finding a strongly learnable pattern in the row-sequence representation.

**Interpretation:** row-by-row pixel sequences do not carry the kind of left-to-right dependency that RNNs/LSTMs are designed to exploit (unlike text or time-series data). Real-world bird photographs have variable backgrounds and bird position, so the row order imposed on the image is largely artificial, which limits what a sequence model can learn from it. This is consistent with why the Part A CNN — which detects local spatial patterns regardless of position — performed far better on the same dataset. The LSTM's slight edge over the basic RNN (51.07% vs. 49.77%) is consistent with its gating mechanism retaining marginally more useful signal, even though neither architecture is well-suited to this particular task.

Example predictions on individual test images are shown in `example_predictions.png`.

## 5\. Repository Structure

```
.
├── index.html                  # Vercel-deployed live demo page
├── README.md                   # this file
├── training_curves.png         # RNN vs LSTM accuracy curves
├── example_predictions.png     # sample test predictions
├── notebook/
│   └── PartB_RNN_LSTM.ipynb    # full Colab notebook (data prep, training, evaluation)
├── models/
│   ├── rnn/                    # tfjs-converted RNN model (model.json + weight shards)
│   └── lstm/                   # tfjs-converted LSTM model (model.json + weight shards)
└── report/
    └── PartB_Report.pdf        # short project report
```

## 6\. Reproduction Instructions

1. Open `notebook/PartB_RNN_LSTM.ipynb` in Google Colab.  
2. Mount Google Drive and point it at the dataset folder linked above.  
3. Run all cells top to bottom — seeds are fixed at the top of the notebook, so re-running reproduces the same splits, training curves, and test accuracy reported here.  
4. Trained Keras models are saved, then converted to TensorFlow.js format with:

```sh
tensorflowjs_converter --input_format=keras rnn_model.keras models/rnn
tensorflowjs_converter --input_format=keras lstm_model.keras models/lstm
```

5. Place the converted `models/rnn/` and `models/lstm/` folders, plus `index.html` and the two PNGs, at the repository root, then deploy the repository to Vercel as a static site.

## 7\. Links

- **GitHub Repository:** https://github.com/emwasayyy/rooster-pigeon-rnn-lstm-vercel.git  
- **Vercel Live Demo:** https://rooster-pigeon-rnn-lstm-vercel-three.vercel.app  
- **Trained Model Weights (Drive):** https://drive.google.com/drive/folders/1Im1v8CQEzMzAy__NiL9vWYGQdIUvzpWG?usp=sharing  
- **Project Report (PDF):** https://drive.google.com/file/d/1uDMrFYTMJt3iqjusgWs5pEAGR74F-PDn/view?usp=sharing
- **Presentation Video (YouTube):** https://www.youtube.com/watch?v=TQh1oPQ1Id0
