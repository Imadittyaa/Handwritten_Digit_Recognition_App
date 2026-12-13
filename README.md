# Handwritten Digit Recognition Web App (CNN + Streamlit)

An interactive computer vision web application built with **TensorFlow/Keras** and **Streamlit** that recognizes handwritten digits (`0`–`9`) drawn directly on a web canvas in real time, displaying the predicted digit, confidence score, and full class probability distribution.

---

app link: https://handwrittendigitrecognitionapp-99999999.streamlit.app/

## Features
- **Interactive Drawing Canvas:** Draw digits smoothly on a 280×280 web canvas powered by `streamlit-drawable-canvas`.
- **Real-Time Inference:** Downsamples, grayscale-converts, and normalizes user strokes to `28 × 28 × 1` before running inference on `digit_model.keras`.
- **Confidence & Probability Breakdown:** Displays the top predicted digit alongside softmax probabilities across all 10 classes (`0`–`9`).
- **High-Confidence Benchmark:** Well-drawn, centered digits achieve a **90%+ confidence score** for the correct prediction.

---

## Project Structure
```text
Hand_Digit_Recommendation/
├── app.py                  # Streamlit web application & canvas preprocessing
├── requirements.txt        # Python dependencies for local & cloud deployment
├── README.md               # Project documentation & model card
└── model/
    └── digit_model.keras   # Trained TensorFlow/Keras CNN model
```

# Local Setup & Installation
Clone the repository:

Bash
```
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
```
Create and activate a virtual environment (recommended):
Bash
```
python -m venv venv
```

## Windows:
```
venv\Scripts\activate
```
## macOS/Linux:
```
source venv/bin/activate
```

Install dependencies:

Bash
```
pip install -r requirements.txt
```

Run the Streamlit app:

Bash
```
streamlit run app.py
```
# Model Card: Handwritten Digit Recognition CNN

1. ## Purpose & Intended Use
   * **Model Type:** Convolutional Neural Network (CNN) trained in TensorFlow/Keras (digit_model.keras) for 10-class single-digit image classification (0–9).
   * **Primary Use Case:** Interactive educational demo and real-time digit classification inside a browser-based Streamlit interface.
2. ## Training & Evaluation Data
   * **Dataset:** MNIST Handwritten Digits (60,000 training images, 10,000 test images).
   * **Input Specification:** 28 × 28 × 1 single-channel grayscale images normalized to [0.0, 1.0] with white strokes on a black background.
3. ## Evaluation Metrics (10,000 Test Images)
   * **Overall Test Accuracy:** 99.13% (9,913 / 10,000 correct predictions: 87 total misclassifications)
   * **Per-Class Performance Breakdown:**

| Digit | Support | Correct | Recall | Most Frequent Misclassification |
|:-----:|--------:|--------:|------:|---------------------------------|
| 0 | 980 | 976 | 99.59% | 2 (2), 1 (1), 7 (1) |
| 1 | 1,135 | 1,130 | 99.56% | 8 (2), 3 (1), 5 (1), 6 (1) |
| 2 | 1,032 | 1,025 | 99.32% | 7 (5), 1 (1), 3 (1) |
| 3 | 1,010 | 1,004 | 99.41% | 5 (4), 2 (1), 8 (1) |
| 4 | 982 | 971 | 98.88% | 9 (9), 6 (2) |
| 5 | 892 | 885 | 99.22% | 3 (3), 0 (1), 6 (1), 7 (1), 8 (1) |
| 6 | 958 | 945 | 98.64% | 5 (5), 0 (3), 1 (2) |
| 7 | 1,028 | 1,022 | 99.42% | 2 (3), 9 (2), 1 (1) |
| 8 | 974 | 962 | 98.77% | 0 (2), 2 (2), 3 (2), 5 (2), 7 (2), 9 (2) |
| 9 | 1,009 | 993 | 98.41% | 5 (7), 4 (3), 7 (3), 1 (2) |

### App desktop and result
<img width="1366" height="768" alt="Screenshot (61)" src="https://github.com/user-attachments/assets/3bbb5d2f-eaf5-498a-bc88-ed286774f1ae" />
<img width="1366" height="768" alt="Screenshot (60)" src="https://github.com/user-attachments/assets/9522c290-578e-4fbe-b51a-77d24c2cba0c" />


4. ## Known Model & App Limitations
   ### Model Limitations
   * **Center-of-Mass & Scale Sensitivity:** MNIST images are centered by center-of-mass and fitted inside a 20×20 box within a 28×28 frame. Off-center, tilted, or very small/large strokes reduce prediction accuracy.
   * **Closed-Set Softmax Forced Choice:** Because the output layer uses a 10-class softmax, non-digit drawings (letters, random scribbles, shapes, or blank canvases) are still assigned a digit label (0–9), occasionally with high confidence.
   * **Similar Stroke Ambiguity:** Visually overlapping handwritten forms—especially *4* vs. *9* and *9* vs. *5*—account for the highest error counts.
   ### Web App Limitations
   * **Single-Digit Input Only:** The drawing canvas processes the entire 280×280 frame as a single digit; it cannot segment or read multi-digit numbers (e.g., 25 or 100).
   * **Fixed Brush & Resolution Downsampling**: Resizing a 280×280 canvas down to 28×28 (10× downscale) can blur thin strokes or merge tight loops (such as in 6, 8, or 9) if the brush width is too thick or too thin.
   * **Input Device Variance:** Drawing with a mouse or trackpad often produces shakier strokes than pen-on-paper MNIST samples, which can lower confidence compared to touchscreens or styluses.
   * **Cold-Start Latency on Free Cloud Tiers:** Loading TensorFlow on free hosting tiers (such as Streamlit Community Cloud) may take 15–30 seconds on initial container wake-up.
5. ## Out-of-Scope & Where It Should Not Be Used
   * **High-Stakes or Automated OCR:** Not suitable for banking checks, medical forms, legal documents, or postal automation where misreads carry financial, legal, or safety impact.
   * **Real-World Scene / Camera Images:** Not designed for photographed documents, license plates, receipts, or noisy backgrounds without dedicated segmentation and lighting normalization.
