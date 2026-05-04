# MNIST Neural Network Report

## 1. Overview

In this project, I implemented three different neural network models for image recognition on the MNIST dataset:

- Multi-Layer Perceptron (MLP)
- Convolutional Neural Network (CNN)
- Transformer Encoder

The models were trained on the MNIST training set and evaluated on the test set. I also explored how different image augmentations affect model performance.

---

## 2. Dataset

The dataset used is MNIST, which contains grayscale images of handwritten digits (0–9).

- Training samples: 60,000  
- Test samples: 10,000  
- Image size: 28 × 28  

Data was loaded using the HuggingFace dataset API.

---

## 3. Models

### MLP

A simple fully connected neural network:
- Input flattened to 784 features
- One hidden layer with ReLU activation
- Output layer with 10 classes

### CNN

A convolutional model:
- Two convolution layers
- Max pooling for downsampling
- Fully connected classifier

This model captures spatial patterns in images.

### Transformer Encoder

A vision-style transformer:
- Image split into patches
- Embedded and processed as a sequence
- Classification based on CLS token

---

## 4. Training Results

### Final Training Accuracy

| Model        | Train Accuracy |
|-------------|---------------|
| MLP         | 98.75%        |
| CNN         | 99.52%        |
| Transformer | 96.52%        |

---

## 5. Test Results

| Model        | Test Accuracy |
|-------------|--------------|
| MLP         | 97.46%       |
| CNN         | 99.01%       |
| Transformer | 97.71%       |

---

## 6. Augmentation Experiments (CNN)

| Augmentation | Test Accuracy |
|-------------|--------------|
| None        | 99.01%       |
| Rotation    | 97.78%       |
| Shift       | 90.99%       |

---

## 7. Analysis

The CNN achieved the highest accuracy among all models. This is expected because convolutional layers are designed to capture spatial features in images, which is important for handwritten digit recognition.

The MLP performed slightly worse because it does not preserve spatial structure.

The Transformer model performed well but slightly lower than CNN. This is likely because transformers usually need larger datasets to perform better.

For augmentation:
- Rotation caused a small drop in accuracy but remained relatively stable
- Shift caused a large drop, showing the model is sensitive to positional changes

---

## 8. Conclusion

CNN is the most effective model for MNIST in this setup. While transformers are powerful, they are not as efficient as CNNs on small datasets.

Data augmentation can impact performance, and large shifts can reduce accuracy significantly.

---

## 9. How to Run

```bash
python3 train.py --data_source huggingface --model cnn
python3 test.py --data_source huggingface --model cnn