# Fruit Classification using OpenCV and PyTorch

## Project Description

This project classifies fruit images using a Convolutional Neural Network (CNN) built with PyTorch.

The model is trained to recognize three fruit categories:

- Apple
- Cherry
- Tomato

OpenCV is used to display the prediction result.

---

## Dataset

Fruits-360 Dataset

Classes:

- Apple
- Cherry
- Tomato

---

## Technologies

- Python
- PyTorch
- OpenCV
- NumPy
- Pillow

---

## Project Structure

```
pythonProject/
│
├── dataset/
├── images/
├── model/
│   └── model.pth
├── model.py
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## Training

Run:

```bash
python train.py
```

---

## Prediction

Run:

```bash
python predict.py
```

---

## Output

Example:

```
Prediction: Apple
```