# Cat vs Dog Image Classifier

This project trains a model to look at a photo and decide whether it shows a **cat** or a **dog**.

## How it works

1. **Data:** The dataset has 1,000 labelled images: 800 for training and 200 for validation, split evenly between cats and dogs.
2. **Preprocessing:** Images are resized and normalized. Training images are also flipped at random to add variety.
3. **Model:** Instead of training from scratch, the project starts with a ResNet18 already trained on ImageNet. Its last layer is replaced with a single output, and the whole network is then fine-tuned.
4. **Training:** `train.py` runs for 10 epochs and saves the weights with the best validation accuracy to `best_model.pth`.
5. **Prediction:** `predict.py` loads those weights and turns the output into a probability. Above 0.5 means dog, otherwise cat.

## Tech stack

| Tool | Used for |
|------|----------|
| Python 3.12+ | Programming language |
| PyTorch | Training and running the model |
| Torchvision | Pretrained ResNet18, image transforms and dataset loading |
| Pillow | Opening images for prediction |
| DVC | Versioning the dataset |

## How to run

### 1. Set up

```bash
git clone https://github.com/druvpat01/binary_image_classification.git
cd binary_image_classification

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Predict an image

A trained model (`best_model.pth`) is included, so you can try this without training. Set the image path in the last line of `predict.py`:

```python
predict_image("path/to/your/image.jpg")
```

Then run:

```bash
python predict.py
```

The result is printed in this format:

```
Prediction: dog | 98.50% confidence
```

### 3. Train the model (optional)

The images are not stored in Git. They are tracked with DVC in local storage, so to train on another machine, add your own images in this layout:

```
data/
├── train/
│   ├── cats/
│   └── dogs/
└── val/
    ├── cats/
    └── dogs/
```

Then run:

```bash
python train.py
```

This overwrites `best_model.pth`. A GPU is used automatically if one is available.
