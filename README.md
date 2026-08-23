# CNN Cat vs Dog Classifier

Convolutional Neural Network (CNN) jo images ko **Cat** ya **Dog** mein classify karta hai, Keras/TensorFlow use karke.

## 📁 Project Structure

```
cnn dataset/
├── training_set/
│   ├── cats/
│   └── dogs/
└── test_set/
    ├── cats/
    └── dogs/
```

## 🔧 Requirements

```bash
pip install tensorflow
```

Dependencies:
- `tensorflow`
- `keras`
- `numpy`

## 🧠 Model Architecture

| Layer | Details |
|---|---|
| Conv2D | 32 filters, (3,3), ReLU, input shape (64,64,3) |
| MaxPool2D | (2,2) |
| Conv2D | 32 filters, (3,3), ReLU |
| MaxPool2D | (2,2) |
| Flatten | — |
| Dense | 64, ReLU |
| Dense | 32, ReLU |
| Dense | 16, ReLU |
| Dense | 8, ReLU |
| Dense | 4, ReLU |
| Dense | 2, ReLU |
| Dense | 1, Sigmoid (output) |

**Compile settings:**
- Loss: `binary_crossentropy`
- Optimizer: `adam`

## 📊 Data Preprocessing

`ImageDataGenerator` ka use karke images augment aur rescale ki gayi hain:

- **Training data**: rescale (1/255), shear (0.2), zoom (0.2), horizontal flip
- **Test data**: sirf rescale (1/255)
- Target image size: `64x64`
- Batch size: `32`
- Class mode: `binary`

## 🚀 Training

```python
cnn.fit(
    train_generator,
    steps_per_epoch=2000,
    epochs=50,
    validation_data=test_generator
)
```

⚠️ **Note:** Dataset paths abhi local Windows machine ke hardcoded hain (`C:\Users\Lenovo\Downloads\...`). Dusre system par run karne se pehle in paths ko apne dataset ke actual location se replace karein.

## 🔍 Prediction (Single Image)

```python
img = image.load_img(image_path, target_size=(64,64))
img = image.img_to_array(img)
img = np.expand_dims(img, axis=0)
p = cnn.predict(img)

if p[0][0] < 0.5:
    print("dog")
else:
    print("cat")
```

## 📝 Kaise Run Karein

1. Dataset download karein (cat/dog images, `training_set` aur `test_set` folders mein).
2. Notebook mein dataset paths update karein.
3. Saare cells sequentially run karein.
4. Model train hone ke baad, ek test image ka path dekar prediction check karein.

## ⚠️ Known Issues / Improvements

- Dataset paths hardcoded hain — relative paths use karna better hoga.
- `steps_per_epoch=2000` hai, jo dataset size se mismatch ho sakta hai — actual training samples ke hisaab se adjust karein.
- Dense layers ka gradual step-down (64→32→16→8→4→2→1) unusual hai; typically ek ya do Dense layers hi kaafi hote hain CNN classifier ke liye.
- 50 epochs kaafi zyada ho sakte hain chhote dataset ke liye — overfitting ka risk hai; early stopping consider karein.
