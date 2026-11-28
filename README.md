# Thai Character Image Recognition

A group coursework project that classifies images of six Thai characters with similar shapes, and compares two approaches:

- **Handcrafted features** (Project 2): HOG and Radon transform features classified with K-Nearest Neighbors
- **Learned features** (Project 3): a Convolutional Neural Network in PyTorch

On a dataset of 120 images, HOG + Radon + KNN reaches 95.0% accuracy in 5-fold cross-validation, HOG alone reaches 88.3%, and the CNN averages 94.2% validation accuracy over ten random seeds.

## Dataset

`data/train` holds 120 black-and-white bitmap images, 20 for each of 6 classes. The images vary in size (13 to 56 pixels wide, 18 to 90 pixels high).

| Class | Character | Name | Samples |
| :---: | :---: | --- | --- |
| 1 | ฌ | cho choe | ![class 1](docs/images/class1.png) |
| 2 | ข | kho khai | ![class 2](docs/images/class2.png) |
| 3 | ซ | so so | ![class 3](docs/images/class3.png) |
| 4 | ใ | sara ai mai muan | ![class 4](docs/images/class4.png) |
| 5 | ไ | sara ai mai malai | ![class 5](docs/images/class5.png) |
| 6 | ฃ | kho khuat | ![class 6](docs/images/class6.png) |

`data/test` holds one sample test image per class (`class1.png` to `class6.png`). They were rendered from the Loma Bold font, so they are not part of the training set.

## Methods

| Notebook | Features | Classifier |
| --- | --- | --- |
| [`01_hog_radon_knn.ipynb`](notebooks/01_hog_radon_knn.ipynb) | HOG + Radon transform (22,468 dimensions) | KNN (k = 1) |
| [`02_hog_knn.ipynb`](notebooks/02_hog_knn.ipynb) | HOG only (6,084 dimensions), added to compare against HOG + Radon | KNN (k = 1) |
| [`03_cnn.ipynb`](notebooks/03_cnn.ipynb) | Learned by the CNN (3 convolution layers with batch normalization and max pooling) | 3 fully connected layers |

Every notebook resizes the images to 128x128 first. The HOG notebooks invert the image and apply a morphological closing before extracting features. The CNN is trained full batch for 20 epochs with SGD (learning rate 0.01, momentum 0.9).

## Results

| Method | Evaluation | Accuracy |
| --- | --- | :---: |
| HOG + Radon + KNN | 30% test split (36 images) | 100% |
| HOG + Radon + KNN | 5-fold cross-validation (120 images) | 95.0% |
| HOG + KNN | 30% test split (36 images) | 83.3% |
| HOG + KNN | 5-fold cross-validation (120 images) | 88.3% |
| CNN | 10% validation split (12 images) | 100% |

Predictions for the six sample images in `data/test` (characters in a font the models never saw):

| Method | Correct | Misclassified |
| --- | :---: | --- |
| HOG + Radon + KNN | 5 of 6 | ไ |
| HOG + KNN | 2 of 6 | ข, ใ, ไ, ฃ |
| CNN | 4 of 6 | ข, ใ |

What the results show:

- Adding the Radon transform makes KNN clearly more accurate than HOG alone.
- The dataset is small. The CNN validation split has only 12 images, so one image is worth 8.3%, and the result depends on the random seed: seeds 0 to 9 give 75% to 100% accuracy (94.2% on average). The 100% in the table is the result of the seed set in the notebook (42).
- On the unseen font, most errors are between characters with similar shapes: ใ and ไ (all three methods), and ข and ฃ (the CNN and HOG alone).

## How to run

### Google Colab

Open a notebook directly from GitHub. The data paths cell near the top clones this repository when it cannot find the `data` folder.

- [01_hog_radon_knn.ipynb](https://colab.research.google.com/github/FongSW/ImageTR/blob/main/notebooks/01_hog_radon_knn.ipynb)
- [02_hog_knn.ipynb](https://colab.research.google.com/github/FongSW/ImageTR/blob/main/notebooks/02_hog_knn.ipynb)
- [03_cnn.ipynb](https://colab.research.google.com/github/FongSW/ImageTR/blob/main/notebooks/03_cnn.ipynb)

### Locally

Tested with Python 3.13 and 3.14.

```bash
git clone https://github.com/FongSW/ImageTR.git
cd ImageTR
pip install -r requirements.txt
jupyter notebook
```

Then open a notebook in `notebooks/` and run all cells in order.

- `01_hog_radon_knn.ipynb` and `02_hog_knn.ipynb` have three parts: training (extract features from the training images), testing (classify the test image and print `Answer is [class]`), and accuracy (measure accuracy and try different values of k).
- `03_cnn.ipynb` has eight parts: Import Library, Data Loader, Training & Validating Set Generation, Model, Defining Learning Algorithm, Training Model, Testing, and Executing Model with Testing Image.

### Using your own images

Every notebook has a data paths cell near the top. Change it in that one place:

```python
DATA_DIR = ROOT + '/data/train'              # training images
TEST_IMAGE = ROOT + '/data/test/class3.png'  # image to classify
```

- The training folder must be laid out as `<DATA_DIR>/<class 1-6>/<01-20>.bmp`.
- A test image should show a dark character on a white background, cropped tightly around the character.

## Repository structure

```text
├── notebooks/
│   ├── 01_hog_radon_knn.ipynb   Project 2: HOG + Radon + KNN
│   ├── 02_hog_knn.ipynb         Variant of Project 2 with HOG only
│   └── 03_cnn.ipynb             Project 3: CNN
├── data/
│   ├── train/<1-6>/<01-20>.bmp  Training images, one folder per class
│   └── test/class<1-6>.png      Sample test images
├── models/
│   └── thai_char_cnn.pt         CNN trained during the original project
├── docs/images/                 Images used in this README
├── requirements.txt
└── LICENSE
```

### Saved model

`models/thai_char_cnn.pt` is the CNN that was trained and saved from the Project 3 notebook during the original coursework, with the settings used at that time, so it is not the output of the current `03_cnn.ipynb`. It classifies 85.8% of the 120 training images correctly. The notebooks do not use it.

The file is a whole `Net` object saved with `torch.save(model, ...)`, not a state dict. To load it, define the `Net` class first (run the **Model** cell of `03_cnn.ipynb`), then:

```python
model = torch.load('models/thai_char_cnn.pt', weights_only=False)
model.eval()
```

## Lessons learned

The CNN in `03_cnn.ipynb` has two design mistakes. They are kept as in the original coursework and recorded here with the fix.

### 1. No activation between the fully connected layers

The classifier applies `fc1`, `fc2` and `fc3` one after another with only dropout in between:

```python
x = self.fc1(x)
x = self.drop_out(x)
x = self.fc2(x)
x = self.fc3(x)
```

A linear layer followed directly by another linear layer is still one linear function, so these three layers can represent nothing more than a single `Linear(9216, 7)`. The network pays for the extra layers anyway: they hold 9.72 of its 9.73 million parameters, which is why the saved model is 39 MB.

Best practice: put a nonlinear activation such as ReLU after every hidden layer, and size the hidden layers to the amount of data. 108 training images do not need hidden layers of 1,000 and 500 units.

### 2. Seven outputs for six classes

The labels are the folder numbers 1 to 6. `CrossEntropyLoss` expects class indices that start at 0, so the output layer was given 7 units to make index 6 valid. Output 0 is never a target, the model can still predict a class 0 that does not exist, and the layer size no longer says how many classes there are.

Best practice: convert the labels to 0 to N-1 when loading the data, give the output layer exactly N units, and convert back only when showing a result.

### Corrected version

```python
NUM_CLASSES = 6

class Net(Module):
    def __init__(self):
        super().__init__()
        self.cnn_layers = Sequential(...)  # unchanged

        self.classifier = Sequential(
            Dropout(),
            Linear(36 * 16 * 16, 128),
            ReLU(inplace=True),            # activation after the hidden layer
            Dropout(),
            Linear(128, NUM_CLASSES),      # one output per class
        )

    def forward(self, x):
        x = self.cnn_layers(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)
```

with the labels shifted when loading (`labels.append(class_id - 1)`) and shifted back when printing (`prediction + 1`).

Trained with the same settings as the notebook over seeds 0 to 9:

| Version | Parameters | Mean validation accuracy |
| --- | :---: | :---: |
| Original | 9,731,699 | 94.2% |
| Corrected | 1,191,242 | 95.0% |

The accuracy difference is one validation image in one of the ten runs, which is too small to call an improvement. The clear gain is that the corrected network reaches the same accuracy with about one eighth of the parameters.

## Course and team

- **Course:** 06026163 Image Transformation and Recognition
- **Institution:** School of Information Technology, King Mongkut's Institute of Technology Ladkrabang (KMITL)
- **Instructor:** Asst. Prof. Dr. Taravichet Titijaroonroj
- **Term:** academic year 2020 (classes started January 2021)

Group name: **Khon Phan Suea Chai Kere** (คนพันธุ์เสือใจเกเร)

| Name | Student ID |
| --- | --- |
| Punlawat Leecharoen | 62070256 |
| Weeravat Buachoom | 62070271 |
| Smith Cheablam | 62070276 |
| Siripakorn Warawunsunthara | 62070280 |

## License

The code in this repository (the notebooks) is released under the [MIT License](LICENSE).

The license covers the code only. It does not cover the images in `data/` and `docs/images/`.
