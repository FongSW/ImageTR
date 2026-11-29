# Thai Character Image Recognition

A group coursework project that classifies images of six Thai characters with similar shapes, and compares two approaches:

- **Handcrafted features** (Project 2): HOG and Radon transform features classified with K-Nearest Neighbors
- **Learned features** (Project 3): a Convolutional Neural Network in PyTorch

On a dataset of 120 images, HOG + Radon + KNN reaches 95.0% accuracy in 5-fold cross-validation, HOG alone reaches 88.3%, and the CNN averages 94.2% validation accuracy over ten random seeds. A later review found that the Radon features alone account for the first result, among other mistakes recorded under [Lessons learned](#lessons-learned).

## Dataset

`data/train` holds 120 black-and-white bitmap images, 20 for each of 6 classes. The images were provided by the instructor as course material. They vary in size (13 to 56 pixels wide, 18 to 90 pixels high).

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

- The Radon features carry the handcrafted result. In the combined notebook the Radon values are so much larger than the HOG values that HOG has no effect on the prediction: Radon alone gives exactly the same answers. See [lessons learned](docs/lessons-learned.md).
- HOG alone is weaker mainly because its window covers only a quarter of the image, not because HOG is a poor feature.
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
├── docs/
│   ├── lessons-learned.md       Mistakes found in the project and how to avoid them
│   └── images/                  Images used in this README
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

Reviewing the project in 2026 turned up mistakes in the features, the evaluation, the network and the way the work was organised. [docs/lessons-learned.md](docs/lessons-learned.md) records each one with what happened, why it matters and what to do instead. The main ones:

- **Unscaled features:** HOG and Radon values were joined without scaling, so KNN ignored HOG completely.
- **HOG window:** the descriptor covered only a quarter of each image.
- **Wrong tool for choosing k:** a regressor was used, so the reported score was R² and not accuracy.
- **CNN design:** no activation between the fully connected layers, and 7 outputs for 6 classes.
- **CNN training and evaluation:** a learning rate that diverges, no loss curve, evaluation in training mode, and no fixed seed.
- **Reproducibility:** notebooks that did not run from the top, personal file paths, and a requirements file that could not be installed.

Some of these are fixed in the current version and some are kept as in the original and documented. The document says which.

## Versions

| Tag | Contents |
| --- | --- |
| [`v1.0-coursework-2021`](https://github.com/FongSW/ImageTR/tree/v1.0-coursework-2021) | The project as submitted in 2021 |
| [`v2.0`](https://github.com/FongSW/ImageTR/tree/v2.0) | The 2026 revision: runnable notebooks, corrected evaluation, English documentation and the lessons learned |

To see everything that changed between them: [v1.0-coursework-2021...v2.0](https://github.com/FongSW/ImageTR/compare/v1.0-coursework-2021...v2.0).

The results in this README come from `v2.0`. The main differences from the submitted version are that k is chosen with a classifier and cross-validation, the CNN learning rate is 0.01 instead of 0.07, the CNN is evaluated in evaluation mode with a fixed seed, and the data is read from this repository instead of Google Drive.

## Course and team

- **Course:** 06026163 Image Transformation and Recognition
- **Institution:** School of Information Technology, King Mongkut's Institute of Technology Ladkrabang (KMITL)
- **Instructor:** Asst. Prof. Taravichet Titijaroonroj, Ph.D.
- **Term:** second semester of academic year 2020 (April–May 2021)

Group name: **Khon Phan Suea Chai Kere** (คนพันธุ์เสือใจเกเร)

| Name | Student ID |
| --- | --- |
| Punlawat Leecharoen | 62070256 |
| Weeravat Buachoom | 62070271 |
| Smith Cheablam | 62070276 |
| Siripakorn Warawunsunthara | 62070280 |

## References

- N. Dalal and B. Triggs, [Histograms of Oriented Gradients for Human Detection](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf), CVPR 2005
- scikit-image, [Radon transform](https://scikit-image.org/docs/stable/auto_examples/transform/plot_radon_transform.html)
- scikit-learn, [Nearest Neighbors](https://scikit-learn.org/stable/modules/neighbors.html), [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [Preprocessing data](https://scikit-learn.org/stable/modules/preprocessing.html)
- S. Ioffe and C. Szegedy, [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167), 2015
- N. Srivastava et al., [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html), JMLR 2014
- PyTorch, [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) and [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)

## License

The code in this repository (the notebooks) is released under the [MIT License](LICENSE).

The license covers the code only. It does not cover the images in `data/` and `docs/images/`.
