# Lessons learned

This project was submitted as coursework in 2021 and revised in 2026. Reviewing it turned up a number of mistakes. They are recorded here so the reasoning is not lost: what happened, why it matters, and what to do instead.

Each lesson has a status:

- **Fixed in v2.0:** the revised notebooks no longer have the problem.
- **Kept, documented:** the original design is still in the notebooks, because changing it would change what the project is. The better approach is described here.
- **Partly fixed in v2.0:** part of the problem is fixed; the document says which part is not.

The submitted version is tagged [`v1.0-coursework-2021`](https://github.com/FongSW/ImageTR/tree/v1.0-coursework-2021) and the revised version [`v2.0`](https://github.com/FongSW/ImageTR/tree/v2.0). To see everything that changed between them: [v1.0-coursework-2021...v2.0](https://github.com/FongSW/ImageTR/compare/v1.0-coursework-2021...v2.0).

| # | Lesson | Status |
| :---: | --- | --- |
| 1 | Features on different scales were concatenated, so HOG had no effect | Kept, documented |
| 2 | The HOG window covers only a quarter of the image | Kept, documented |
| 3 | The value of k was chosen with a regressor | Fixed in v2.0 |
| 4 | Accuracy was reported from a single small split | Fixed in v2.0 |
| 5 | No activation between the fully connected layers | Kept, documented |
| 6 | Seven outputs for six classes | Kept, documented |
| 7 | The learning rate was too high and the loss was never looked at | Fixed in v2.0 |
| 8 | The model was evaluated in training mode | Fixed in v2.0 |
| 9 | No seed, an unstratified split and no test set | Partly fixed in v2.0 |
| 10 | Saved notebook outputs did not match the code | Fixed in v2.0 |
| 11 | The project could not be run by anyone else | Fixed in v2.0 |
| 12 | The model was saved as a whole pickled object | Kept, documented |

## Handcrafted features and KNN

### 1. Features on different scales were concatenated, so HOG had no effect

**What happened.** `01_hog_radon_knn.ipynb` appends the 16,384 Radon values to the 6,084 HOG values and gives the result to KNN. HOG values lie between 0 and 1. Radon values are sums of pixels along a line and go up to 128.

**Why it matters.** KNN compares images by Euclidean distance, which adds up the squared differences of all features. A feature with large values dominates the sum. Measured on the 120 training images:

- A Radon vector is about 800 times longer than a HOG vector.
- HOG contributes 0.0013% of the squared distance between two images on average, and never more than 0.015%.
- KNN on the Radon values alone gives exactly the same prediction as KNN on HOG + Radon, for all 120 images in cross-validation and all 6 sample test images.

So the "HOG + Radon" result is really the Radon result. The HOG half of the pipeline is computed and then ignored.

**Better practice.** Bring feature blocks to a comparable scale before joining them, and check what each block contributes by testing it alone. An ablation like the one below would have exposed the problem immediately.

### 2. The HOG window covers only a quarter of the image

**What happened.** The HOG descriptor uses a 64 x 64 window and is computed at one position, `locations = ((10, 20),)`. The image is 128 x 128, so HOG only sees the region from (10, 20) to (74, 84). The figure in `01_hog_radon_knn.ipynb` shows the window in red.

**Why it matters.** Most of each character is outside the window, including the parts that separate similar characters. This is why HOG alone looked weak.

**Better practice.** Make the descriptor cover the whole object, and look at what a feature extractor actually sees before trusting it.

### What lessons 1 and 2 cost

5-fold cross-validated accuracy with k = 1, and correct predictions on the 6 sample test images:

| Features | Cross-validation | Sample images |
| --- | :---: | :---: |
| HOG window (as in notebook 02) | 88.3% | 2 of 6 |
| Radon only | 95.0% | 5 of 6 |
| HOG window + Radon, unscaled (as in notebook 01) | 95.0% | 5 of 6 |
| HOG window + Radon, each block scaled to unit length | 89.2% | 2 of 6 |
| HOG window + Radon, every feature standardized | 95.0% | 4 of 6 |
| HOG over the full image | 95.8% | 3 of 6 |
| HOG over the full image + Radon, each block scaled to unit length | 97.5% | 4 of 6 |

The full-image HOG uses a 128 x 128 window with a block stride of 8, which gives 8,100 values.

How to read this table:

- Fixing the window lifts HOG alone from 88.3% to 95.8%. The weakness was the window, not HOG.
- Scaling alone does not help while the HOG window is poor: it lets the weak HOG block pull the result down to 89.2%.
- With both fixed, the combination reaches 97.5%, the best cross-validated result here.
- One image is worth 0.83% in cross-validation, so 95.0%, 95.8% and 97.5% differ by one to three images. The ranking is suggestive, not proven.
- The sample images do not follow the same ranking. Radon alone does best on them, and they are only six images in a font the training set does not contain.

### 3. The value of k was chosen with a regressor

**What happened.** The loop that compares values of k used `KNeighborsRegressor` and reported its `.score()` as accuracy.

**Why it matters.** A regressor averages the labels of the neighbours. Neighbours of class 2 and class 4 give 3, which is a different character. Class numbers are names, not quantities. And `.score()` of a regressor is R², not accuracy, so the table did not show what its heading claimed.

**Better practice.** Use a classifier for a classification problem, and know what a library's default `.score()` returns before reporting it.

**Status.** Fixed in v2.0: the loop uses `KNeighborsClassifier` and adds 5-fold cross-validation.

### 4. Accuracy was reported from a single small split

**What happened.** The accuracy came from one 70/30 split, with 36 test images.

**Why it matters.** With so few images, the result depends on which images land in the test split. The split gives 100% for HOG + Radon and 83.3% for HOG, while cross-validation over all 120 images gives 95.0% and 88.3%. The train accuracy for k = 1 was also reported, but it is always 100% because the nearest neighbour of a training image is itself.

**Better practice.** On a small dataset, use cross-validation and report it next to any single split. If k is chosen by looking at the test split, that split is no longer an honest test.

**Status.** Fixed in v2.0: both numbers are reported.

## Convolutional neural network

### 5. No activation between the fully connected layers

**What happened.** The classifier applies `fc1`, `fc2` and `fc3` one after another with only dropout in between:

```python
x = self.fc1(x)
x = self.drop_out(x)
x = self.fc2(x)
x = self.fc3(x)
```

**Why it matters.** A linear layer followed directly by another linear layer is still one linear function, so these three layers can represent nothing more than a single `Linear(9216, 7)`. The network pays for the extra layers anyway: they hold 9.72 of its 9.73 million parameters, which is why the saved model is 39 MB.

**Better practice.** Put a nonlinear activation such as ReLU after every hidden layer, and size the hidden layers to the amount of data. 108 training images do not need hidden layers of 1,000 and 500 units.

### 6. Seven outputs for six classes

**What happened.** The labels are the folder numbers 1 to 6. `CrossEntropyLoss` expects class indices that start at 0, so the output layer was given 7 units to make index 6 valid.

**Why it matters.** Output 0 is never a target, the model can still predict a class 0 that does not exist, and the layer size no longer says how many classes there are.

**Better practice.** Convert the labels to 0 to N-1 when loading the data, give the output layer exactly N units, and convert back only when showing a result.

### Corrected version for lessons 5 and 6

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

### 7. The learning rate was too high and the loss was never looked at

**What happened.** The optimizer used a learning rate of 0.07. The training loop stored the loss of every epoch but never printed or plotted it.

**Why it matters.** With current PyTorch versions the original code diverges: the loss grows until it becomes NaN, in every run that was tried, and the accuracy falls to 0%. Nothing in the original notebook would have shown this, because the only output was a progress bar and one final number.

**Better practice.** Plot the training and validation loss on every run. A loss that rises or turns into NaN means the learning rate is too high. Start low and raise it only while training stays stable.

**Status.** Fixed in v2.0: the learning rate is 0.01 and the loss curves are plotted.

One thing the plot teaches: the validation loss falls much more slowly than the training loss, and this is not overfitting. The training loss is measured in training mode and the validation loss in evaluation mode. Batch normalization's running averages change only a little per step, and after 20 steps they are still catching up. Measured in evaluation mode, the loss on the training images at the end is 0.46, close to the validation loss of 0.52. Compare like with like before drawing a conclusion from two curves.

### 8. The model was evaluated in training mode

**What happened.** The original notebook measured accuracy without calling `model.eval()`.

**Why it matters.** In training mode, dropout still zeroes half of the values at random, so the reported accuracy changes from one call to the next and is lower than what the model can do. The validation images were also passed through the model in training mode on every epoch, which let batch normalization update its statistics from validation data.

**Better practice.** Call `model.eval()` and use `torch.no_grad()` for anything that measures or uses the model, and switch back with `model.train()` before training again.

**Status.** Fixed in v2.0.

### 9. No seed, an unstratified split and no test set

**What happened.** The split and the weight initialisation were random on every run, the split did not keep the classes balanced, and the accuracy was measured on the 12 validation images.

**Why it matters.** The result was not repeatable. The output saved in the original notebook said 83.33%, while the file name in its save cell said `model91.67%.pt`. Even now, seeds 0 to 9 give anywhere from 75% to 100%. One image out of 12 is worth 8.3%, so a single run says very little.

**Better practice.** Fix the random seeds, stratify the split, and report the mean over several seeds or folds. Keep a separate test set that is used once, at the end, and never for decisions.

**Status.** Partly fixed in v2.0: the seed is fixed, the split is stratified and the spread over seeds is reported. There is still no separate test set, so the validation accuracy is an optimistic estimate.

## Working practice

### 10. Saved notebook outputs did not match the code

**What happened.** Cells had been run out of order and edited afterwards. The HOG-only notebook used a variable (`featureTs`) that was never defined in it, so it failed with a `NameError` when run from the top. The k table went up to 19 while the code looped to 16. A cell that was entirely commented out still showed an output. The README said 25 epochs and the code said 20.

**Why it matters.** A reader cannot tell which numbers belong to the code in front of them, and results that depend on leftover state cannot be reproduced.

**Better practice.** Before committing a notebook, restart the kernel and run all cells from the top. If it does not run cleanly, it is not finished.

**Status.** Fixed in v2.0: all notebooks run from top to bottom and their saved outputs come from that run.

### 11. The project could not be run by anyone else

**What happened.** The notebooks read from personal Google Drive paths, the test images they used were not in the repository, and `requirements.txt` contained prose lines and a package name that does not exist (`cv-python`).

**Why it matters.** Work that only runs on the author's machine cannot be checked, reused or shown.

**Better practice.** Use paths relative to the repository, keep the data the code needs next to it, and test the installation instructions in a fresh environment.

**Status.** Fixed in v2.0.

### 12. The model was saved as a whole pickled object

**What happened.** The trained model was saved with `torch.save(model, path)`, and a second file with an untrained copy of the network was committed next to it.

**Why it matters.** A whole-object pickle can only be loaded when a class with the same name and layout is defined first, and loading a pickle from an untrusted source can run arbitrary code. Two 39 MB binaries also make up almost the entire size of the repository history.

**Better practice.** Save `model.state_dict()` and keep the class definition in code. Publish large files as release assets instead of committing them.

**Status.** Kept, documented. The untrained file was removed in v2.0. The trained file is kept as it was saved in 2021.
