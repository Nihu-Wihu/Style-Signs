# Styles & Signs: American Sign Language Classifier

**Demo (.zip):** https://github.com/Nihu-Wihu/Style-Signs/archive/refs/heads/main.zip

### How to Run the Demo
1. Download and unzip the project using the **Demo** link above.
2. Open a terminal inside the unzipped `Style-Signs-main` folder.
3. Install the required libraries and run the script:
   ```bash
   pip install -r requirements.txt
   python main.py
   ```

<img width="540" height="292" alt="Screenshot2026-12-035 08 03PM" src="https://github.com/user-attachments/assets/17b3a622-0003-470a-8534-4d20d40fb259" />


### Overview
In this Python machine learning project, I built and trained a Multi-Layer Perceptron (`MLPClassifier`) neural network using **pandas** and **scikit-learn** to classify 28×28 grayscale images of American Sign Language (ASL) hand signs from the balanced **SignMNIST** dataset. By normalizing pixel values, tuning the hidden layer architecture, and evaluating predictions with a confusion matrix, I analyzed how well a neural network distinguishes between similar hand shapes.

### Project Requirements & Features
This project includes:
- **SignMNIST Dataset Integration & Normalization:** Loading `sign_mnist_13bal_train.csv` and `sign_mnist_13bal_test.csv` with `pandas`, separating target labels (`class`) from pixel features, and scaling pixel intensities (`0–255`) to `0.0–1.0`.
- **Train / Validation Split:** Splitting the training dataset into 80% training and 20% validation subsets (`test_size=0.2`, `random_state=42`) to monitor generalization during model development.
- **Tuned Neural Network Architecture:** Expanding the `MLPClassifier` hidden layer size from `(8)` to `(64)` (`784 x 64 x 24`) with `tol=0.005` so the model can capture finer hand and finger details.
- **Multi-Set Accuracy Evaluation:** Calculating and printing per-class test accuracies alongside overall training, validation, and test accuracy percentages.
- **Data Exploration Visualizations:** Inspecting dataset balance, raw pixel grids, and 10-image class samples using **matplotlib** and **NumPy** utility scripts.

### Extensions
- **Confusion Matrix & Letter Mapping:** Added a formatted confusion matrix using `sklearn.metrics.confusion_matrix` with automatic ASCII character mapping (`chr(65 + class_id)`) to pinpoint exact letter-to-letter misidentifications (such as similar closed-fist signs like `M`, `N`, `S`, and `E`).
- **Model Observations Summary:** Programmatically compared final test accuracy against the starter code baseline and printed an analysis of the most commonly confused signs.

### Dataset & Attributions
- **Girls Who Code** Machine Learning Starter Code & Utility Scripts.
- **SignMNIST Dataset (`sign_mnist_13bal_train.csv`, `sign_mnist_13bal_test.csv`):** Balanced 13-samples-per-class subset of the Sign Language MNIST dataset, available on [OpenML (ID: 45082)](https://www.openml.org/search?type=data&status=active&id=45082).

---

### File Overview
- **`main.py`**: Preprocesses the SignMNIST datasets, trains the 64-node `MLPClassifier`, prints accuracy and confusion matrix results, and outputs model observations.

- **`ClassViewer.py`**: Displays a 2×5 grid of the first 10 hand-sign images for a selected `class_number` (`python ClassViewer.py`).

- **`DataDumper.py`**: Loads the training dataset, normalizes features, and prints a summary table of rows and columns (`python DataDumper.py`).

- **`DisplayClassHist.py`**: Plots a histogram of class frequencies across `sign_mnist_13bal_train.csv` to verify dataset balance (`python DisplayClassHist.py`).

- **`ShowPixelGrid.py`**: Visualizes a single 28×28 hand-sign image overlaid with its numerical pixel intensities (`python ShowPixelGrid.py`).

- **`sign_mnist_13bal_train.csv` & `sign_mnist_13bal_test.csv`**: Balanced training and testing datasets containing 13 grayscale sample images per ASL letter class.
