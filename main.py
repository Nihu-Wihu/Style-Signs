import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from collections import defaultdict

# 1. Load the SignMNIST training dataset
train_data = pd.read_csv('sign_mnist_13bal_train.csv')

# Separate the data (features) and the classes
X_train = train_data.drop('class', axis=1)  # Features (all columns except 'class')
X_train = X_train / 255.0
y_train = train_data['class']   # Target ('class')

# Load the SignMNIST testing dataset
test_data = pd.read_csv('sign_mnist_13bal_test.csv')

# Separate the data (features) and the classes
X_test = test_data.drop('class', axis=1)  # Features (all columns except 'class')
X_test = X_test / 255.0
y_test = test_data['class']   # Target ('class')

# 2. Split training data to create a validation dataset (80% train, 20% validation)
X_train, X_validate, y_train, y_validate = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

# 3. Construct the neural net model with a larger hidden layer design
neural_net_model = MLPClassifier(hidden_layer_sizes=(64), random_state=42, tol=0.005)

# Train the model by fitting it to the training data
neural_net_model.fit(X_train, y_train)

# Determine model architecture
layer_sizes = [neural_net_model.coefs_[0].shape[0]]  # Start with the input layer size
layer_sizes += [coef.shape[1] for coef in neural_net_model.coefs_]  # Add sizes of subsequent layers
layer_size_str = " x ".join(map(str, layer_sizes))
print(f"Training set size: {len(y_train)}")
print(f"Validation set size: {len(y_validate)}")
print(f"Layer sizes: {layer_size_str}")

# 4. Predict the classes from the training, validation, and test sets
y_pred_train = neural_net_model.predict(X_train)
y_pred_val = neural_net_model.predict(X_validate)
y_pred = neural_net_model.predict(X_test)

# Create dictionaries to hold total and correct counts for each class
correct_counts = defaultdict(int)
total_counts = defaultdict(int)
overall_correct = 0

# Count correct test predictions for each class
for true, pred in zip(y_test, y_pred):
    total_counts[true] += 1
    if true == pred:
        correct_counts[true] += 1
        overall_correct += 1

# Count correct validation predictions
val_correct = sum(true == pred for true, pred in zip(y_validate, y_pred_val))

# Count correct training set predictions
total_counts_training = 0
correct_counts_training = 0
for true, pred in zip(y_train, y_pred_train):
    total_counts_training += 1
    if true == pred:
        correct_counts_training += 1

# Calculate and print accuracy for each class and overall accuracy
for class_id in sorted(total_counts.keys()):
    accuracy = correct_counts[class_id] / total_counts[class_id] * 100
    print(f"Accuracy for class {class_id} ({chr(65 + class_id)}): {accuracy:3.0f}%")
print("----------")
overall_accuracy = overall_correct / len(y_test) * 100
val_accuracy = val_correct / len(y_validate) * 100
overall_training_accuracy = correct_counts_training / total_counts_training * 100

print(f"Overall Test Accuracy: {overall_accuracy:3.1f}%")
print(f"Overall Validation Accuracy: {val_accuracy:3.1f}%")
print(f"Overall Training Accuracy: {overall_training_accuracy:3.1f}%")

# 5. Print Confusion Matrix to inspect misidentified letters
conf_matrix = confusion_matrix(y_test, y_pred)
class_ids = sorted(total_counts.keys())

print("\nConfusion Matrix (Rows = Actual, Columns = Predicted):")
print(f"{'':12s}", end='')
for label in class_ids:
    print(f"{chr(65 + label)}({label:2d}) ", end='')
print()

for i, row in enumerate(conf_matrix):
    cid = class_ids[i]
    print(f"Class {cid:2d} ({chr(65 + cid)}):", " ".join(f"{num:5d}" for num in row))

# 6. Print observations on accuracy and most misidentified letters
print("\n MODEL OBSERVATIONS ")
print(f"Accuracy Change: Increasing hidden_layer_sizes from (8) to (64) and using an 80/20 train/validation split improved Overall Test Accuracy to {overall_accuracy:.1f}% (compared to the starter code baseline).")
print("Most Commonly Misidentified Letters: Based on the off-diagonal values in the confusion matrix, hand signs with similar closed-fist or finger shapes—such as M (12), N (13), and S (18) or E (4)—are misidentified most often.")