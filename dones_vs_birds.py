import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

# -----------------------------
# Configuration
# -----------------------------
BASE_DIR = r"D:\Projects\DroneOrBird\data"
CATEGORIES = ["Drone", "Bird"]
IMG_SIZE = 100
MODEL_PATH = "bird_or_drone_model.keras"

# -----------------------------
# Data Preparation
# -----------------------------
def load_images():
    """Reads images from the directory and prepares labeled training data."""
    data = []
    for category in CATEGORIES:
        folder = os.path.join(BASE_DIR, category)
        class_num = CATEGORIES.index(category)
        for img_name in os.listdir(folder):
            try:
                img_path = os.path.join(folder, img_name)
                img_array = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img_array is None:
                    continue
                resized_img = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                data.append([resized_img, class_num])
            except Exception as e:
                print(f"Error reading {img_name}: {e}")
                continue
    return data


print("Loading images...")
training_data = load_images()
print(f"Loaded {len(training_data)} samples.")

# Shuffle and split
np.random.shuffle(training_data)

X = np.array([item[0] for item in training_data]).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
y = np.array([item[1] for item in training_data])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# -----------------------------
# Model Definition
# -----------------------------
model = keras.Sequential([
    keras.layers.Rescaling(1.0 / 255, input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    keras.layers.Flatten(),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(2, activation="softmax")
])

optimizer = keras.optimizers.Adam(learning_rate=0.003)
model.compile(
    optimizer=optimizer,
    loss=keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# -----------------------------
# Training
# -----------------------------
print("Training model...")
history = model.fit(
    X_train,
    y_train,
    epochs=25,
    validation_split=0.2,
    batch_size=15,
    verbose=1
)

# -----------------------------
# Evaluation
# -----------------------------
val_loss, val_acc = model.evaluate(X_test, y_test, verbose=1)
print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}")

# -----------------------------
# Visualization
# -----------------------------
plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.show()

# -----------------------------
# Example Predictions
# -----------------------------
predictions = model.predict(X_test)
predicted_classes = np.argmax(predictions, axis=1)

idx = 10  # choose any test image index
plt.imshow(X_test[idx, :, :, 0], cmap="gray")
plt.title(f"Predicted: {CATEGORIES[predicted_classes[idx]]}, Actual: {CATEGORIES[y_test[idx]]}")
plt.show()

# -----------------------------
# Save & Reload Model
# -----------------------------
model.save(MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# Example reload
loaded_model = tf.keras.models.load_model(MODEL_PATH)
print("Model reloaded successfully.")

# -----------------------------
# Classification Report
# -----------------------------
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

print("\nClassification Report:")
print(classification_report(y_test, predicted_classes, target_names=CATEGORIES))

cm = confusion_matrix(y_test, predicted_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CATEGORIES)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()
