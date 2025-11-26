"""
RNN (LSTM) News Topic Classification on Reuters Dataset
Assignment 2: Recurrent Neural Network Implementation
Dataset: Reuters Newswire - 11,228 newswires from Reuters, labeled with 46 topics
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing import sequence
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# Load Reuters dataset
print("\n=== Loading Reuters Newswire Dataset ===")
max_features = 15000  # Balanced vocabulary size
maxlen = 250  # Balanced sequence length

(x_train, y_train), (x_test, y_test) = keras.datasets.reuters.load_data(
    num_words=max_features
)

# Dataset information
print(f"Training samples: {len(x_train)}")
print(f"Test samples: {len(x_test)}")
print(f"Number of categories: {len(np.unique(y_train))}")
print(f"Average newswire length: {np.mean([len(x) for x in x_train]):.2f} words")

# Pad sequences to the same length
print("\n=== Preprocessing Data ===")
x_train = sequence.pad_sequences(x_train, maxlen=maxlen)
x_test = sequence.pad_sequences(x_test, maxlen=maxlen)

# Convert labels to categorical (46 categories)
num_classes = len(np.unique(y_train))
y_train_cat = keras.utils.to_categorical(y_train, num_classes)
y_test_cat = keras.utils.to_categorical(y_test, num_classes)

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")
print(f"Number of classes: {num_classes}")

# Build optimized Bidirectional LSTM model (faster training)
print("\n=== Building Optimized Bidirectional LSTM Model ===")
model = keras.Sequential([
    # Embedding layer
    layers.Embedding(max_features, 200, input_length=maxlen),
    layers.SpatialDropout1D(0.3),
    
    # Bidirectional LSTM layers (faster than 3 layers)
    layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2)),
    layers.BatchNormalization(),
    
    layers.Bidirectional(layers.LSTM(64, dropout=0.3, recurrent_dropout=0.2)),
    layers.BatchNormalization(),
    
    # Dense layers
    layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    
    # Output layer (46 classes for Reuters)
    layers.Dense(num_classes, activation='softmax')
])

# Compile model with optimized settings
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
    loss='categorical_crossentropy',
    metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy')]
)

# Model summary
print(model.summary())

# Training with optimized settings for speed
print("\n=== Training Optimized Bidirectional LSTM Model ===")
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=5,
    restore_best_weights=True,
    mode='max'
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

checkpoint = keras.callbacks.ModelCheckpoint(
    'best_lstm_reuters_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=0
)

history = model.fit(
    x_train, y_train_cat,
    batch_size=128,  # Larger batch for faster training
    epochs=25,  # Reasonable epochs with early stopping
    validation_split=0.2,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# Evaluate model
print("\n=== Evaluating Model ===")
test_loss, test_accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")

# Predictions
y_pred_prob = model.predict(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)

# Classification report (showing top 10 classes for readability)
print("\n=== Classification Report (Top 10 Classes) ===")
top_classes = np.argsort(np.bincount(y_test))[-10:]
mask = np.isin(y_test, top_classes)
print(classification_report(y_test[mask], y_pred[mask]))

# Overall accuracy per class
print("\n=== Per-Class Accuracy ===")
for i in range(min(10, num_classes)):
    mask = y_test == i
    if mask.sum() > 0:
        acc = (y_pred[mask] == i).sum() / mask.sum()
        print(f"Class {i}: {acc:.4f} ({mask.sum()} samples)")

# Save model
model.save('lstm_reuters_model.h5')
print("\nModel saved as 'lstm_reuters_model.h5'")

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('lstm_training_history.png')
print("Training history plot saved as 'lstm_training_history.png'")

# Test with sample predictions
print("\n=== Testing with Sample Predictions ===")
word_index = keras.datasets.reuters.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

def decode_newswire(encoded_newswire):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_newswire])

# Show a few predictions
for i in range(5):
    sample_newswire = decode_newswire(x_test[i])
    predicted_class = y_pred[i]
    actual_class = y_test[i]
    confidence = y_pred_prob[i][predicted_class]
    
    print(f"\nSample {i+1}:")
    print(f"Newswire: {sample_newswire[:100]}...")
    print(f"Predicted Topic: {predicted_class} (confidence: {confidence:.4f})")
    print(f"Actual Topic: {actual_class}")
    print(f"Correct: {'✓' if predicted_class == actual_class else '✗'}")

print("\n=== LSTM Training Complete ===")
