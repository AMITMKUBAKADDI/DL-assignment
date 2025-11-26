# Deep Learning Models Overview

## Project Summary
This project implements two fundamental deep learning architectures for different tasks:
1. **CNN (Convolutional Neural Network)** for Image Classification
2. **RNN (Recurrent Neural Network)** for Text Classification

---

## 1. CNN Model - Image Classification

### Dataset: Fashion MNIST
- **Type**: Grayscale images of clothing items
- **Training Samples**: 60,000 images
- **Test Samples**: 10,000 images
- **Image Size**: 28x28 pixels
- **Classes**: 10 categories
  - T-shirt/top, Trouser, Pullover, Dress, Coat
  - Sandal, Shirt, Sneaker, Bag, Ankle boot

### Model Architecture
```
Input Layer (28x28x1)
    ↓
Conv2D (32 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (128 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Flatten
    ↓
Dense (256 units) + ReLU + Dropout(0.5)
    ↓
Dense (128 units) + ReLU + Dropout(0.5)
    ↓
Output Dense (10 units) + Softmax
```

### Training Configuration
- **Optimizer**: Adam
- **Loss Function**: Sparse Categorical Crossentropy
- **Batch Size**: 128
- **Epochs**: 20 (with early stopping)
- **Validation Split**: 20%
- **Data Augmentation**: 
  - Random rotation (±10 degrees)
  - Random zoom (±10%)
  - Random width/height shift (±10%)

### Results
- **Test Accuracy**: 92.26%
- **Test Loss**: 0.2186
- **Training Time**: ~15-20 minutes
- **Saved Model**: `fashion_mnist_cnn_model.h5`

### Key Features
- 3 convolutional layers for feature extraction
- MaxPooling for dimensionality reduction
- Dropout for regularization
- Data augmentation to prevent overfitting

---

## 2. RNN Model - Text Classification

### Dataset: Reuters Newswire
- **Type**: News articles text data
- **Training Samples**: 8,982 newswires
- **Test Samples**: 2,246 newswires
- **Average Length**: 145 words per article
- **Classes**: 46 news topics
  - Economics, Politics, Sports, Technology, etc.
- **Challenge**: Highly imbalanced dataset (some classes have only 3-5 samples)

### Model Architecture (Optimized Version)
```
Input Layer (sequence of word indices)
    ↓
Embedding (15,000 vocab → 200 dimensions)
    ↓
SpatialDropout1D (0.3)
    ↓
Bidirectional LSTM (128 units) + Dropout(0.3)
    ↓
BatchNormalization
    ↓
Bidirectional LSTM (64 units) + Dropout(0.3)
    ↓
BatchNormalization
    ↓
Dense (256 units) + ReLU + L2 Regularization
    ↓
Dropout (0.5)
    ↓
Dense (128 units) + ReLU
    ↓
Dropout (0.4)
    ↓
Output Dense (46 units) + Softmax
```

### Training Configuration
- **Optimizer**: Adam (learning_rate=0.001, clipnorm=1.0)
- **Loss Function**: Categorical Crossentropy
- **Batch Size**: 128
- **Epochs**: 25 (with early stopping)
- **Validation Split**: 20%
- **Vocabulary Size**: 15,000 most common words
- **Sequence Length**: 250 words (padded/truncated)

### Results (Current Trained Model)
- **Test Accuracy**: 59.97%
- **Test Loss**: 1.6677
- **Training Time**: ~15-20 minutes
- **Saved Model**: `lstm_reuters_model.h5`

### Results (Optimized Model - Not Yet Trained)
- **Expected Accuracy**: 70-75%
- **Expected Training Time**: ~20-25 minutes
- **Improvements**: Bidirectional processing, better regularization

### Key Features
- Bidirectional LSTM reads text forward and backward
- Word embeddings convert words to dense vectors
- Gradient clipping prevents exploding gradients
- Multiple dropout layers for regularization
- Batch normalization for stable training

---

## Comparison

| Aspect | CNN Model | RNN Model |
|--------|-----------|-----------|
| **Task** | Image Classification | Text Classification |
| **Dataset** | Fashion MNIST | Reuters Newswire |
| **Input Type** | 28x28 grayscale images | Sequences of words |
| **Classes** | 10 (balanced) | 46 (imbalanced) |
| **Architecture** | Convolutional layers | LSTM layers |
| **Test Accuracy** | 92.26% | 59.97% (70-75% optimized) |
| **Training Time** | ~15-20 min | ~15-25 min |
| **Key Strength** | Spatial pattern recognition | Sequential pattern recognition |
| **Challenge** | Overfitting on small data | Class imbalance |

---

## Technologies Used

### Framework & Libraries
- **TensorFlow/Keras**: 2.20.0
- **NumPy**: Array operations
- **Matplotlib**: Visualization
- **scikit-learn**: Metrics and evaluation

### Hardware
- **CPU Training**: Intel processor with AVX2 support
- **GPU**: Not used (CPU-only training)

---

## Files Generated

### CNN Model
- `fashion_mnist_cnn_model.h5` - Trained model
- `cnn_training_history.png` - Training curves
- `cnn_image_classification.py` - Source code

### RNN Model
- `lstm_reuters_model.h5` - Trained model
- `best_lstm_reuters_model.h5` - Best checkpoint (optimized)
- `lstm_training_history.png` - Training curves
- `rnn_sentiment_analysis.py` - Source code

---

## How to Use

### Run CNN Training
```bash
python cnn_image_classification.py
```

### Run RNN Training
```bash
python rnn_sentiment_analysis.py
```

### Load Saved Models
```python
from tensorflow import keras

# Load CNN model
cnn_model = keras.models.load_model('fashion_mnist_cnn_model.h5')

# Load RNN model
rnn_model = keras.models.load_model('lstm_reuters_model.h5')
```

---

## Key Takeaways

1. **CNN excels at image tasks** - 92% accuracy on Fashion MNIST
2. **RNN handles sequential data** - Text classification with temporal dependencies
3. **Dataset matters** - Balanced classes (CNN) vs imbalanced (RNN) affects accuracy
4. **Architecture choice** - Convolutional for spatial, Recurrent for sequential
5. **Regularization is crucial** - Dropout, batch norm, data augmentation prevent overfitting

---

## Future Improvements

### CNN
- Try deeper architectures (ResNet, VGG)
- Experiment with different optimizers
- Add more data augmentation

### RNN
- Use pre-trained embeddings (GloVe, Word2Vec)
- Add attention mechanism
- Try Transformer architecture
- Handle class imbalance with weighted loss
- Use BERT or other pre-trained language models
