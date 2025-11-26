# Deep Learning Assignment - CNN and RNN Models

This repository contains implementations of two deep learning models:
1. **CNN (Convolutional Neural Network)** - Image Classification on Fashion-MNIST Dataset
2. **RNN (LSTM)** - News Topic Classification on Reuters Dataset

## Project Structure
```
├── cnn_image_classification.py       # CNN model for Fashion-MNIST
├── rnn_sentiment_analysis.py         # LSTM model for Reuters news
├── CNN_Fashion_MNIST.ipynb           # Jupyter notebook for CNN
├── RNN_Reuters_Classification.ipynb  # Jupyter notebook for RNN
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
└── SETUP_INSTRUCTIONS.md             # Detailed setup guide
```

## Datasets
- **Fashion-MNIST**: 70,000 grayscale images (28x28) of clothing items in 10 categories (60,000 training, 10,000 test)
- **Reuters Newswire**: 11,228 newswires labeled with 46 different topics (8,982 training, 2,246 test)

## Requirements
```bash
pip install -r requirements.txt
```

## Usage

### CNN Image Classification (Fashion-MNIST)
```bash
python cnn_image_classification.py
```

### RNN News Topic Classification (Reuters)
```bash
python rnn_sentiment_analysis.py
```

## Model Architectures

### CNN Model (Fashion-MNIST)
- 3 Convolutional blocks with BatchNormalization
- MaxPooling and Dropout layers
- Dense layers with 256 and 128 units
- 10-class softmax output
- Expected accuracy: 90-93%

### RNN (LSTM) Model (Reuters)
- Embedding layer (10,000 vocabulary)
- 2 stacked LSTM layers (128 and 64 units)
- BatchNormalization and Dropout
- Dense layers with 128 and 64 units
- 46-class softmax output
- Expected accuracy: 75-80%

## Results
Both models include:
- Training/validation accuracy and loss curves
- Classification reports
- Confusion matrices
- Sample predictions with visualizations

## Author
Deep Learning Assignment - November 2025
