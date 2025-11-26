# Setup Instructions for Deep Learning Assignment

## Prerequisites
- Python 3.8 or higher
- Git installed on your system
- GitHub account

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install tensorflow numpy matplotlib scikit-learn
```

## Step 2: Run the Models

### CNN Image Classification (Fashion-MNIST)
```bash
python cnn_image_classification.py
```

This will:
- Download Fashion-MNIST dataset automatically (70,000 clothing images)
- Train the CNN model
- Save the model as `cnn_fashion_mnist_model.h5`
- Generate training history plot

### RNN News Topic Classification (Reuters)
```bash
python rnn_sentiment_analysis.py
```

This will:
- Download Reuters Newswire dataset automatically (11,228 news articles)
- Train the LSTM model for 46-class classification
- Save the model as `lstm_reuters_model.h5`
- Generate training history plot

## Step 3: Push to GitHub

### Initialize Git Repository
```bash
git init
git add .
git commit -m "Initial commit: CNN and RNN implementations"
```

### Create GitHub Repository
1. Go to https://github.com/new
2. Create a new repository (e.g., "deep-learning-assignment")
3. Don't initialize with README (we already have one)

### Push to GitHub
```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name.

## Step 4: Google Colab

### Upload Notebooks to Colab
1. Go to https://colab.research.google.com/
2. Upload `CNN_Fashion_MNIST.ipynb`
3. Upload `RNN_Reuters_Classification.ipynb`
4. Run all cells in each notebook
5. Enable GPU: Runtime → Change runtime type → GPU

### Export as PDF
1. In Colab, go to File → Print
2. Save as PDF
3. Submit the PDF files

## Expected Results

### CNN Model (Fashion-MNIST)
- Training samples: 60,000
- Test samples: 10,000
- Classes: 10 (clothing items)
- Expected accuracy: 90-93%
- Training time: 10-20 minutes (CPU), 3-5 minutes (GPU)

### RNN Model (Reuters)
- Training samples: 8,982
- Test samples: 2,246
- Classes: 46 (news topics)
- Expected accuracy: 75-80%
- Training time: 15-25 minutes (CPU), 5-10 minutes (GPU)

## Troubleshooting

### GPU Support
If you have a GPU and want to use it:
```python
import tensorflow as tf
print("GPU Available:", tf.config.list_physical_devices('GPU'))
```

### Memory Issues
If you encounter memory errors:
- Reduce batch size in the training code
- Use Google Colab with GPU runtime

### Dataset Download Issues
If datasets fail to download:
- Check your internet connection
- Try running the code again (datasets are cached after first download)

## File Structure
```
├── cnn_image_classification.py       # CNN implementation (Fashion-MNIST)
├── rnn_sentiment_analysis.py         # LSTM implementation (Reuters)
├── CNN_Fashion_MNIST.ipynb           # Jupyter notebook for CNN
├── RNN_Reuters_Classification.ipynb  # Jupyter notebook for RNN
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── SETUP_INSTRUCTIONS.md             # This file
└── .gitignore                        # Git ignore rules
```

## Submission Checklist
- [ ] Both models trained successfully
- [ ] GitHub repository created
- [ ] Code pushed to GitHub
- [ ] Colab notebooks executed
- [ ] PDFs exported from Colab
- [ ] GitHub link submitted
- [ ] PDF files submitted

## Contact
For any issues or questions, refer to the assignment guidelines or contact your instructor.

---
**Assignment Due Date:** November 15th, 2025, 11:59 PM
