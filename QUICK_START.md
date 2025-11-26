# Quick Start Guide

## 🚀 Fast Setup (3 Steps)

### 1. Install Dependencies
```bash
pip install tensorflow numpy matplotlib scikit-learn seaborn
```

### 2. Run Models Locally (Optional)
```bash
# CNN - Fashion-MNIST (Clothing Classification)
python cnn_image_classification.py

# RNN - Reuters (News Topic Classification)
python rnn_sentiment_analysis.py
```

### 3. Push to GitHub
```bash
git init
git add .
git commit -m "Deep Learning Assignment: CNN (Fashion-MNIST) and RNN (Reuters)"
git remote add origin YOUR_GITHUB_REPO_URL
git push -u origin main
```

## 📊 Datasets Used

### 1. Fashion-MNIST (CNN)
- **Type:** Image Classification
- **Size:** 70,000 grayscale images (28x28 pixels)
- **Classes:** 10 clothing categories
  - T-shirt/top, Trouser, Pullover, Dress, Coat
  - Sandal, Shirt, Sneaker, Bag, Ankle boot
- **Expected Accuracy:** 90-93%

### 2. Reuters Newswire (RNN)
- **Type:** Text Classification
- **Size:** 11,228 news articles
- **Classes:** 46 news topics
- **Expected Accuracy:** 75-80%

## 🎯 For Google Colab

1. Upload notebooks to Colab:
   - `CNN_Fashion_MNIST.ipynb`
   - `RNN_Reuters_Classification.ipynb`

2. Enable GPU:
   - Runtime → Change runtime type → GPU

3. Run all cells

4. Export as PDF:
   - File → Print → Save as PDF

## ✅ Submission Checklist

- [ ] Install dependencies
- [ ] Test models (optional)
- [ ] Create GitHub repository
- [ ] Push code to GitHub
- [ ] Run notebooks in Colab
- [ ] Export PDFs from Colab
- [ ] Submit GitHub link
- [ ] Submit PDF files

## 📝 What Makes These Datasets Unique?

Unlike the commonly used CIFAR-10 and IMDB datasets:

1. **Fashion-MNIST** is specifically designed for:
   - Benchmarking machine learning algorithms
   - More challenging than regular MNIST digits
   - Real-world fashion item classification

2. **Reuters Newswire** offers:
   - Multi-class classification (46 classes vs binary)
   - Real news articles from Reuters
   - Imbalanced dataset (realistic scenario)
   - More complex than sentiment analysis

## 🎓 Assignment Details

- **Due Date:** November 15th, 2025, 11:59 PM
- **Total Marks:** 25 (CNN: 10, RNN: 10, Submission: 5)
- **Submission:** GitHub link + Colab PDFs

---

**Need help?** Check `SETUP_INSTRUCTIONS.md` for detailed instructions.
