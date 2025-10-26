# Text Classification System for Topic Modeling

## 📋 Project Overview
This project implements a complete NLP system for multi-class text classification and topic modeling. The system can automatically categorize documents into predefined topics with high accuracy.

## 🎯 Results
- **Best Model**: Naive Bayes
- **Accuracy**: 87.7%
- **Categories**: Computer Graphics, Baseball Sports, Space Science
- **Training Data**: 1,774 documents
- **Test Data**: 1,180 documents

## 📊 Performance by Category
| Category | Accuracy | Precision | Recall | F1-Score |
|----------|----------|-----------|--------|----------|
| comp.graphics | 88.2% | 0.87 | 0.88 | 0.88 |
| rec.sport.baseball | 92.7% | 0.87 | 0.93 | 0.90 |
| sci.space | 82.2% | 0.89 | 0.82 | 0.85 |

## 🚀 Quick Start
```bash
# Install requirements
pip install -r requirements.txt

# Run the complete system
python final_system.py