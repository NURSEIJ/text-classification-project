# 01_data_exploration.py
from sklearn.datasets import fetch_20newsgroups
import pandas as pd

print("📊 STARTING DATA EXPLORATION")
print("=" * 50)

# Load a small subset to start (3 categories for simplicity)
categories = ['sci.space', 'comp.graphics', 'rec.sport.baseball']

print("Loading 20 Newsgroups dataset...")
newsgroups = fetch_20newsgroups(subset='train', 
                              categories=categories, 
                              remove=('headers', 'footers', 'quotes'), 
                              shuffle=True, 
                              random_state=42)

print("✅ Dataset loaded successfully!")
print("\n" + "=" * 50)
print("DATASET INFORMATION:")
print("=" * 50)

# Basic information about the dataset
print(f"Number of documents: {len(newsgroups.data)}")
print(f"Number of categories: {len(newsgroups.target_names)}")
print(f"Categories: {newsgroups.target_names}")

print("\n" + "=" * 50)
print("SAMPLE DOCUMENTS:")
print("=" * 50)

# Let's look at some sample documents
for i in range(3):  # Show first 3 documents
    print(f"\n--- Document {i+1} ---")
    print(f"Category: {newsgroups.target_names[newsgroups.target[i]]}")
    print(f"Content preview: {newsgroups.data[i][:200]}...")  # First 200 characters
    print(f"Length: {len(newsgroups.data[i])} characters")

print("\n" + "=" * 50)
print("CATEGORY DISTRIBUTION:")
print("=" * 50)

# Check how many documents per category
category_counts = {}
for i, target in enumerate(newsgroups.target):
    category_name = newsgroups.target_names[target]
    if category_name in category_counts:
        category_counts[category_name] += 1
    else:
        category_counts[category_name] = 1

for category, count in category_counts.items():
    print(f"{category}: {count} documents")

print("\n" + "=" * 50)
print("DATA EXPLORATION COMPLETE!")
print("=" * 50)
print("\n" + "=" * 50)
print("CHECKING TEST DATA:")
print("=" * 50)

# Load test data
newsgroups_test = fetch_20newsgroups(subset='test', 
                                   categories=categories, 
                                   remove=('headers', 'footers', 'quotes'), 
                                   shuffle=True, 
                                   random_state=42)

print(f"Test set size: {len(newsgroups_test.data)} documents")
print(f"Training set size: {len(newsgroups.data)} documents")
print(f"Total documents: {len(newsgroups.data) + len(newsgroups_test.data)}")

# Test set distribution
test_counts = {}
for target in newsgroups_test.target:
    category_name = newsgroups_test.target_names[target]
    test_counts[category_name] = test_counts.get(category_name, 0) + 1

print("\nTest set distribution:")
for category, count in test_counts.items():
    print(f"{category}: {count} documents")