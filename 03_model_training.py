# 03_model_training.py
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Import our preprocessor
from preprocessor import TextPreprocessor

print("🤖 STARTING MACHINE LEARNING MODEL TRAINING")
print("=" * 50)

class TextClassifier:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.model = None
        self.model_name = ""
    
    def prepare_data(self):
        """Load and prepare the dataset"""
        print("Loading dataset...")
        categories = ['sci.space', 'comp.graphics', 'rec.sport.baseball']
        
        # Load training data
        newsgroups_train = fetch_20newsgroups(subset='train', 
                                            categories=categories,
                                            remove=('headers', 'footers', 'quotes'),
                                            shuffle=True, random_state=42)
        
        # Load test data
        newsgroups_test = fetch_20newsgroups(subset='test',
                                           categories=categories,
                                           remove=('headers', 'footers', 'quotes'),
                                           shuffle=True, random_state=42)
        
        print(f"✅ Data loaded: {len(newsgroups_train.data)} training, {len(newsgroups_test.data)} test documents")
        return (newsgroups_train.data, newsgroups_train.target,
                newsgroups_test.data, newsgroups_test.target,
                newsgroups_train.target_names)
    
    def train_naive_bayes(self, X_train, y_train):
        """Train Naive Bayes model"""
        print("\n🏗️  Training Naive Bayes model...")
        start_time = time.time()
        
        # Preprocess text
        X_train_clean = self.preprocessor.preprocess(X_train)
        
        # Convert text to numerical features
        print("Converting text to TF-IDF features...")
        X_train_vec = self.vectorizer.fit_transform(X_train_clean)
        
        # Train model
        self.model = MultinomialNB()
        self.model.fit(X_train_vec, y_train)
        self.model_name = "Naive Bayes"
        
        training_time = time.time() - start_time
        print(f"✅ Naive Bayes training completed in {training_time:.2f} seconds")
        
        return X_train_vec
    
    def train_svm(self, X_train, y_train):
        """Train SVM model"""
        print("\n🏗️  Training SVM model...")
        start_time = time.time()
        
        # Preprocess text
        X_train_clean = self.preprocessor.preprocess(X_train)
        
        # Convert text to numerical features
        print("Converting text to TF-IDF features...")
        X_train_vec = self.vectorizer.fit_transform(X_train_clean)
        
        # Train model (using linear SVM for efficiency)
        self.model = SVC(kernel='linear', probability=True, random_state=42)
        self.model.fit(X_train_vec, y_train)
        self.model_name = "SVM"
        
        training_time = time.time() - start_time
        print(f"✅ SVM training completed in {training_time:.2f} seconds")
        
        return X_train_vec
    
    def evaluate(self, X_test, y_test, target_names):
        """Evaluate the model on test data"""
        print(f"\n📊 Evaluating {self.model_name} model...")
        
        # Preprocess test data
        X_test_clean = self.preprocessor.preprocess(X_test)
        
        # Convert to features
        X_test_vec = self.vectorizer.transform(X_test_clean)
        
        # Make predictions
        predictions = self.model.predict(X_test_vec)
        probabilities = self.model.predict_proba(X_test_vec)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, predictions)
        print(f"🎯 Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
        
        # Detailed classification report
        print(f"\n📈 Detailed Classification Report for {self.model_name}:")
        print(classification_report(y_test, predictions, target_names=target_names))
        
        return accuracy, predictions, probabilities
    
    def plot_confusion_matrix(self, y_true, y_pred, target_names, title):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=target_names, yticklabels=target_names)
        plt.title(f'Confusion Matrix - {title}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

def compare_models():
    """Compare Naive Bayes and SVM models"""
    # Initialize classifier
    classifier = TextClassifier()
    
    # Prepare data
    X_train, y_train, X_test, y_test, target_names = classifier.prepare_data()
    
    print(f"\n📁 Dataset Overview:")
    print(f"   Training set: {len(X_train)} documents")
    print(f"   Test set: {len(X_test)} documents")
    print(f"   Categories: {target_names}")
    
    results = {}
    
    # Train and evaluate Naive Bayes
    print("\n" + "="*60)
    print("NAIVE BAYES MODEL")
    print("="*60)
    classifier.train_naive_bayes(X_train, y_train)
    nb_accuracy, nb_predictions, nb_probabilities = classifier.evaluate(X_test, y_test, target_names)
    results['Naive Bayes'] = nb_accuracy
    
    # Plot confusion matrix for Naive Bayes
    classifier.plot_confusion_matrix(y_test, nb_predictions, target_names, "Naive Bayes")
    
    # Train and evaluate SVM
    print("\n" + "="*60)
    print("SUPPORT VECTOR MACHINE (SVM) MODEL")
    print("="*60)
    classifier.train_svm(X_train, y_train)
    svm_accuracy, svm_predictions, svm_probabilities = classifier.evaluate(X_test, y_test, target_names)
    results['SVM'] = svm_accuracy
    
    # Plot confusion matrix for SVM
    classifier.plot_confusion_matrix(y_test, svm_predictions, target_names, "SVM")
    
    # Compare results
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    for model, accuracy in results.items():
        print(f"   {model}: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # Find best model
    best_model = max(results, key=results.get)
    print(f"\n🏆 Best performing model: {best_model}")
    
    return results, classifier

def demonstrate_predictions(classifier, X_test, y_test, target_names, num_samples=3):
    """Show some example predictions"""
    print("\n" + "="*60)
    print("EXAMPLE PREDICTIONS")
    print("="*60)
    
    X_test_clean = classifier.preprocessor.preprocess(X_test[:num_samples])
    X_test_vec = classifier.vectorizer.transform(X_test_clean)
    predictions = classifier.model.predict(X_test_vec)
    probabilities = classifier.model.predict_proba(X_test_vec)
    
    for i in range(num_samples):
        print(f"\n📄 Sample {i+1}:")
        print(f"   True category: {target_names[y_test[i]]}")
        print(f"   Predicted category: {target_names[predictions[i]]}")
        print(f"   Confidence: {probabilities[i][predictions[i]]:.3f}")
        
        print("   All category probabilities:")
        for j, prob in enumerate(probabilities[i]):
            print(f"      {target_names[j]}: {prob:.3f}")
        print("-" * 50)

if __name__ == "__main__":
    # Compare both models
    results, best_classifier = compare_models()
    
    # Prepare data for demonstration
    X_train, y_train, X_test, y_test, target_names = best_classifier.prepare_data()
    
    # Show predictions with the best model
    demonstrate_predictions(best_classifier, X_test, y_test, target_names)
    
    print("\n" + "="*60)
    print("✅ MODEL TRAINING PHASE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\n🎉 Your text classification system is now working!")
    print("You can classify documents into three categories:")
    for category in target_names:
        print(f"   • {category}")