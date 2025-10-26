# final_system.py - Complete Text Classification System
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import time

print("=" * 70)
print("🎯 TEXT CLASSIFICATION SYSTEM FOR TOPIC MODELING")
print("=" * 70)

class TextPreprocessor:
    def __init__(self):
        try:
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set(['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to'])
        self.stemmer = PorterStemmer()
    
    def clean_text(self, text):
        if not text: return ""
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return ' '.join(text.split())
    
    def remove_stopwords(self, text):
        if not text: return ""
        words = text.split()
        filtered_words = [word for word in words if word not in self.stop_words]
        return ' '.join(filtered_words)
    
    def stem_text(self, text):
        if not text: return ""
        words = text.split()
        stemmed_words = [self.stemmer.stem(word) for word in words]
        return ' '.join(stemmed_words)
    
    def preprocess(self, texts):
        cleaned_texts = []
        for text in texts:
            if not text: 
                cleaned_texts.append('')
                continue
            cleaned = self.clean_text(text)
            cleaned = self.remove_stopwords(cleaned)
            cleaned = self.stem_text(cleaned)
            cleaned_texts.append(cleaned)
        return cleaned_texts

class TextClassificationSystem:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.model = None
        self.model_name = ""
    
    def load_data(self, categories=None):
        """Load the 20 Newsgroups dataset"""
        if categories is None:
            categories = ['sci.space', 'comp.graphics', 'rec.sport.baseball']
        
        print("📊 Loading dataset...")
        train_data = fetch_20newsgroups(subset='train', categories=categories, 
                                      remove=('headers', 'footers', 'quotes'))
        test_data = fetch_20newsgroups(subset='test', categories=categories, 
                                     remove=('headers', 'footers', 'quotes'))
        
        print(f"✅ Dataset loaded successfully!")
        print(f"   • Training documents: {len(train_data.data)}")
        print(f"   • Test documents: {len(test_data.data)}")
        print(f"   • Categories: {', '.join(train_data.target_names)}")
        
        return train_data, test_data
    
    def train_and_evaluate(self, train_data, test_data, model_type='naive_bayes'):
        """Train and evaluate the chosen model"""
        print(f"\n🤖 Training {model_type.upper()} model...")
        
        # Preprocess text
        X_train_clean = self.preprocessor.preprocess(train_data.data)
        X_test_clean = self.preprocessor.preprocess(test_data.data)
        
        # Convert to features
        X_train_vec = self.vectorizer.fit_transform(X_train_clean)
        X_test_vec = self.vectorizer.transform(X_test_clean)
        
        # Train model
        start_time = time.time()
        
        if model_type == 'naive_bayes':
            self.model = MultinomialNB()
            self.model_name = "Naive Bayes"
        else:  # svm
            self.model = SVC(kernel='linear', probability=True, random_state=42)
            self.model_name = "Support Vector Machine"
        
        self.model.fit(X_train_vec, train_data.target)
        training_time = time.time() - start_time
        
        # Evaluate model
        predictions = self.model.predict(X_test_vec)
        accuracy = accuracy_score(test_data.target, predictions)
        
        print(f"✅ {self.model_name} training completed in {training_time:.2f} seconds")
        print(f"🎯 Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
        
        return accuracy, predictions
    
    def detailed_evaluation(self, test_data, predictions):
        """Provide detailed evaluation metrics"""
        print(f"\n📈 Detailed Classification Report - {self.model_name}:")
        print("=" * 60)
        print(classification_report(test_data.target, predictions, 
                                  target_names=test_data.target_names))
        
        # Confusion matrix analysis
        cm = confusion_matrix(test_data.target, predictions)
        print(f"\n🔄 Confusion Matrix Analysis:")
        print("=" * 60)
        
        for i, category in enumerate(test_data.target_names):
            correct = cm[i, i]
            total = cm[i].sum()
            accuracy = correct / total
            print(f"   {category:<20}: {correct}/{total} correct ({accuracy:.1%})")
    
    def predict_new_text(self, text):
        """Predict category for new text"""
        if self.model is None:
            print("❌ No model trained yet!")
            return
        
        # Preprocess and predict
        cleaned_text = self.preprocessor.preprocess([text])[0]
        text_vec = self.vectorizer.transform([cleaned_text])
        prediction = self.model.predict(text_vec)[0]
        probability = self.model.predict_proba(text_vec)[0]
        
        return prediction, probability

def main():
    # Initialize the system
    system = TextClassificationSystem()
    
    # Load data
    train_data, test_data = system.load_data()
    
    # Train and evaluate Naive Bayes
    print("\n" + "=" * 70)
    print("1. NAIVE BAYES MODEL")
    print("=" * 70)
    nb_accuracy, nb_predictions = system.train_and_evaluate(train_data, test_data, 'naive_bayes')
    system.detailed_evaluation(test_data, nb_predictions)
    
    # Train and evaluate SVM
    print("\n" + "=" * 70)
    print("2. SUPPORT VECTOR MACHINE MODEL")
    print("=" * 70)
    svm_accuracy, svm_predictions = system.train_and_evaluate(train_data, test_data, 'svm')
    system.detailed_evaluation(test_data, svm_predictions)
    
    # Compare models
    print("\n" + "=" * 70)
    print("📊 MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(f"   Naive Bayes: {nb_accuracy:.3f} ({nb_accuracy*100:.1f}%)")
    print(f"   SVM: {svm_accuracy:.3f} ({svm_accuracy*100:.1f}%)")
    
    best_model = "Naive Bayes" if nb_accuracy >= svm_accuracy else "SVM"
    best_accuracy = max(nb_accuracy, svm_accuracy)
    
    print(f"\n🏆 BEST PERFORMING MODEL: {best_model} ({best_accuracy:.1%} accuracy)")
    
    # Demo predictions
    print("\n" + "=" * 70)
    print("🔍 DEMO: PREDICTING NEW TEXTS")
    print("=" * 70)
    
    demo_texts = [
        "The new graphics card has amazing rendering capabilities for 3D models and video games",
        "The baseball team won the championship with a home run in the ninth inning last night", 
        "NASA announced new discoveries about Mars rover and the possibility of water on the planet",
        "Computer algorithms and space exploration both require advanced mathematics and programming"
    ]
    
    # Use the best model for predictions
    if best_model == "Naive Bayes":
        system.train_and_evaluate(train_data, test_data, 'naive_bayes')
    else:
        system.train_and_evaluate(train_data, test_data, 'svm')
    
    for i, text in enumerate(demo_texts, 1):
        prediction_idx, probabilities = system.predict_new_text(text)
        predicted_category = test_data.target_names[prediction_idx]
        confidence = probabilities[prediction_idx]
        
        print(f"\n📝 Example {i}:")
        print(f"   Text: '{text}'")
        print(f"   🎯 Predicted category: {predicted_category}")
        print(f"   💪 Confidence: {confidence:.3f}")
        
        # Show all probabilities
        print("   📊 All category probabilities:")
        for j, prob in enumerate(probabilities):
            print(f"      • {test_data.target_names[j]}: {prob:.3f}")

if __name__ == "__main__":
    main()
    print("\n" + "=" * 70)
    print("✅ PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\n🎉 Your NLP Text Classification System is ready!")
    print("📚 You can classify documents into these topics:")
    print("   • Computer Graphics")
    print("   • Baseball Sports") 
    print("   • Space Science")
    print("\n🚀 Next step: Create GitHub repository and project report.")