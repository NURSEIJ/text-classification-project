# 02_preprocessing.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.datasets import fetch_20newsgroups

print("🔧 STARTING TEXT PREPROCESSING")
print("=" * 50)

# Download required NLTK data
print("Downloading NLTK data...")
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    print("✅ NLTK data downloaded successfully!")
except:
    print("⚠️  NLTK download had issues, but we'll continue anyway")

class TextPreprocessor:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            # Fallback stopwords if NLTK fails
            self.stop_words = set(['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
                                 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been'])
        
        self.stemmer = PorterStemmer()
        print("✅ Preprocessor initialized!")
    
    def clean_text(self, text):
        """Remove special characters and clean text"""
        if not text or text.isspace():
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def remove_stopwords(self, text):
        """Remove common stop words"""
        if not text:
            return ""
        words = text.split()
        filtered_words = [word for word in words if word not in self.stop_words]
        return ' '.join(filtered_words)
    
    def stem_text(self, text):
        """Reduce words to their root form"""
        if not text:
            return ""
        words = text.split()
        stemmed_words = [self.stemmer.stem(word) for word in words]
        return ' '.join(stemmed_words)
    
    def preprocess(self, texts):
        """Full preprocessing pipeline"""
        print(f"Preprocessing {len(texts)} documents...")
        cleaned_texts = []
        
        for i, text in enumerate(texts):
            # Show progress for large datasets
            if i % 500 == 0 and i > 0:
                print(f"  Processed {i} documents...")
                
            # Skip empty texts
            if not text or text.isspace():
                cleaned_texts.append('')
                continue
                
            # Apply all preprocessing steps
            cleaned = self.clean_text(text)
            cleaned = self.remove_stopwords(cleaned)
            cleaned = self.stem_text(cleaned)
            cleaned_texts.append(cleaned)
        
        print("✅ Preprocessing complete!")
        return cleaned_texts

def demonstrate_preprocessing():
    """Show before/after examples of preprocessing"""
    # Load a small sample of data
    categories = ['sci.space', 'comp.graphics', 'rec.sport.baseball']
    newsgroups = fetch_20newsgroups(subset='train', 
                                  categories=categories, 
                                  remove=('headers', 'footers', 'quotes'),
                                  shuffle=True, 
                                  random_state=42)
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Take first 3 documents to demonstrate
    sample_texts = newsgroups.data[:3]
    sample_categories = [newsgroups.target_names[target] for target in newsgroups.target[:3]]
    
    print("\n" + "=" * 50)
    print("PREPROCESSING DEMONSTRATION:")
    print("=" * 50)
    
    # Show before and after
    for i, (original_text, category) in enumerate(zip(sample_texts, sample_categories)):
        print(f"\n--- Document {i+1} ({category}) ---")
        
        print("BEFORE preprocessing:")
        print(f"  {original_text[:150]}...")
        print(f"  Length: {len(original_text)} characters")
        print(f"  Word count: {len(original_text.split())} words")
        
        # Preprocess
        cleaned = preprocessor.clean_text(original_text)
        no_stopwords = preprocessor.remove_stopwords(cleaned)
        final = preprocessor.stem_text(no_stopwords)
        
        print("AFTER preprocessing:")
        print(f"  {final[:150]}...")
        print(f"  Length: {len(final)} characters") 
        print(f"  Word count: {len(final.split())} words")
        
        print("-" * 40)

def test_preprocessing_pipeline():
    """Test the full preprocessing pipeline"""
    print("\n" + "=" * 50)
    print("TESTING FULL PIPELINE:")
    print("=" * 50)
    
    # Load data
    categories = ['sci.space', 'comp.graphics', 'rec.sport.baseball']
    newsgroups = fetch_20newsgroups(subset='train', 
                                  categories=categories, 
                                  remove=('headers', 'footers', 'quotes'))
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Preprocess all documents
    processed_texts = preprocessor.preprocess(newsgroups.data)
    
    # Show statistics
    original_total_chars = sum(len(text) for text in newsgroups.data)
    processed_total_chars = sum(len(text) for text in processed_texts)
    
    original_total_words = sum(len(text.split()) for text in newsgroups.data)
    processed_total_words = sum(len(text.split()) for text in processed_texts)
    
    print(f"\n📊 PREPROCESSING STATISTICS:")
    print(f"Original data - Characters: {original_total_chars:,}, Words: {original_total_words:,}")
    print(f"Processed data - Characters: {processed_total_chars:,}, Words: {processed_total_words:,}")
    print(f"Reduction: {((original_total_chars - processed_total_chars) / original_total_chars * 100):.1f}% in characters")
    print(f"Reduction: {((original_total_words - processed_total_words) / original_total_words * 100):.1f}% in words")
    
    return processed_texts

if __name__ == "__main__":
    # Run the demonstration
    demonstrate_preprocessing()
    
    # Test the full pipeline
    processed_data = test_preprocessing_pipeline()
    
    print("\n" + "=" * 50)
    print("✅ PREPROCESSING PHASE COMPLETED SUCCESSFULLY!")
    print("=" * 50)