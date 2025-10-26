# preprocessor.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data once
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
except:
    pass

class TextPreprocessor:
    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            # Fallback stopwords if NLTK fails
            self.stop_words = set(['a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
                                 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been'])
        self.stemmer = PorterStemmer()
    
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
        cleaned_texts = []
        for text in texts:
            if not text or text.isspace():
                cleaned_texts.append('')
                continue
                
            cleaned = self.clean_text(text)
            cleaned = self.remove_stopwords(cleaned)
            cleaned = self.stem_text(cleaned)
            cleaned_texts.append(cleaned)
        
        return cleaned_texts