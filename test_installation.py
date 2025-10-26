# test_installation.py
try:
    import pandas as pd
    import sklearn
    import nltk
    import matplotlib
    import seaborn
    import jupyter
    print("🎉 All libraries installed successfully!")
    print("You're ready to start the project!")
except ImportError as e:
    print(f"❌ Error: {e}")
    print("You need to install the missing library")