from sklearn.feature_extraction.text import TfidfVectorizer
from services.datasetService import create_dataframe
from sklearn.preprocessing import LabelEncoder

df = create_dataframe()

def vetorizador():
    tfidf = TfidfVectorizer()
    x = df["sintomas"].astype(str)
    tfidf.fit(x)
    return tfidf

def vectorize():
    vectorizion = TfidfVectorizer()
    x = df["sintomas"].astype(str)
    
    vectorizion.fit(x)
    x_tfidf = vectorizion.transform(x)
    
    return x_tfidf

def encode_Y():
    label_encoder = LabelEncoder()
    y = df["diagnostico"].astype(str)
    y_encoded = label_encoder.fit_transform(y)
    return y_encoded