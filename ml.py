import keras
import tensorflow as tf
from config import MODEL_PATH 
from models import JobOffer 
import unicodedata

def offer_to_text(o: JobOffer) -> str:
    """Converts a job offer into a single text string for the model to learn from."""
    parts = [o.title, o.seniority, o.work_mode, o.location or "", *o.required_skills, *o.nice_to_have_skills]
    text = " ".join(parts).lower().replace("ł", "l")  # "ł" does not decompose automatically
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

def to_tensor(texts: list[str]): 
    return tf.constant([[t] for t in texts]) # shape (number of offers, 1)

def build_model(texts: list[str]) -> keras.Model: 
    vectorizer = keras.layers.TextVectorization(max_tokens=2000, output_mode="multi_hot") 
    vectorizer.adapt(texts) # builds the vocabulary from your offers
    model = keras.Sequential([ 
        keras.Input(shape=(1,), dtype="string"), 
        vectorizer, # transforms text into a multi-hot vector of words
        keras.layers.Dense(16, activation="relu"), 
        keras.layers.Dropout(0.3), 
        keras.layers.Dense(1, activation="sigmoid"), # probability of "interested"
    ]) 
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]) 
    return model 

def load() -> keras.Model: 
    return keras.models.load_model(MODEL_PATH)

def predict(model: keras.Model, offers: list[JobOffer]) -> list[float]: 
    texts = [offer_to_text(o) for o in offers] 
    return [float(p) for p in model.predict(to_tensor(texts), verbose=0)[:, 0]]
