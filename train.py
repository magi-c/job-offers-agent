import numpy as np 
import db 
import ml 
from config import MODEL_PATH 
from models import JobOffer 

MIN_EXAMPLES = 10

def main() -> None: 
    conn = db.connect() 
    rows = db.labeled(conn) 
    labels = [r["label"] for r in rows] 
    if len(rows) < MIN_EXAMPLES or len(set(labels)) < 2: 
        print(f"Not enough labeled offers: {len(rows)}. Need at least {MIN_EXAMPLES}, including 'y' and 'n' ratings.") 
        return 
    texts = [ml.offer_to_text(JobOffer.model_validate_json(r["offer_json"])) for r in rows] 
    x = ml.to_tensor(texts) 
    y = np.array(labels, dtype="float32") 
    model = ml.build_model(texts) 
    model.fit( 
        x, 
        y, 
        epochs=30, 
        validation_split=0.2 if len(rows) >= 20 else 0.0, # validation only if enough examples
        verbose=2, 
    ) 
    model.save(MODEL_PATH) 
    print(f"Saved model: {MODEL_PATH}")

if __name__ == "__main__": 
    main()