import db 
from models import JobOffer 

def main() -> None: 
    conn = db.connect() 
    rows = db.unrated(conn) 
    if not rows: 
        print("No offers to rate.") 
        return 
    print("y = interesting, n = not interested, Enter = skip, q = quit\n") 
    for row in rows: 
        o = JobOffer.model_validate_json(row["offer_json"]) 
        print(f"{o.title} – {o.company} ({o.seniority}, {o.work_mode}, {o.location or '?'})") 
        print(f" Wymagania: {', '.join(o.required_skills) or '–'}") 
        print(f" Ocena LLM: {row['llm_score']}/100") 
        answer = input(" Your rating [y/n/Enter/q]: ").strip().lower() 
        if answer == "q": 
            break 
        if answer in ("y", "n"): 
            db.set_label(conn, row["id"], 1 if answer == "y" else 0) 
        print() 

if __name__ == "__main__": 
    main()