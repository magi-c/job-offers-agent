from datetime import date
import time 
import db 
from config import CV_PATH, MODEL_PATH, REPORT_PATH, TOP_N 
from models import JobOffer, MatchResult 
from sources import load_offers 

def process_new(conn, cv: str) -> int: 
    from agents import extract, match # import here to avoid API key requirement for report generation
    new = 0
    for raw in load_offers():
        if db.exists(conn, raw.id):
            continue  # już przetworzona - nie płacimy drugi raz za LLM
        print(f"Przetwarzam {raw.source}...")
        try:
            offer = extract(raw.text)
            result = match(offer, cv)
            db.save(conn, raw, offer, result)
            new += 1
        except Exception as e:
            print(f"  Błąd: {e}")
        time.sleep(30)  # wait 30 seconds between processing each offer to avoid hitting rate limits
    return new

def score_with_ml(conn) -> None: 
    if not MODEL_PATH.exists(): 
        return 
    import ml 
    model = ml.load() 
    rows = db.all_offers(conn) 
    offers = [JobOffer.model_validate_json(r["offer_json"]) for r in rows] 
    for row, score in zip(rows, ml.predict(model, offers)): 
        db.set_ml_score(conn, row["id"], score) 

def format_salary(o: JobOffer) -> str: 
    if o.salary_min is None and o.salary_max is None: 
        return "no salary range" 
    return f"{o.salary_min or '?'}–{o.salary_max or '?'} {o.currency or ''}".strip() 

def write_report(conn) -> None: 
    lines = [f"# Najlepsze oferty – {date.today()}", ""] 
    for i, row in enumerate(db.all_offers(conn)[:TOP_N], 1): 
        o = JobOffer.model_validate_json(row["offer_json"]) 
        m = MatchResult.model_validate_json(row["match_json"]) 
        ml_part = f" · model: {row['ml_score']:.0%}" if row["ml_score"] is not None else "" 
        lines += [ 
            f"## {i}. {o.title} – {o.company}", 
            f"- Match (LLM): {m.score}/100{ml_part}", 
            f"- {o.location or 'location ?'} · {o.work_mode} · {o.seniority} · {format_salary(o)}", 
            f"- Matches: {', '.join(m.matched_skills) or '–'}", 
            f"- Missing: {', '.join(m.missing_skills) or '–'}", 
            f"- {m.reason}", 
            "", 
        ] 
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

def main() -> None: 
    conn = db.connect() 
    cv = CV_PATH.read_text(encoding="utf-8") 
    new = process_new(conn, cv) 
    score_with_ml(conn) 
    write_report(conn) 
    print(f"New offers: {new}. Report: {REPORT_PATH}")

if __name__ == "__main__": 
    main()