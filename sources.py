import hashlib
from dataclasses import dataclass

from config import OFFERS_DIR


@dataclass
class RawOffer:
    """Raw job offer extracted from a source file."""
    id: str      # content hash - the same offer = the same id
    source: str  # file name
    text: str


def load_offers() -> list[RawOffer]:
    offers = []
    for path in sorted(OFFERS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        offer_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        offers.append(RawOffer(id=offer_id, source=path.name, text=text))
    return offers