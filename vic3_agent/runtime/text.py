# vic3_agent/runtime/text.py
def normalize(s: str) -> str:
    return " ".join(s.strip().casefold().split())

def matches(a: str, b: str) -> bool:
    na, nb = normalize(a), normalize(b)
    return na in nb or nb in na
