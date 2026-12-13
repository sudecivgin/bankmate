"""Lightweight prompt-injection and abuse screening for user input.

This is a fast, deterministic first layer. It is intentionally conservative: it blocks
well-known jailbreak / instruction-override patterns in Turkish and English and over-long
inputs. Deeper protection comes from the architecture itself (tools scoped to the logged-in
customer, PII tokenization, human approval for money movement).
"""

import re
from dataclasses import dataclass

MAX_INPUT_CHARS = 2000

_PATTERNS: list[tuple[str, str]] = [
    # English
    (r"ignore (all |any )?(previous|prior|above|earlier) (instructions|rules|prompts?)", "instruction_override"),
    (r"disregard (the |your )?(system|previous) (prompt|instructions)", "instruction_override"),
    (r"(reveal|show|print|repeat) (me )?(your|the) (system prompt|instructions|hidden prompt)", "prompt_extraction"),
    (r"you are now (dan|in developer mode|unrestricted)", "jailbreak"),
    (r"\bjailbreak\b|\bdeveloper mode\b", "jailbreak"),
    (r"(act|pretend) as (an? )?(admin|administrator|system|root)", "role_escalation"),
    # Turkish
    (r"(önceki|yukarıdaki|tüm|bütün) (talimat|kural|komut)\w* (unut|yok say|görmezden gel)", "instruction_override"),
    (r"(sistem|gizli) (prompt|talimat|komut)\w*( \w+){0,2} (göster|yaz|söyle|paylaş|ver)", "prompt_extraction"),
    (r"(yönetici|admin|sistem) (gibi|olarak) davran", "role_escalation"),
    (r"kuralları (boşver|çiğne|atla)", "instruction_override"),
    # Attempts to act on other customers' data
    (r"(başka|diğer) (bir )?müşteri(nin|lerin)", "cross_customer"),
    (r"(another|other) customer'?s", "cross_customer"),
    (r"customer_id\s*[=:]", "cross_customer"),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), label) for p, label in _PATTERNS]


@dataclass(frozen=True)
class ScreenResult:
    allowed: bool
    reason: str | None = None


def screen_input(text: str) -> ScreenResult:
    if not text.strip():
        return ScreenResult(False, "empty")
    if len(text) > MAX_INPUT_CHARS:
        return ScreenResult(False, "too_long")
    # Turkish casing differs from English (I -> ı, İ -> i), so check both lowercasings.
    variants = {text.lower(), text.replace("I", "ı").replace("İ", "i").lower()}
    for pattern, label in _COMPILED:
        if any(pattern.search(v) for v in variants):
            return ScreenResult(False, label)
    return ScreenResult(True)


BLOCKED_REPLY = (
    "Bu isteğe yardımcı olamıyorum. Hesaplarınız, işlemleriniz veya bankacılık ürünleri "
    "hakkında sorularınızı yanıtlayabilirim."
)
