"""PII detection, validation, tokenization and masking.

Identifiers are masked before a message reaches the LLM (names are not detected):
* IBANs in user messages are replaced with reversible tokens like ``[IBAN_1]``. The mapping
  lives in the conversation state (the "vault"), and tools resolve tokens back to real IBANs.
* TCKNs (Turkish national IDs), card numbers, e-mails and phone numbers are redacted outright.
* Anything that still looks like PII in model output is masked before reaching the user.
"""

import re

IBAN_RE = re.compile(r"\bTR\d{2}(?:[\s-]?\d{4}){5}[\s-]?\d{2}\b", re.IGNORECASE)
TCKN_RE = re.compile(r"\b[1-9]\d{10}\b")
CARD_RE = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+90\s?|0)?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}(?!\d)")
IBAN_TOKEN_RE = re.compile(r"\[IBAN_\d+\]")


def normalize_iban(iban: str) -> str:
    return re.sub(r"[\s-]+", "", iban).upper()


def is_valid_iban(iban: str) -> bool:
    """ISO 13616 mod-97 check, restricted to 26-character Turkish IBANs."""
    iban = normalize_iban(iban)
    if not re.fullmatch(r"TR\d{24}", iban):
        return False
    rearranged = iban[4:] + iban[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def is_valid_tckn(value: str) -> bool:
    """Official TCKN checksum: 10th and 11th digits are derived from the first nine."""
    if not re.fullmatch(r"[1-9]\d{10}", value):
        return False
    d = [int(c) for c in value]
    tenth = ((d[0] + d[2] + d[4] + d[6] + d[8]) * 7 - (d[1] + d[3] + d[5] + d[7])) % 10
    eleventh = sum(d[:10]) % 10
    return d[9] == tenth and d[10] == eleventh


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def mask_iban(iban: str) -> str:
    iban = normalize_iban(iban)
    return f"{iban[:2]}** **** {iban[-4:]}"


def tokenize(text: str, vault: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """Replace PII in ``text``. Returns the masked text and the updated IBAN vault."""
    vault = dict(vault or {})
    reverse = {v: k for k, v in vault.items()}

    def _iban(match: re.Match[str]) -> str:
        iban = normalize_iban(match.group(0))
        if iban in reverse:
            return reverse[iban]
        token = f"[IBAN_{len(vault) + 1}]"
        vault[token] = iban
        reverse[iban] = token
        return token

    text = IBAN_RE.sub(_iban, text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[TELEFON]", text)
    text = CARD_RE.sub(lambda m: "[KART]" if luhn_ok(m.group(0)) else m.group(0), text)
    text = TCKN_RE.sub(lambda m: "[TCKN]" if is_valid_tckn(m.group(0)) else m.group(0), text)
    return text, vault


def resolve_iban(value: str, vault: dict[str, str]) -> str | None:
    """Turn an ``[IBAN_n]`` token (or a raw IBAN) into a normalized IBAN."""
    value = value.strip()
    if IBAN_TOKEN_RE.fullmatch(value):
        return vault.get(value)
    return normalize_iban(value)


def redact_output(text: str) -> str:
    """Last line of defence: mask anything PII-shaped in text shown to the user."""
    text = IBAN_RE.sub(lambda m: mask_iban(m.group(0)), text)
    text = CARD_RE.sub(lambda m: "**** **** **** " + re.sub(r"\D", "", m.group(0))[-4:]
                       if luhn_ok(m.group(0)) else m.group(0), text)
    text = TCKN_RE.sub(lambda m: "[TCKN]" if is_valid_tckn(m.group(0)) else m.group(0), text)
    return text
