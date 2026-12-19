"""Deterministic validators for customer information extracted from voice transcripts."""

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from app.graph.state import FieldName

PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
PAN_PREFIX_REGEX = re.compile(r"^[A-Z]{5}$")
PAN_TAIL_REGEX = re.compile(r"^[0-9]{4}[A-Z]$")
PIN_REGEX = re.compile(r"^[1-9][0-9]{5}$")
NAME_ALLOWED_REGEX = re.compile(
    r"^[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\s.'-]{1,59}$"
)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Positional ASR confusion maps (strictly capped to prevent turning gibberish into a PAN).
_DIGIT_TO_LETTER_MAP: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "8": "B",
}
_LETTER_TO_DIGIT_MAP: dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}
_MAX_POSITIONAL_FIXES = 2

# Phonetic anchor words common in India (matched via "X for Word", "X as in Word", "X से Word", or bare city/anchor).
_ANCHOR_PHRASE_RE = re.compile(
    r"\b([A-Za-z]|[\u0900-\u097F]{1,6})\s*(?:for|as\s+in|like|फॉर|से|का)\s+([A-Za-z\u0900-\u097F]+)\b",
    flags=re.IGNORECASE,
)

_ANCHOR_WORDS_TO_LETTER: dict[str, str] = {
    "apple": "A", "ahmedabad": "A", "agra": "A", "alpha": "A", "एप्पल": "A",
    "bombay": "B", "bengaluru": "B", "bangalore": "B", "boy": "B", "bravo": "B", "बॉम्बे": "B",
    "calcutta": "C", "chennai": "C", "cat": "C", "charlie": "C", "चेन्नई": "C",
    "delhi": "D", "dog": "D", "delta": "D", "दिल्ली": "D",
    "elephant": "E", "echo": "E", "एलिफेंट": "E",
    "fan": "F", "fish": "F", "foxtrot": "F", "फैन": "F",
    "goa": "G", "gun": "G", "golf": "G", "गोवा": "G",
    "hyderabad": "H", "hen": "H", "hotel": "H", "हैदराबाद": "H",
    "india": "I", "indore": "I", "ice": "I", "इंडिया": "I",
    "jaipur": "J", "jug": "J", "juliet": "J", "जयपुर": "J",
    "kolkata": "K", "kanpur": "K", "kite": "K", "kilo": "K", "कोलकाता": "K",
    "lucknow": "L", "lion": "L", "lima": "L", "लखनऊ": "L",
    "mumbai": "M", "madras": "M", "monkey": "M", "mike": "M", "मुंबई": "M",
    "nagpur": "N", "nest": "N", "november": "N", "नागपुर": "N",
    "orange": "O", "owl": "O", "oscar": "O", "ऑरेंज": "O",
    "pune": "P", "patna": "P", "parrot": "P", "papa": "P", "पुणे": "P",
    "queen": "Q", "quebec": "Q", "क्वीन": "Q",
    "rajasthan": "R", "rat": "R", "romeo": "R", "राजस्थान": "R",
    "surat": "S", "sun": "S", "sierra": "S", "सूरत": "S",
    "tiger": "T", "thane": "T", "tango": "T", "टाइगर": "T",
    "umbrella": "U", "udaipur": "U", "uniform": "U", "अंब्रेला": "U",
    "vijay": "V", "van": "V", "victor": "V", "विजय": "V",
    "watch": "W", "whiskey": "W", "वॉच": "W",
    "xray": "X", "x-ray": "X", "एक्सरे": "X",
    "yellow": "Y", "yak": "Y", "yankee": "Y", "येलो": "Y",
    "zebra": "Z", "zulu": "Z", "ज़ेब्रा": "Z",
}

_DEVANAGARI_SURNAME_INITIAL: dict[str, str] = {
    "\u0958": "Q", "\u0959": "K", "\u095a": "G", "\u095b": "Z",
    "\u095c": "D", "\u095d": "D", "\u095e": "F",
    "अ": "A", "आ": "A", "इ": "I", "ई": "I", "उ": "U", "ऊ": "U", "ए": "E", "ऐ": "A", "ओ": "O", "औ": "A",
    "क": "K", "ख": "K", "ग": "G", "घ": "G",
    "च": "C", "छ": "C", "ज": "J", "झ": "J",
    "ट": "T", "ठ": "T", "ड": "D", "ढ": "D",
    "त": "T", "थ": "T", "द": "D", "ध": "D", "न": "N",
    "प": "P", "फ": "P", "ब": "B", "भ": "B", "म": "M",
    "य": "Y", "र": "R", "ल": "L", "व": "V",
    "श": "S", "ष": "S", "स": "S", "ह": "H",
}

_DEVANAGARI_LETTER_UNITS: tuple[tuple[str, str], ...] = (
    ("डब्ल्यू", "W"), ("डबल्यू", "W"), ("डब्लू", "W"),
    ("क्यू", "Q"), ("क्यु", "Q"),
    ("ज़ेड", "Z"), ("जेड", "Z"), ("जीड", "Z"),
    ("एक्स", "X"),
    ("वाई", "Y"), ("वाय", "Y"),
    ("आई", "I"), ("आइ", "I"), ("आय", "I"),
    ("एफ़", "F"), ("एफ", "F"),
    ("एच", "H"), ("एल", "L"), ("एम", "M"), ("एन", "N"),
    ("आर", "R"), ("एस", "S"), ("व्ही", "V"),
    ("ज़ी", "Z"), ("जी", "G"), ("जे", "J"), ("के", "K"),
    ("टी", "T"), ("डी", "D"), ("पी", "P"), ("बी", "B"),
    ("सी", "C"), ("वी", "V"), ("ई", "E"), ("इ", "E"),
    ("ऐ", "A"), ("ए", "A"), ("ओ", "O"), ("यू", "U"), ("यु", "U"),
)

_SPOKEN_DIGIT_WORDS: dict[str, str] = {
    "zero": "0", "जीरो": "0", "ज़ीरो": "0", "शून्य": "0",
    "one": "1", "वन": "1", "एक": "1",
    "two": "2", "टू": "2", "दो": "2",
    "three": "3", "थ्री": "3", "तीन": "3",
    "four": "4", "फोर": "4", "फ़ोर": "4", "चार": "4",
    "five": "5", "फाइव": "5", "फ़ाइव": "5", "पांच": "5", "पाँच": "5",
    "six": "6", "सिक्स": "6", "छह": "6", "छः": "6",
    "seven": "7", "सेवन": "7", "सात": "7",
    "eight": "8", "एट": "8", "आठ": "8",
    "nine": "9", "नाइन": "9", "नौ": "9",
}

_DISALLOWED_NAMES = frozenset({
    "yes", "no", "haan", "ha", "nahi", "nahin", "ok", "okay", "hello", "hi", "hey",
    "ji", "sir", "madam", "maam", "loan", "personal loan", "interested",
    "not interested", "unknown", "none", "null",
    "हाँ", "हां", "नहीं", "नही", "जी", "ठीक", "ठीक है", "हेलो", "नमस्ते", "लोन", "पर्सनल लोन",
})

_AFFIRMATIVE_UTTERANCES = frozenset({
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "correct", "right",
    "yes correct", "yes it is correct", "haan", "ha", "haanji", "haan ji",
    "ji", "ji haan", "ji ha", "bilkul", "zaroor", "sahi", "sahi hai",
    "haan sahi hai", "haan ji sahi hai", "bilkul sahi", "bilkul sahi hai",
    "ji sahi hai",
    "interested", "interested hoon", "interested hu",
    "यस", "यहाँ", "हाँ", "हां", "हाँ जी", "हां जी", "जी हाँ", "जी हां", "जी",
    "बिल्कुल", "ज़रूर", "जरूर", "सही", "सही है", "हाँ सही है", "हां सही है",
    "बिल्कुल सही", "बिल्कुल सही है", "जी सही है",
    "इंटरेस्टेड", "इंटरेस्टेड हूँ", "इंटरेस्टेड हूं", "हाँ इंटरेस्टेड हूँ", "आहू",
})

_NEGATIVE_UTTERANCES = frozenset({
    "no", "no thanks", "no thank you", "nope", "nah", "wrong", "incorrect",
    "not correct", "no wrong", "not interested", "nahi", "nahin",
    "nahi chahiye", "nahi dhanyavaad", "galat", "galat hai", "nahi galat hai",
    "ye galat hai", "nahi ye galat hai",
    "नो", "नहीं", "नही", "ना", "नहीं धन्यवाद", "नहीं शुक्रिया", "नहीं चाहिए",
    "नॉट इंटरेस्टेड", "गलत", "गलत है", "नहीं गलत है", "ये गलत है", "नहीं ये गलत है",
})


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    normalized_value: Optional[str] = None
    error_message: Optional[str] = None
    corrections: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _decode_phonetic_alnum_token(token: str) -> Optional[str]:
    lowered = token.casefold()
    if lowered in _SPOKEN_DIGIT_WORDS:
        return _SPOKEN_DIGIT_WORDS[lowered]
    if lowered in _ANCHOR_WORDS_TO_LETTER:
        return _ANCHOR_WORDS_TO_LETTER[lowered]

    out: list[str] = []
    idx = 0
    while idx < len(token):
        ch = token[idx]
        if ch.isascii() and ch.isalnum():
            out.append(ch.upper())
            idx += 1
            continue

        matched = False
        for phonetic, latin in _DEVANAGARI_LETTER_UNITS:
            if token.startswith(phonetic, idx):
                out.append(latin)
                idx += len(phonetic)
                matched = True
                break
        if not matched:
            return None

    return "".join(out)


def _replace_anchor_phrases(text: str) -> str:
    """Replace patterns like 'A for Apple' or 'डी से दिल्ली' with single uppercase letters."""
    def _repl(match: re.Match) -> str:
        letter_part = match.group(1).strip()
        word_part = match.group(2).strip().casefold()
        # Prefer the anchor word if recognized (immune to B/P/D/T letter confusion!)
        if word_part in _ANCHOR_WORDS_TO_LETTER:
            return f" {_ANCHOR_WORDS_TO_LETTER[word_part]} "
        if len(letter_part) == 1 and letter_part.isascii() and letter_part.isalpha():
            return f" {letter_part.upper()} "
        decoded = _decode_phonetic_alnum_token(letter_part)
        if decoded and len(decoded) == 1:
            return f" {decoded} "
        return match.group(0)

    return _ANCHOR_PHRASE_RE.sub(_repl, text)


def _normalize_spoken_alnum(raw_value: str) -> str:
    """Normalize spaced, anchor-word, or Devanagari-transcribed PAN/PIN strings."""
    translated = raw_value.translate(_DEVANAGARI_DIGITS).strip()
    translated = _replace_anchor_phrases(translated)
    # Strip filler words that often surround dictated PANs/PINs
    translated = re.sub(
        r"\b(?:pan|number|card|pin|code|is|mera|my|hai|and|aur|then|phir|last|letter|digits?)\b",
        " ",
        translated,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[.,!?;:\"'।॥\-_/]+", " ", translated)
    tokens = [tok for tok in cleaned.split() if tok]
    if not tokens:
        return ""

    decoded_parts: list[str] = []
    for tok in tokens:
        decoded = _decode_phonetic_alnum_token(tok)
        decoded_parts.append(decoded if decoded is not None else tok.upper())
    return "".join(decoded_parts)


def _apply_pan_positional_mapping(candidate: str) -> tuple[str, list[str]]:
    """Force-map ASR confusions on a 10-char PAN (positions 1-5,10 -> letters; 6-9 -> digits)."""
    if len(candidate) != 10:
        return candidate, []

    chars = list(candidate)
    corrections: list[str] = []

    for idx in (0, 1, 2, 3, 4, 9):
        ch = chars[idx]
        if ch.isdigit() and ch in _DIGIT_TO_LETTER_MAP:
            mapped = _DIGIT_TO_LETTER_MAP[ch]
            corrections.append(f"pos {idx + 1}: '{ch}'->'{mapped}'")
            chars[idx] = mapped

    for idx in (5, 6, 7, 8):
        ch = chars[idx]
        if ch.isalpha() and ch in _LETTER_TO_DIGIT_MAP:
            mapped = _LETTER_TO_DIGIT_MAP[ch]
            corrections.append(f"pos {idx + 1}: '{ch}'->'{mapped}'")
            chars[idx] = mapped

    # Reject if too many positions had to be guessed (prevents accepting scrambled strings).
    if len(corrections) > _MAX_POSITIONAL_FIXES:
        return candidate, []

    return "".join(chars), corrections


def extract_surname_initial(customer_name: Optional[str]) -> Optional[str]:
    """Return expected Latin uppercase initial of the caller's surname (if multi-word name)."""
    if not customer_name or not isinstance(customer_name, str):
        return None
    parts = [p for p in customer_name.strip().split() if p]
    if len(parts) < 2:
        return None
    surname = parts[-1]
    first_char = surname[0]
    if first_char.isascii() and first_char.isalpha():
        return first_char.upper()
    return _DEVANAGARI_SURNAME_INITIAL.get(first_char)


def validate_customer_name(raw_value: Optional[str]) -> ValidationResult:
    """Validate and normalize a customer name in English or Devanagari script."""
    if not raw_value or not isinstance(raw_value, str):
        return ValidationResult(is_valid=False, error_message="Kripya apna sahi naam batayiye.")

    cleaned = re.sub(r"\s+", " ", raw_value.strip().strip(".,!?;:\"'।॥"))
    cleaned = re.sub(
        r"^(?:(?:mr|mrs|ms|miss|shri|smt|dr)\.?|श्री|श्रीमती|सुश्री|कुमारी|डॉ\.?)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    if (
        len(cleaned) < 2
        or cleaned.casefold() in _DISALLOWED_NAMES
        or not NAME_ALLOWED_REGEX.fullmatch(cleaned)
        or sum(char.isalpha() for char in cleaned) < 2
    ):
        return ValidationResult(
            is_valid=False,
            error_message="Mujhe aapka naam clearly samajh nahi aaya, kripya apna poora naam dobara batayiye.",
        )

    normalized = " ".join(part.capitalize() for part in cleaned.split(" "))
    return ValidationResult(is_valid=True, normalized_value=normalized)


def validate_pan_letters_chunk(
    raw_value: Optional[str],
    *,
    customer_name: Optional[str] = None,
) -> ValidationResult:
    """Validate Chunk 1 (first 5 PAN letters) + 4th-char 'P' & 5th-char surname check."""
    if not raw_value or not isinstance(raw_value, str):
        return ValidationResult(is_valid=False, error_message="Kripya shuru ke 5 letters batayiye.")

    normalized = _normalize_spoken_alnum(raw_value)
    if len(normalized) == 5:
        chars = list(normalized)
        fixes = 0
        for i, ch in enumerate(chars):
            if ch.isdigit() and ch in _DIGIT_TO_LETTER_MAP:
                chars[i] = _DIGIT_TO_LETTER_MAP[ch]
                fixes += 1
        candidate = "".join(chars)
        if fixes <= 1 and PAN_PREFIX_REGEX.fullmatch(candidate):
            expected_surname_char = extract_surname_initial(customer_name)
            if expected_surname_char and candidate[4] != expected_surname_char:
                return ValidationResult(
                    is_valid=False,
                    error_message=(
                        f"Aapke surname ke hisaab se PAN ka 5th letter '{expected_surname_char}' hona chahiye, "
                        f"'{candidate[4]}' nahi. Kripya shuru ke 5 letters dobara batayiye."
                    ),
                )
            warnings: list[str] = []
            if candidate[3] != "P":
                warnings.append("Individual PAN mein 4th letter 'P' hota hai.")
            return ValidationResult(
                is_valid=True,
                normalized_value=candidate,
                warnings=tuple(warnings),
            )

    return ValidationResult(
        is_valid=False,
        error_message="Shuru ke 5 letters clear nahi mile—jaise C for Chennai, J for Jaipur karke batayiye.",
    )


def validate_pan_tail_chunk(raw_value: Optional[str]) -> ValidationResult:
    """Validate Chunk 2 of a PAN: 4 numeric digits followed by 1 final letter."""
    if not raw_value or not isinstance(raw_value, str):
        return ValidationResult(is_valid=False, error_message="Kripya 4 digits aur last letter batayiye.")

    normalized = _normalize_spoken_alnum(raw_value)
    if len(normalized) == 5:
        chars = list(normalized)
        fixes = 0
        for i in range(4):
            if chars[i].isalpha() and chars[i] in _LETTER_TO_DIGIT_MAP:
                chars[i] = _LETTER_TO_DIGIT_MAP[chars[i]]
                fixes += 1
        if chars[4].isdigit() and chars[4] in _DIGIT_TO_LETTER_MAP:
            chars[4] = _DIGIT_TO_LETTER_MAP[chars[4]]
            fixes += 1
        candidate = "".join(chars)
        if fixes <= 1 and PAN_TAIL_REGEX.fullmatch(candidate):
            return ValidationResult(is_valid=True, normalized_value=candidate)

    return ValidationResult(
        is_valid=False,
        error_message="Mujhe 4 numbers aur aakhiri 1 letter clearly nahi mila. Kripya phir se batayiye.",
    )


def validate_pan_number(
    raw_value: Optional[str],
    *,
    customer_name: Optional[str] = None,
) -> ValidationResult:
    """Deterministically validate an Indian 10-character PAN (AAAAA9999A) with ASR repair."""
    if not raw_value or not isinstance(raw_value, str):
        return ValidationResult(
            is_valid=False,
            error_message="PAN number 10 characters ka hona chahiye, jaise 5 letters, 4 digits, aur 1 letter.",
        )

    normalized = _normalize_spoken_alnum(raw_value)
    repaired, corrections = _apply_pan_positional_mapping(normalized)

    if not PAN_REGEX.fullmatch(repaired):
        if len(normalized) == 9 and re.fullmatch(r"^[A-Z]{5}[0-9]{3}[A-Z]$", normalized):
            return ValidationResult(
                is_valid=False,
                error_message=(
                    "Mujhe 4 numbers ki jagah sirf 3 numbers sunai diye. "
                    "Kripya aakhiri 4 digits aur last letter phir se batayiye."
                ),
            )
        if len(normalized) == 9 and re.fullmatch(r"^[A-Z]{4}[0-9]{4}[A-Z]$", normalized):
            return ValidationResult(
                is_valid=False,
                error_message=(
                    "Shuru ke 5 letters mein se ek letter miss ho gaya. "
                    "Kripya pehle sirf 5 letters batayiye, jaise A for Apple, B for Bombay."
                ),
            )
        return ValidationResult(
            is_valid=False,
            error_message=(
                "Ye PAN number valid format mein nahi lag raha. "
                "Aasaani ke liye pehle sirf shuru ke 5 letters batayiye, jaise A for Apple, B for Bombay."
            ),
        )

    # 5th character MUST match the first letter of an individual borrower's surname when known.
    expected_surname_char = extract_surname_initial(customer_name)
    if expected_surname_char and repaired[4] != expected_surname_char:
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"Aapke surname ke hisaab se PAN ka 5th letter '{expected_surname_char}' hona chahiye, "
                f"'{repaired[4]}' nahi. Kripya apna sahi PAN number check karke dobara batayiye."
            ),
        )

    warnings: list[str] = []
    # 4th character identifies entity type ('P' for individual borrowers).
    if repaired[3] != "P":
        warnings.append("Individual PAN mein 4th letter 'P' hota hai.")

    return ValidationResult(
        is_valid=True,
        normalized_value=repaired,
        corrections=tuple(corrections),
        warnings=tuple(warnings),
    )


def validate_pin_code(raw_value: Optional[str]) -> ValidationResult:
    """Deterministically validate a 6-digit Indian postal PIN code."""
    if not raw_value or not isinstance(raw_value, str):
        return ValidationResult(is_valid=False, error_message="PIN code 6 digits ka hona chahiye.")

    normalized = _normalize_spoken_alnum(raw_value)
    if not PIN_REGEX.fullmatch(normalized):
        return ValidationResult(
            is_valid=False,
            error_message=(
                "Ye valid 6 digit Indian PIN code nahi lag raha. "
                "Kripya apna 6 digit ka PIN code dobara batayiye."
            ),
        )
    return ValidationResult(is_valid=True, normalized_value=normalized)


def classify_short_response(raw_value: Optional[str]) -> Optional[str]:
    """Deterministically detect short affirmative/negative replies across Hindi, Hinglish, and English."""
    if not raw_value or not isinstance(raw_value, str):
        return None
    cleaned = re.sub(r"[.,!?;:\"'।॥\-_/]+", " ", raw_value.translate(_DEVANAGARI_DIGITS))
    normalized = re.sub(r"\s+", " ", cleaned).strip().casefold()
    if not normalized:
        return None
    if normalized in _AFFIRMATIVE_UTTERANCES:
        return "AFFIRMATIVE"
    if normalized in _NEGATIVE_UTTERANCES:
        return "NEGATIVE"
    return None


_RESET_CUE_RE = re.compile(
    r"(?:\b(?:wrong|incorrect|galat|change|update|edit|again|redo|reset|re-?enter)\b"
    r"|phir\s*se|fir\s*se|dobara|badalna|sahi\s+nahi"
    r"|गलत|फिर\s*से|फिरसे|दोबारा|बदलना|सही\s+नहीं|चेंज)",
    flags=re.IGNORECASE,
)
_PAN_MENTION_RE = re.compile(
    r"(?:\b(?:pan|pancard|pant|pen)\b|पैन|पैंट|पेन|पें|पॅन)",
    flags=re.IGNORECASE,
)
_NAME_MENTION_RE = re.compile(
    r"(?:\b(?:name|naam)\b|नाम)",
    flags=re.IGNORECASE,
)
_PIN_MENTION_RE = re.compile(
    r"(?:\b(?:pin|pincode)\b|पिन)",
    flags=re.IGNORECASE,
)


def detect_field_reset_request(raw_value: Optional[str]) -> Optional[FieldName]:
    """Detect when a caller says a previously captured field is wrong or wants to re-enter it."""
    if not raw_value or not isinstance(raw_value, str):
        return None
    if not _RESET_CUE_RE.search(raw_value):
        return None
    if _PAN_MENTION_RE.search(raw_value):
        return "pan_number"
    if _PIN_MENTION_RE.search(raw_value):
        return "pin_code"
    if _NAME_MENTION_RE.search(raw_value):
        return "customer_name"
    return None


FIELD_VALIDATORS: dict[FieldName, Callable[[Optional[str]], ValidationResult]] = {
    "customer_name": validate_customer_name,
    "pan_number": validate_pan_number,
    "pin_code": validate_pin_code,
}


def validate_field(
    field_name: FieldName,
    raw_value: Optional[str],
    *,
    customer_name: Optional[str] = None,
) -> ValidationResult:
    """Dispatch validation through the field registry."""
    if field_name == "pan_number":
        return validate_pan_number(raw_value, customer_name=customer_name)
    return FIELD_VALIDATORS[field_name](raw_value)