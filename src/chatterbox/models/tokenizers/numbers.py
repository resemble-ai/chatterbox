import logging
import re
from decimal import Decimal


logger = logging.getLogger(__name__)

# The multilingual model was trained on words, not digits: "46" in a Portuguese
# or Russian line comes out as another language, mumbling or silence. Numbers
# are spelled out with num2words before the text is tokenized.

# Chatterbox language id -> num2words language. Languages missing here
# (el, hi, ms, sw, zh) have no num2words converter and keep their digits.
# Portuguese is spelled the Brazilian way ("dezesseis", "bilhão"); set
# NUM2WORDS_LANGUAGES["pt"] = "pt" for European Portuguese.
NUM2WORDS_LANGUAGES = {
    "ar": "ar",
    "da": "da",
    "de": "de",
    "en": "en",
    "es": "es",
    "fi": "fi",
    "fr": "fr",
    "he": "he",
    "it": "it",
    "ja": "ja",
    "ko": "ko",
    "nl": "nl",
    "no": "no",
    "pl": "pl",
    "pt": "pt_BR",
    "ru": "ru",
    "sv": "sv",
    "tr": "tr",
}

# Languages that write "1.000,5" rather than "1,000.5".
DECIMAL_COMMA = {"da", "de", "es", "fi", "fr", "it", "nl", "no", "pl", "pt", "ru", "sv", "tr"}

# Where the part after the decimal mark is read as a whole number
# ("três vírgula vinte e cinco") instead of digit by digit, the word for the mark.
DECIMAL_WORDS = {
    "es": "coma",
    "fr": "virgule",
    "it": "virgola",
    "pt": "vírgula",
}

# The word for "%", for languages where it doesn't change with the number.
PERCENT_WORDS = {
    "da": "procent",
    "de": "Prozent",
    "en": "percent",
    "es": "por ciento",
    "fr": "pour cent",
    "it": "per cento",
    "ja": "パーセント",
    "ko": "퍼센트",
    "nl": "procent",
    "no": "prosent",
    "pl": "procent",
    "pt": "por cento",
    "sv": "procent",
}

# Ordinal markers written after the digits: 1º / 1ª, 1st, 1er.
ORDINAL_SUFFIXES = {
    "en": r"st|nd|rd|th",
    "es": r"\.?º|\.?ª",
    "fr": r"ère|er|re|ème|e",
    "it": r"\.?º|\.?ª",
    "pt": r"\.?º|\.?ª",
}

# Languages that write numbers right against the next word: 46歳, 46명.
NO_SPACES = {"ja", "ko"}

# Group separators that are never punctuation: no-break and thin spaces.
SPACE_SEPARATORS = "   "

_num2words = None


def _spell(number, lang, to="cardinal"):
    global _num2words
    if _num2words is None:
        from num2words import num2words
        _num2words = num2words
    # "mil, duzentos" -> "mil duzentos": the comma would become a pause
    return " ".join(_num2words(number, lang=lang, to=to).replace(",", " ").split())


def _digits(digits: str, lang: str) -> str:
    return " ".join(_spell(int(d), lang) for d in digits)


def _number_pattern(language_id: str) -> re.Pattern:
    group, decimal = (".", ",") if language_id in DECIMAL_COMMA else (",", ".")
    group = re.escape(group + SPACE_SEPARATORS)
    decimal = re.escape(decimal)
    ordinal = ORDINAL_SUFFIXES.get(language_id)
    # Not glued to a letter ("MP3", "4K"); in Japanese and Korean only
    # Latin letters count.
    word = r"[A-Za-z0-9]" if language_id in NO_SPACES else r"\w"
    return re.compile(
        rf"(?<!{word})"
        r"(?P<sign>(?<![\w-])-)?"                # minus, but not in "COVID-19" or "10-20"
        rf"(?P<int>\d{{1,3}}(?:[{group}]\d{{3}})+|\d+)"
        rf"(?:{decimal}(?P<frac>\d+))?"
        + (rf"(?P<ordinal>{ordinal})?" if ordinal else "")
        + r"(?P<percent>\s?%)?"
        + rf"(?!{word})"
    )


def _feminine(words: str) -> str:
    """primeiro -> primeira, vigésimo primeiro -> vigésima primeira"""
    return re.sub(r"o\b", "a", words)


def _replace(match: re.Match, language_id: str, lang: str) -> str:
    digits = re.sub(r"\D", "", match["int"])
    frac = match["frac"]
    ordinal = match.groupdict().get("ordinal")
    percent = match["percent"]

    if ordinal and (frac or percent or match["sign"]):
        return match[0]
    if percent and language_id not in PERCENT_WORDS:
        return match[0]

    # 007, 0800: read digit by digit
    if len(digits) > 1 and digits.startswith("0") and not frac:
        words = _digits(digits, lang)
    elif ordinal:
        words = _spell(int(digits), lang, to="ordinal")
        if "ª" in ordinal:
            words = _feminine(words)
    elif frac and language_id in DECIMAL_WORDS:
        if frac.startswith("0") or len(frac) > 3:
            frac_words = _digits(frac, lang)
        else:
            frac_words = _spell(int(frac), lang)
        words = f"{_spell(int(digits), lang)} {DECIMAL_WORDS[language_id]} {frac_words}"
    elif frac:
        words = _spell(Decimal(f"{digits}.{frac}"), lang)
    else:
        words = _spell(int(digits), lang)

    if match["sign"]:
        words = _spell(-1, lang).replace(_spell(1, lang), "").strip() + " " + words
    if percent:
        words += " " + PERCENT_WORDS[language_id]
    return words


def normalize_numbers(text: str, language_id: str) -> str:
    """Spell out the numbers in `text` in the words of `language_id`:
    "Ela tem 46 anos" -> "Ela tem quarenta e seis anos".

    Handles thousands separators and decimal marks as the language writes
    them, minus signs, percentages and ordinals (1º, 2ª, 3rd, 1er).
    Numbers glued to letters ("MP3", "4K") are left alone.
    """
    if not language_id:
        return text
    language_id = language_id.lower()
    lang = NUM2WORDS_LANGUAGES.get(language_id)
    if lang is None or not any(c.isdigit() for c in text):
        return text

    try:
        _spell(0, lang)
    except ImportError:
        logger.warning("num2words not available - numbers are left as digits")
        return text

    def replace(match):
        try:
            return _replace(match, language_id, lang)
        except Exception as e:
            logger.warning(f"Could not spell out {match[0]!r}: {e}")
            return match[0]

    return _number_pattern(language_id).sub(replace, text)
