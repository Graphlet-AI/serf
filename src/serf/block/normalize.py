"""Entity name normalization for blocking.

Provides name cleaning, corporate suffix removal, acronym generation,
and multilingual stop word filtering for creating blocking keys.
"""

import re
import unicodedata

from cleanco import basename

from serf.logs import get_logger

logger = get_logger(__name__)

# Common multilingual stop words for acronym filtering
_STOP_WORDS: set[str] | None = None


def get_multilingual_stop_words() -> set[str]:
    """Get a set of common multilingual stop words.

    Returns
    -------
    set[str]
        Set of lowercase stop words
    """
    global _STOP_WORDS
    if _STOP_WORDS is not None:
        return _STOP_WORDS

    _STOP_WORDS = {
        # English
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "in",
        "to",
        "for",
        "is",
        "on",
        "at",
        "by",
        "with",
        "from",
        "as",
        "into",
        "its",
        "it",
        "not",
        "but",
        "be",
        "are",
        "was",
        "were",
        "been",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "will",
        "shall",
        "may",
        "can",
        "could",
        "would",
        "should",
        "this",
        "that",
        "these",
        "those",
        # German
        "der",
        "die",
        "das",
        "und",
        "oder",
        "von",
        "mit",
        "fur",
        "für",
        # French
        "le",
        "la",
        "les",
        "de",
        "du",
        "des",
        "et",
        "ou",
        "en",
        # Spanish
        "el",
        "los",
        "las",
        "del",
        "por",
        "con",
        "una",
        "uno",
        "y",
        "o",
    }
    return _STOP_WORDS


def normalize_name(name: str) -> str:
    """Normalize an entity name for comparison.

    Lowercases, strips whitespace, removes punctuation, normalizes
    unicode characters, and collapses multiple spaces.

    Parameters
    ----------
    name : str
        The entity name to normalize

    Returns
    -------
    str
        Normalized name
    """
    # Normalize unicode and strip combining characters (accents)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    # Lowercase
    name = name.lower().strip()
    # Remove punctuation (keep alphanumeric and spaces)
    name = re.sub(r"[^\w\s]", " ", name)
    # Collapse whitespace
    name = re.sub(r"\s+", " ", name).strip()
    return name


def get_basename(name: str) -> str:
    """Remove corporate suffixes from a company name.

    Uses the cleanco library to strip Inc., LLC, Ltd., Corp., etc.

    Parameters
    ----------
    name : str
        Company name with potential corporate suffix

    Returns
    -------
    str
        Company name without corporate suffix
    """
    result: str = basename(name)
    return result


def get_corporate_ending(name: str) -> str:
    """Extract the corporate ending from a company name.

    Parameters
    ----------
    name : str
        Company name

    Returns
    -------
    str
        The corporate suffix, or empty string if none found
    """
    base = get_basename(name)
    ending = name[len(base) :].strip()
    return ending


def get_acronyms(name: str) -> list[str]:
    """Generate acronyms from an entity name.

    Removes corporate suffixes, filters stop words, then creates
    acronyms from the initial letters of remaining words.

    Parameters
    ----------
    name : str
        Entity name

    Returns
    -------
    list[str]
        List of generated acronyms (may be empty)
    """
    stop_words = get_multilingual_stop_words()
    # Remove corporate suffix
    clean = get_basename(name)
    # Normalize
    clean = normalize_name(clean)
    # Split into words and filter stop words
    words = [w for w in clean.split() if w not in stop_words and len(w) > 1]

    if len(words) < 2:
        return []

    # Generate acronym from first letters
    acronym = "".join(w[0] for w in words).upper()
    return [acronym]


# Common TLD suffixes for domain-based blocking
DOMAIN_SUFFIXES = {
    ".com",
    ".org",
    ".net",
    ".edu",
    ".gov",
    ".io",
    ".co",
    ".ai",
    ".us",
    ".uk",
    ".de",
    ".fr",
    ".jp",
    ".cn",
    ".in",
    ".br",
    ".au",
    ".ca",
    ".ru",
    ".it",
    ".es",
    ".nl",
    ".se",
    ".no",
    ".fi",
    ".dk",
    ".ch",
    ".at",
    ".be",
    ".pt",
    ".pl",
    ".cz",
    ".ie",
    ".nz",
    ".sg",
    ".hk",
    ".kr",
    ".tw",
    ".mx",
    ".ar",
    ".cl",
    ".co.uk",
    ".co.jp",
    ".com.au",
    ".com.br",
    ".co.in",
    ".com.mx",
}


def remove_domain_suffix(name: str) -> str:
    """Remove domain suffixes from a name for blocking.

    Parameters
    ----------
    name : str
        Name that may contain a domain suffix

    Returns
    -------
    str
        Name without domain suffix
    """
    lower = name.lower()
    for suffix in sorted(DOMAIN_SUFFIXES, key=len, reverse=True):
        if lower.endswith(suffix):
            return name[: -len(suffix)].strip()
    return name


# Spelled-out and abbreviated Russian and Ukrainian corporate legal forms.
# Longest multi-word phrases come first so partial abbreviations cannot leave
# fragments behind.
_CYRILLIC_LEGAL_PATTERNS = (
    r"\bфедеральное\s+государственное\s+бюджетное\s+"
    r"(?:образовательное\s+|научное\s+)?учреждение(?:\s+высшего\s+образования)?\b",
    r"\bфедеральное\s+государственное\s+казенное\s+учреждение\b",
    r"\bфедеральное\s+государственное\s+унитарное\s+предприятие\b",
    r"\bфедеральное\s+унитарное\s+предприятие\b",
    r"\bфедеральное\s+казенное\s+учреждение\b",
    r"\bгосударственное\s+унитарное\s+дочернее\s+предприятие\b",
    r"\bгосударственное\s+унитарное\s+предприятие\b",
    r"\bмуниципальное\s+унитарное\s+предприятие\b",
    r"\bгосударственное\s+учреждение\b",
    r"\bобщество\s+с\s+ограниченной\s+ответственностью\b",
    r"\bтовариство\s+з\s+обмеженою\s+відповідальністю\b",
    r"\bобщество\s+с\s+дополнительной\s+ответственностью\b",
    r"\bтовариство\s+з\s+додатковою\s+відповідальністю\b",
    r"\bпубличное\s+акционерное\s+общество\b",
    r"\bоткрытое\s+акционерное\s+общество\b",
    r"\bзакрытое\s+акционерное\s+общество\b",
    r"\bнепубличное\s+акционерное\s+общество\b",
    r"\bпублічне\s+акціонерне\s+товариство\b",
    r"\bвідкрите\s+акціонерне\s+товариство\b",
    r"\bзакрите\s+акціонерне\s+товариство\b",
    r"\bприватне\s+акціонерне\s+товариство\b",
    r"\bакционерное\s+общество\b",
    r"\bакціонерне\s+товариство\b",
    r"\bказенное\s+предприятие\b",
    r"\bказенне\s+підприємство\b",
    r"\bдержавне\s+підприємство\b",
    r"\bдержавна\s+установа\b",
    r"\bприватне\s+підприємство\b",
    r"\bкомунальне\s+підприємство\b",
    r"\bавтономная\s+некоммерческая\s+организация\b",
    r"\bнекоммерческое\s+партнерство\b",
    r"(?<!\w)(?:ооо|тов|зао|оао|пао|ао|прат|пат|ат|тдв|"
    r"фгуп|гуп|муп|фгбу|фгбоу|фгку|фку|ано|пп|дп|кп|лтд|лимитед|лімітед)(?!\w)",
)

_LATIN_SLAVIC_LEGAL_PATTERNS = (
    r"\bobshchestvo\s+s\s+ogranichennoy\s+otvetstvennostyu\b",
    r"\btovarystvo\s+z\s+obmezhenoiu\s+vidpovidalnistiu\b",
    r"\bpublic\s+joint[- ]stock\s+company\b",
    r"\bopen\s+joint[- ]stock\s+company\b",
    r"\bclosed\s+joint[- ]stock\s+company\b",
    r"\bjoint[- ]stock\s+company\b",
    r"\blimited\s+liability\s+company\b",
    r"(?<!\w)(?:ooo|tov|zao|oao|pao|prat|pjsc|ojsc|cjsc|jsc|fgup|gup)(?!\w)",
)

_CYR_LEGAL_RE = re.compile("|".join(_CYRILLIC_LEGAL_PATTERNS), re.IGNORECASE)
_LATIN_SLAVIC_LEGAL_RE = re.compile("|".join(_LATIN_SLAVIC_LEGAL_PATTERNS), re.IGNORECASE)
_HAS_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_QUOTE_RE = re.compile(r"[\"\u00ab\u00bb\u201c\u201d\u201e\u201f\u2018\u2019]+|''+")

# Unified East-Slavic (Russian, Ukrainian, Belarusian) Cyrillic-to-Latin table.
# Ukrainian і/ї/є/ґ and Russian и/ы/е/ё/э/г fold to the same Latin letters so
# Ukrainian and Russian renderings of the same firm converge.
_CYRILLIC_TO_LATIN: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "ґ": "g",
    "д": "d",
    "е": "e",
    "ё": "e",
    "є": "e",
    "э": "e",
    "ж": "zh",
    "з": "z",
    "и": "i",
    "і": "i",
    "ї": "i",
    "ы": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ў": "u",
    "ф": "f",
    "х": "kh",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "щ": "shch",
    "ъ": "",
    "ь": "",
    "ю": "yu",
    "я": "ya",
}

IDENTIFIER_FIELD_NAMES = frozenset(
    {
        "identifiers",
        "identifier",
        "ein",
        "lei",
        "inn",
        "ogrn",
        "tax_id",
        "registration_number",
    }
)


def transliterate_cyrillic(text: str) -> str:
    """Transliterate East-Slavic Cyrillic characters to unified ASCII Latin.

    Parameters
    ----------
    text : str
        Input text potentially containing Cyrillic characters

    Returns
    -------
    str
        Text with Cyrillic letters mapped to unified Latin equivalents
    """
    if not _HAS_CYRILLIC_RE.search(text):
        return text
    transliterated = "".join(_CYRILLIC_TO_LATIN.get(ch, ch) for ch in text.lower())
    return re.sub(r"\s+", " ", transliterated).strip()


def normalize_for_blocking(name: str) -> str:
    """Normalize Slavic and cross-script firm names before embedding.

    Spelled-out Russian and Ukrainian legal prefixes such as
    ``ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ`` and
    ``Товариство з обмеженою відповідальністю`` consume ~85% of WordPiece
    tokens, causing English embedders to cluster firms by legal-form language
    instead of company name. Stripping these legal forms and transliterating
    Cyrillic to unified East-Slavic Latin aligns Ukrainian, Russian, and Latin
    firm names while leaving non-Slavic Latin text untouched.

    Parameters
    ----------
    name : str
        Raw entity name or title

    Returns
    -------
    str
        Normalized text for semantic blocking
    """
    text = name.strip()
    if not text:
        return text

    has_cyrillic = bool(_HAS_CYRILLIC_RE.search(text))
    has_latin_slavic = bool(_LATIN_SLAVIC_LEGAL_RE.search(text))
    if not has_cyrillic and not has_latin_slavic:
        return text

    cleaned = _QUOTE_RE.sub(" ", text)
    if has_cyrillic:
        cleaned = _CYR_LEGAL_RE.sub(" ", cleaned)
    cleaned = _LATIN_SLAVIC_LEGAL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[\(\)]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-;:")

    if len(cleaned) < 2:
        cleaned = text

    if _HAS_CYRILLIC_RE.search(cleaned):
        cleaned = transliterate_cyrillic(cleaned)
    return cleaned


def extract_blocking_identifiers(attributes: dict[str, object]) -> set[str]:
    """Extract normalized high-specificity registration or tax identifiers.

    Parameters
    ----------
    attributes : dict[str, object]
        Entity attributes dictionary

    Returns
    -------
    set[str]
        Lowercase alphanumeric tokens of length >= 5 containing at least one digit
    """
    tokens: set[str] = set()
    for key, value in attributes.items():
        if not value or not isinstance(value, str):
            continue
        clean_key = key.removeprefix("l_").removeprefix("r_").lower()
        if clean_key not in IDENTIFIER_FIELD_NAMES:
            continue
        for raw_token in re.split(r"[;,\|]+", value):
            token = re.sub(r"[^a-z0-9]", "", raw_token.lower())
            if len(token) >= 5 and any(ch.isdigit() for ch in token):
                tokens.add(token)
    return tokens
