"""Tests for entity name normalization."""

from serf.block.normalize import (
    extract_blocking_identifiers,
    get_acronyms,
    get_basename,
    get_corporate_ending,
    get_multilingual_stop_words,
    normalize_for_blocking,
    normalize_name,
    remove_domain_suffix,
    transliterate_cyrillic,
)


def test_normalize_name_basic() -> None:
    """Test basic name normalization."""
    assert normalize_name("Apple Inc.") == "apple inc"


def test_normalize_name_whitespace() -> None:
    """Test whitespace collapsing."""
    assert normalize_name("  Multiple   Spaces  ") == "multiple spaces"


def test_normalize_name_punctuation() -> None:
    """Test punctuation removal."""
    assert normalize_name("O'Brien & Associates, L.L.C.") == "o brien associates l l c"


def test_normalize_name_unicode() -> None:
    """Test unicode normalization."""
    result = normalize_name("Ünited Tëchnologies")
    assert "united" in result.lower()


def test_get_basename_inc() -> None:
    """Test removing Inc. suffix."""
    assert get_basename("Apple Inc.") == "Apple"


def test_get_basename_llc() -> None:
    """Test removing LLC suffix."""
    assert get_basename("Google LLC") == "Google"


def test_get_basename_no_suffix() -> None:
    """Test name without corporate suffix."""
    result = get_basename("Alphabet")
    assert result == "Alphabet"


def test_get_corporate_ending() -> None:
    """Test extracting corporate ending."""
    ending = get_corporate_ending("Microsoft Corporation")
    assert "Corporation" in ending


def test_get_acronyms_multi_word() -> None:
    """Test acronym generation from multi-word name."""
    result = get_acronyms("International Business Machines")
    assert "IBM" in result


def test_get_acronyms_single_word() -> None:
    """Test that single words don't generate acronyms."""
    result = get_acronyms("Apple")
    assert result == []


def test_get_acronyms_filters_stop_words() -> None:
    """Test that stop words are filtered from acronyms."""
    result = get_acronyms("Bank of America Corporation")
    # "of" should be filtered, so acronym is "BA" not "BOA"
    assert len(result) > 0
    acronym = result[0]
    assert "O" not in acronym  # "of" was filtered


def test_get_multilingual_stop_words() -> None:
    """Test stop words include multiple languages."""
    stop_words = get_multilingual_stop_words()
    assert "the" in stop_words
    assert "and" in stop_words
    assert "der" in stop_words  # German
    assert "le" in stop_words  # French
    assert "el" in stop_words  # Spanish


def test_remove_domain_suffix_com() -> None:
    """Test removing .com suffix."""
    assert remove_domain_suffix("amazon.com") == "amazon"


def test_remove_domain_suffix_co_uk() -> None:
    """Test removing .co.uk suffix."""
    assert remove_domain_suffix("amazon.co.uk") == "amazon"


def test_remove_domain_suffix_none() -> None:
    """Test name without domain suffix."""
    assert remove_domain_suffix("Amazon") == "Amazon"


def test_remove_domain_suffix_ai() -> None:
    """Test removing .ai suffix."""
    assert remove_domain_suffix("graphlet.ai") == "graphlet"


def test_normalize_for_blocking_aligns_ukrainian_and_russian_llcs() -> None:
    """Ukrainian and Russian LLC prefixes collapse to identical Latin core names."""
    ua = 'Товариство з обмеженою відповідальністю "СКС"'
    ru = 'ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "СКС"'
    assert normalize_for_blocking(ua) == "sks"
    assert normalize_for_blocking(ru) == "sks"

    ua_geo = 'Товариство з обмеженою відповідальністю "Геодар"'
    ru_geo = 'ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "ГЕОДАР"'
    assert normalize_for_blocking(ua_geo) == normalize_for_blocking(ru_geo) == "geodar"

    ua_mos = 'Товариство з обмеженою відповідальністю "Мослєгєнда"'
    ru_mos = 'ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "МОСЛЕГЕНДА"'
    assert normalize_for_blocking(ua_mos) == normalize_for_blocking(ru_mos) == "moslegenda"


def test_normalize_for_blocking_aligns_jsc_and_cross_script_firms() -> None:
    """JSC prefixes and Cyrillic-to-Latin firm pairs normalize to matching strings."""
    ua_jsc = 'Акціонерне товариство "РосБізнесКонсалтинг"'
    ru_jsc = 'АКЦИОНЕРНОЕ ОБЩЕСТВО "РОСБИЗНЕСКОНСАЛТИНГ"'
    assert normalize_for_blocking(ua_jsc) == normalize_for_blocking(ru_jsc) == "rosbizneskonsalting"

    ru_cyr = 'ОБЩЕСТВО С ОГРАНИЧЕННОЙ ОТВЕТСТВЕННОСТЬЮ "ТПЗ-РОНДОЛЬ"'
    ru_lat = "TPZ-Rondol OOO"
    assert normalize_for_blocking(ru_cyr) == "tpz-rondol"
    assert normalize_for_blocking(ru_lat).lower() == "tpz-rondol"


def test_normalize_for_blocking_leaves_non_slavic_english_untouched() -> None:
    """Non-Slavic English titles (such as software products) are not altered."""
    assert (
        normalize_for_blocking("microsoft onenote 2007 ( pc )") == "microsoft onenote 2007 ( pc )"
    )
    assert normalize_for_blocking("vegas 6 for pc") == "vegas 6 for pc"
    assert normalize_for_blocking("Apple Inc.") == "Apple Inc."


def test_transliterate_cyrillic_folds_ukrainian_and_russian() -> None:
    """Ukrainian and Russian orthographic variants fold into shared Latin."""
    assert transliterate_cyrillic("Кіраса") == transliterate_cyrillic("Кираса") == "kirasa"
    assert transliterate_cyrillic("Hello World") == "Hello World"


def test_extract_blocking_identifiers() -> None:
    """High-specificity registration/tax IDs are normalized and extracted."""
    attrs: dict[str, object] = {
        "l_identifiers": "7714416857; 5177746100142; N/A",
        "r_lei": "549300-837K",
        "l_name": "Test Corp",
    }
    tokens = extract_blocking_identifiers(attrs)
    assert "7714416857" in tokens
    assert "5177746100142" in tokens
    assert "549300837k" in tokens
    assert "na" not in tokens
