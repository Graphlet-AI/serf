"""Typed record schemas for the OpenSanctions Pairs benchmark (Dataset 1).

Both sides come from the OpenSanctions FollowTheMoney graph (Smith et al.,
NeurIPS 2026 Evaluations and Datasets Track, arXiv:2603.11051) across 293
global sanctions lists, politically exposed person registries, law-enforcement
watchlists, and corporate registries. Each record is flattened into eight
attributes: primary name, alternate names/transliterations, FollowTheMoney
schema type, birth or incorporation dates, ISO country codes, addresses/birth
places, official registration/tax/document identifiers, and role/topic notes.
"""

from pydantic import Field

from serf.dspy.schemas.base import EntityMatchCandidate, EntitySide, SourceText


class OpenSanctionsLeftRecord(EntitySide):
    """Left-side entity record from the OpenSanctions Pairs benchmark."""

    source_name: SourceText = Field(
        default="OpenSanctions left",
        description="Left-hand OpenSanctions watchlist, PEP, or corporate registry record",
    )

    name: SourceText = Field(
        default="",
        description=(
            "Primary display name (caption) from the source watchlist or registry. "
            "May be in Latin, Cyrillic, Arabic, or CJK script, so two records for "
            "the same person or company can have zero token overlap in `name` "
            "when one is transliterated in `aliases`."
        ),
    )
    aliases: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated alternate names, transliterations, patronymic "
            "variants, maiden/former names, or corporate abbreviations (e.g. OOO "
            "vs LLC, AO vs JSC). Present on roughly two rows in five; cross-match "
            "`name` against `aliases` on the other side before concluding two "
            "names disagree."
        ),
    )
    schema_type: SourceText = Field(
        default="",
        description=(
            "FollowTheMoney entity schema: `Person`, `Company`, `Organization`, "
            "`LegalEntity`, `Position`, `Vessel`, `Security`, `CryptoWallet`, or "
            "`Airplane`. `Company`, `Organization`, and `LegalEntity` cross-match "
            "freely in the gold standard, and `LegalEntity` occasionally pairs "
            "with `Person`, whereas `Person` never matches `Company`, `Vessel`, "
            "or `Security`."
        ),
    )
    birth_date: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated birth dates (for people), incorporation dates "
            "(for companies), or build dates (for vessels), formatted as YYYY or "
            "YYYY-MM-DD. Comparable on 54.2% of gold pairs, where exact agreement "
            "is 86.6% against 0.27% on near misses, and year-prefix compatibility "
            "(`1969` vs `1969-06-16`) accounts for most of the rest."
        ),
    )
    countries: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated two-letter ISO country codes from nationality, "
            "citizenship, jurisdiction, residence, or vessel flag. Present on "
            "both sides for 88.6% of gold pairs and agrees on 95.6% of them "
            "against 47.2% of near misses."
        ),
    )
    addresses: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated street addresses, cities, or birth places. "
            "Missing on roughly half of records and often written at different "
            "granularities or scripts (`Moscow` vs `119021 Moscow, ul. Lva "
            "Tolstogo`), so shared city/street tokens support a match while "
            "unusable or differently formatted addresses do not refute one."
        ),
    )
    identifiers: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated official identifiers: passport or national ID "
            "numbers, Russian INN/OGRN/KPP, LEI, IMO vessel number, ISIN, BIC, "
            "DUNS, or Wikidata QID. Comparable on 34.4% of gold pairs, where "
            "exact string agreement is 64.0% against 0.08% on near misses; two "
            "different sources may list different identifier types (e.g. INN on "
            "one side and OGRN or Wikidata QID on the other), which is not a "
            "conflict, whereas two different values of the same identifier type "
            "(such as two distinct ISINs or Wikidata QIDs) rule the pair out."
        ),
    )
    description: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated gender, legal form, public office positions, "
            "topic tags (`sanction`, `role.pep`, `crime.terror`, `debarment`), "
            "and free-text notes."
        ),
    )


class OpenSanctionsRightRecord(EntitySide):
    """Right-side entity record from the OpenSanctions Pairs benchmark."""

    source_name: SourceText = Field(
        default="OpenSanctions right",
        description="Right-hand OpenSanctions watchlist, PEP, or corporate registry record",
    )

    name: SourceText = Field(
        default="",
        description=(
            "Primary display name from the right-hand watchlist, PEP database, "
            "or corporate registry. A small number of stub records carry a "
            "generic schema label (`Company`, `Person`) in `name` and hold their "
            "distinguishing signal in `aliases`, `identifiers`, or `description`."
        ),
    )
    aliases: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated alternate names, transliterations, or former "
            "names on the right-hand record. Check whether any alias here matches "
            "the left record's `name` or `aliases` across scripts and word orders."
        ),
    )
    schema_type: SourceText = Field(
        default="",
        description=(
            "FollowTheMoney entity schema on the right-hand record (`Person`, "
            "`Company`, `Organization`, `LegalEntity`, `Position`, `Vessel`, "
            "`Security`, `CryptoWallet`, `Airplane`)."
        ),
    )
    birth_date: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated birth, incorporation, or build dates on the "
            "right-hand record (YYYY or YYYY-MM-DD)."
        ),
    )
    countries: SourceText = Field(
        default="",
        description=("Semicolon-separated two-letter ISO country codes on the right-hand record."),
    )
    addresses: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated street addresses, cities, or birth places on "
            "the right-hand record."
        ),
    )
    identifiers: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated registration, tax, passport, vessel, security, "
            "or Wikidata identifiers on the right-hand record."
        ),
    )
    description: SourceText = Field(
        default="",
        description=(
            "Semicolon-separated gender, legal form, positions, topic tags, and "
            "notes on the right-hand record."
        ),
    )


class OpenSanctionsPairsCandidate(EntityMatchCandidate):
    """Pairwise judgement linking an OpenSanctions left record to a right record."""

    left: OpenSanctionsLeftRecord = Field(
        ...,
        description="The left-side OpenSanctions record in the candidate pair.",
    )
    right: OpenSanctionsRightRecord = Field(
        ...,
        description="The right-side OpenSanctions record in the candidate pair.",
    )
