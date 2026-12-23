"""Typed record schemas for the USORG-Bench benchmark (Dataset 2).

Both sides are US organization records drawn from 15 public federal and state
registries (USAspending FPDS contracts, recipient profiles, and DoD subawards;
SEC EDGAR; CMS hospital and cost reports; FCC ULS and LMS; USAC E-Rate; and the
Colorado, Connecticut, New York, and Oregon business registries), labelled by
shared government identifiers (SAM.gov UEI, SEC CIK, CMS CCN, FCC FRN, USAC BEN
or SPIN, or state filing number). Following the USORG-Bench leaderboard rule,
only ``name``, ``address``, ``city``, ``state``, and ``zip5`` (plus opaque record
IDs) are exposed to the matcher.
"""

from pydantic import Field

from serf.dspy.schemas.base import EntityMatchCandidate, EntitySide, SourceText


class UsorgLeftRecord(EntitySide):
    """Left-side US organization record from USORG-Bench."""

    source_name: SourceText = Field(
        default="USORG left",
        description="Left-hand US federal or state registry organization record",
    )

    name: SourceText = Field(
        default="",
        description=(
            "Organization legal or operating/DBA name as printed by the source "
            "registry. Exact string equality holds on only 6.1% of gold pairs "
            "(median token Jaccard 0.50), because true matches include corporate "
            "renames, DBAs, inverted word orders (`BOEING COMPANY, THE`), and "
            "operating-company vs facility names at the same address, while hard "
            "non-matches often have identical names in different states."
        ),
    )
    address: SourceText = Field(
        default="",
        description=(
            "Street address line from the filing or contract record. Present on "
            "90.2% of gold pairs and agrees exactly on 67.4% of them against "
            "0.26% of near misses. Placeholder strings `No information provided` "
            "and `NONE` appear when the source omitted the street address and "
            "must be treated as missing rather than as a shared address."
        ),
    )
    city: SourceText = Field(
        default="",
        description=(
            "City name from the business address. Comparable on 92.9% of gold "
            "pairs and agrees on 91.4% of them against 2.4% of near misses."
        ),
    )
    state: SourceText = Field(
        default="",
        description=(
            "Two-letter US state or territory postal code. Comparable on 96.9% "
            "of gold pairs and agrees on 97.4% of them against 11.1% of near "
            "misses; same-name organizations in different states are almost "
            "always distinct entities."
        ),
    )
    zip5: SourceText = Field(
        default="",
        description=(
            "Five-digit US Postal Service ZIP code. Comparable on 92.9% of gold "
            "pairs and agrees exactly on 87.3% of them against 0.73% of near "
            "misses."
        ),
    )


class UsorgRightRecord(EntitySide):
    """Right-side US organization record from USORG-Bench."""

    source_name: SourceText = Field(
        default="USORG right",
        description="Right-hand US federal or state registry organization record",
    )

    name: SourceText = Field(
        default="",
        description=(
            "Organization legal or trade/DBA name from the right-hand federal or "
            "state registry record."
        ),
    )
    address: SourceText = Field(
        default="",
        description=(
            "Street address line on the right-hand record; treat `No information "
            "provided` and `NONE` as missing."
        ),
    )
    city: SourceText = Field(
        default="",
        description="City name on the right-hand organization record.",
    )
    state: SourceText = Field(
        default="",
        description="Two-letter US state or territory code on the right-hand record.",
    )
    zip5: SourceText = Field(
        default="",
        description="Five-digit US ZIP code on the right-hand record.",
    )


class UsorgBenchCandidate(EntityMatchCandidate):
    """Pairwise judgement linking a left USORG-Bench record to a right record."""

    left: UsorgLeftRecord = Field(
        ...,
        description="The left-side US organization record in the candidate pair.",
    )
    right: UsorgRightRecord = Field(
        ...,
        description="The right-side US organization record in the candidate pair.",
    )
