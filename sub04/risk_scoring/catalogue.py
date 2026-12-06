"""Star catalogue lookup for Sub-topic 4: the demo catalogue of held-out stars.

Plain Python and pandas only: no Streamlit, no printing, no logging.
The catalogue file is only read: nothing is written and no row is added to the
training data. The file holds the eight columns the app needs and nothing
else, so there is no label in it and no label can reach the model.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

# The demo catalogue: the test stars of the training data, with the six inputs
# of the model and nothing else.
CATALOGUE_CSV = config.BASE_DIR / "data" / "catalogue" / "demo_catalogue.csv"

STAR_ID_COLUMN = "star_id"
PLANET_COLUMN = "planet"

# The six values that reach the validation, the formula and the model. The
# star type is not in the list: the app derives it from the temperature.
INPUT_COLUMNS = ("koi_sma", "flare_rate_month", "flare_rate_all", "max_logE", "Teff", "cme_prob")

# The columns the catalogue file has to hold.
REQUIRED_COLUMNS = (STAR_ID_COLUMN, PLANET_COLUMN) + INPUT_COLUMNS


@dataclass
class CatalogueEntry:
    """One planet of a catalogue star: the six inputs."""

    star_id: str
    planet: str
    inputs: dict


def load_catalogue(path=None):
    """Return the catalogue entries of the demo catalogue file."""
    csv_path = Path(path) if path is not None else Path(CATALOGUE_CSV)
    frame = pd.read_csv(csv_path)
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(
            "The catalogue file is missing the column(s): {0}. It has these columns: {1}".format(
                ", ".join(missing), ", ".join(str(name) for name in frame.columns)
            )
        )

    entries = []
    for _, row in frame.iterrows():
        entries.append(
            CatalogueEntry(
                star_id=_text(row[STAR_ID_COLUMN]),
                planet=_text(row[PLANET_COLUMN]),
                inputs={name: row[name] for name in INPUT_COLUMNS},
            )
        )
    return entries


def find_star(entries, star_id):
    """Return the entries of one star. The ID is trimmed and matched exactly."""
    wanted = _text(star_id)
    if not wanted:
        return []
    return [entry for entry in entries if entry.star_id == wanted]


def planet_label(entry):
    """Return the label of one planet in the planet picker."""
    if entry.planet:
        return entry.planet
    return format_value(entry.inputs.get("koi_sma", ""))


def input_text(entry):
    """Return the six values of an entry as text, ready for the input fields."""
    return {name: format_value(entry.inputs.get(name, "")) for name in INPUT_COLUMNS}


def format_value(value):
    """Return the value as text for an input field. The text is the same number back."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _text(value):
    """Return the value as plain text, without the spaces around it."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()
