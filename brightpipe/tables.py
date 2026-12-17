"""
The tables brightpipe writes. A table is described once, as a list of
(name, type, unit, what it holds), and that list drives the writers. The
tables a session writes into catalog/ are ECSV, a text table whose header
gives the unit of each column and a line on what it holds. The tables
written over several sessions are FITS binary tables that carry the same.
astropy reads both back with units and descriptions.
"""

import numpy as np
from astropy.io import fits
from astropy.table import Table, MaskedColumn

BLANK = {str: '', float: 0.0, int: 0, bool: False}      # what sits under the mask of a blank cell


def names(columns):
    """The column names of a table description, in order"""
    found = []
    for column in columns:
        found.append(column[0])
    return found


def row(column_names, base, **values):
    """A row with every column present, unset ones None"""
    made = dict.fromkeys(column_names)
    made.update(base)
    made.update(values)
    return made


def build(columns, rows):
    """An astropy table of ``rows`` (dicts) with the columns of a table
    description; a value of None or '' is a blank cell"""
    table = Table()
    for name, kind, unit, text in columns:
        data = []
        mask = []
        for row in rows:
            value = row.get(name)
            blank = value is None or (isinstance(value, str) and value == '')
            mask.append(blank)
            if blank:
                data.append(BLANK[kind])
            else:
                data.append(kind(value))
        table[name] = MaskedColumn(data, mask=mask, dtype=kind, unit=unit, description=text)
    return table


def write(path, columns, rows):
    """Write ``rows`` as ECSV"""
    build(columns, rows).write(path, format='ascii.ecsv', delimiter=',', overwrite=True)


def write_fits(path, columns, rows, cards=()):
    """Write ``rows`` as a FITS binary table; ``cards`` are (keyword, value,
    comment) for its header. A blank number is NaN, a blank whole number
    the TNULL of its column, a blank text empty. FITS has no blank for a
    flag: a blank flag is written false."""
    table = build(columns, rows)
    for name, kind, unit, text in columns:
        if kind is bool:
            table[name].mask[:] = False         # BLANK[bool] sits under the mask
    table.write(path, format='fits', overwrite=True)      # this writer keeps the descriptions
    with fits.open(path, mode='update') as hdus:
        for keyword, value, comment in cards:
            hdus[1].header[keyword] = (value, comment)


def read(path):
    """The rows of an ECSV table as dicts of plain Python values. A blank
    cell is None in a column of numbers and '' in a column of text."""
    table = Table.read(path, format='ascii.ecsv')
    rows = []
    for record in table:
        row = {}
        for name in table.colnames:
            value = record[name]
            if value is np.ma.masked:
                row[name] = '' if table[name].dtype.kind in 'US' else None
            elif hasattr(value, 'item'):
                row[name] = value.item()
            else:
                row[name] = value
        rows.append(row)
    return rows
