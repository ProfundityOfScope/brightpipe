"""
The Fermi association of the session's detections and candidates, and the
account of its phase centers against the Fermi ellipses; the method is in
brightpipe/association.py.

Reads catalog/catalog_fields.ecsv and the key file in input/. The Fermi
catalog is the packaged 4FGL-DR3 unless config.fermi_catalog names another;
the selection's own table of sources is the packaged one.
"""

REQUIRES = ('catalog',)   # steps that must be complete first

import os
import hashlib

from .. import association


def run(ctx):
    if ctx.field_subset:
        print('[association] skipped in a field subset run: it reads the catalog of the whole session')
        return
    fermi = ctx.config.fermi_catalog or association.PACKAGED_FERMI
    if not os.path.exists(fermi):
        raise FileNotFoundError(f'{fermi}: config.fermi_catalog names no file')
    rows = association.run_session(ctx.workdir, fermi, association.PACKAGED_SELECTION, session=ctx.session_name)
    with open(fermi, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    inside = 0
    for row in rows:
        if row['inside95']:
            inside += 1
    # the catalog is recorded by name and digest, never by its path
    ctx.association = {'fermi': os.path.basename(fermi), 'sha256': digest, 'scored': len(rows), 'inside95': inside}
