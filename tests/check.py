"""
Run every CASA-free check of brightpipe:

    python tests/check.py [/path/to/brightpipe]

Each check_*.py stubs casatasks and casatools and exercises the parsers
(sched key file, FITS-IDI tables, ANTAB gains, FLAG_CMD windows) and the
pure logic of the pipeline (config, context, restart semantics, bandpass
scan selection, imaging geometry, association). Needs numpy and astropy.
The two _mpc.key files in tests/data/ are the schedule fixtures.
"""

import os
import sys
import glob
import subprocess

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(here)
failed = []
for script in sorted(glob.glob(os.path.join(here, 'check_*.py'))):
    name = os.path.basename(script)
    result = subprocess.run([sys.executable, script, root], capture_output=True, text=True)
    if result.returncode == 0:
        print(f'ok    {name}')
    else:
        failed.append(name)
        print(f'FAIL  {name}')
        print(result.stdout[-1500:])
        print(result.stderr[-1500:])
sys.exit(1 if failed else 0)
