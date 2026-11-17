"""python -m brightpipe.plots [session_dir] [plot names...]"""

import os
import sys

from ..context import PipelineContext
from ..pipeline import start_log
from . import make_all, ALL_PLOTS

dirs = [a for a in sys.argv[1:] if os.path.isdir(a)]
names = [a for a in sys.argv[1:] if a in ALL_PLOTS]
ctx = PipelineContext.load(dirs[-1] if dirs else None)
start_log(ctx)
make_all(ctx, which=names or None)
