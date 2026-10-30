# BRIGHTPIPE

This is a little package mainly meant to be useful in reducing a single dataset, although reasonably it could be extended to others.

Steps in reduction are split out individually so a user can interrogate the data manually at any stage they like, or just let the pipeline do its thing and speedrun the entire process. Install brightpipe into your local CASA and then you can do stuff like this

```python
from brightpipe.context import PipelineContext
from brightpipe.steps import importdata

ctx = PipelineContext.load()   # config.json + state.json from the cwd
importdata.run(ctx)            # import the data, using existing context
```

or run everything with `python -m brightpipe.pipeline [workdir]` (`-r` ignores an existing `state.json`).

## Layout of a run

One working directory per observing session, with the `.idifits` files dropped in it. The first `load()` there writes a `config.json` from the defaults in `brightpipe/config.py` (or clones `$BRIGHTPIPE_BASE_CONFIG` if that points at another run's config). Edit it to tune the run; `steps` is the ordered list of step modules the pipeline executes, so a one-off step can be inserted for a single session.

Everything recorded in `state.json` is relative to the working directory, so a run can be moved around or loaded from elsewhere:

```python
ctx = PipelineContext.load('/data/vlba/BB435C')
ctx.ms                         # /data/vlba/BB435C/work/obs.ms
ctx.path(ctx.sources['P173P00']['lower']['fits'])
```

Steps hand CASA absolute paths via `ctx.path(...)`; anything they store back in `ctx` stays relative.
