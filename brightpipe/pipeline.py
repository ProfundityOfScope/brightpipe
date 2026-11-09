"""Master script that runs the step modules listed in the run's config.json"""

import importlib
import argparse as ap

from brightpipe.context import PipelineContext


def main(workdir=None, restart=False, restart_from=None):
    """Run the steps in config.steps that are not yet complete.

    ``restart`` drops state.json entirely. ``restart_from='flagging'`` marks
    that step and every later one incomplete and keeps everything before it,
    so a calibration change reruns without re-importing."""
    ctx = PipelineContext.load(workdir, restart=restart)
    ctx.config.validate()
    if restart_from:
        steps = ctx.config.steps
        if restart_from not in steps:
            raise ValueError(f'{restart_from!r} is not in config.steps {steps}')
        for name in steps[steps.index(restart_from):]:
            ctx.status.pop(name, None)
        ctx.save()
        print(f'[pipeline] restarting from {restart_from}')

    for name in ctx.config.steps:
        if ctx.is_complete(name):
            print(f'[pipeline] {name}: already complete, skipping')
            continue
        mod = importlib.import_module(f'brightpipe.steps.{name}')
        missing = [r for r in getattr(mod, 'REQUIRES', ()) if not ctx.is_complete(r)]
        if missing:
            raise RuntimeError(f'[pipeline] {name} needs {missing} complete first '
                               f'(status: {[s for s, v in ctx.status.items() if v]})')
        print(f'[pipeline] {name}: starting')
        mod.run(ctx)
        ctx.mark_complete(name)  # save the state
    return ctx


if __name__ == '__main__':
    parser = ap.ArgumentParser()
    parser.add_argument('workdir', nargs='?', default=None,
                        help='run directory (default: cwd)')
    parser.add_argument('-r', '--restart', action='store_true',
                        help='ignore existing state.json (config.json is kept)')
    parser.add_argument('-f', '--from', dest='restart_from', default=None,
                        help='rerun from this step onward, keeping earlier results')
    args, _ = parser.parse_known_args()
    main(workdir=args.workdir, restart=args.restart, restart_from=args.restart_from)
