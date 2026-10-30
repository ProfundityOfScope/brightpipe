"""Master script that runs the step modules listed in the run's config.json"""

import importlib
import argparse as ap

from brightpipe.context import PipelineContext


def main(workdir=None, restart=False):
    ctx = PipelineContext.load(workdir, restart=restart)
    ctx.config.validate()

    for name in ctx.config.steps:
        if ctx.is_complete(name):
            print(f'[pipeline] {name}: already complete, skipping')
            continue
        mod = importlib.import_module(f'brightpipe.steps.{name}')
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
    args, _ = parser.parse_known_args()
    main(workdir=args.workdir, restart=args.restart)
