from pathlib import Path
import argparse
import sys
from inputs import root


def run():
    cli = argparse.ArgumentParser()
    cli.add_argument('destination', type=Path)
    cli.add_argument('mode', choices=['test', 'trial', 'plots', 'evidence'])
    cli.add_argument('--workers', type=int, default=1, choices=range(1, 9))
    cli.add_argument('--emf', action='store_true')
    args = cli.parse_args()
    dest = args.destination.resolve()
    if not __debug__ or dest.is_relative_to(root.parent) or dest.exists():
        cli.error('Choose a new output directory outside the paper folder and enable assertions')
    dest.mkdir(parents=True)
    if args.mode == 'plots':
        results = root / 'Decision' / 'results'
    else:
        from local_moments import coupling, adjacent
        from responses import response_tables
        from sensing import sensing, test
        results = dest / 'results'
        small = args.mode in ('trial', 'test')
        test()
        import information
        information.test()
        response_tables(results)
        coupling(results, small)
        adjacent(results, small)
        if args.mode == 'test':
            return
        from combined import run as combined
        combined(results, small)
        information.run(results, small)
        sensing(results, small, args.workers)
        from depth import refine
        refine(results, small, args.workers)
        print('Completed local demand and observation calculations', flush=True)
    from figures import export
    export(dest / 'art', results, args.emf, args.mode == 'trial')


if __name__ == '__main__':
    run()
