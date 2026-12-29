#!/usr/bin/env python3
"""Render the approved manuscript Figure 2 and Figure 3 from frozen aggregate inputs.

Figure 2 = simulation figure (role recovery, effect estimation, and selective borrowing)
Figure 3 = clinical figure (ICU insulin study and source-diagnostic results)

No experiments, model fitting, or restricted-clinical extraction are performed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent

def run(cmd):
    subprocess.run(cmd, check=True)

def convert_pdf_to_png(pdf_path: Path, dpi: int):
    png_stem = pdf_path.with_suffix('')
    run(['pdftocairo', '-png', '-singlefile', '-r', str(dpi), str(pdf_path), str(png_stem)])

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=['2', '3', 'all'], default='all')
    parser.add_argument('--output', type=Path, default=REPO / 'figures', help='Output directory (default: repository figures/)')
    parser.add_argument('--png-dpi', type=int, default=900, help='PNG resolution when exporting PNG companions (default: 900)')
    parser.add_argument('--png', action='store_true', help='Also export PNG companions via pdftocairo')
    parser.add_argument('--tables', action='store_true', help='Also export conference table snippets to tables/conference/')
    args = parser.parse_args(argv)

    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = ['2', '3'] if args.figure == 'all' else [args.figure]
    jobs = []
    if '2' in selected:
        jobs.append((ROOT / 'simulation_figure.py', output / 'figure2.pdf'))
    if '3' in selected:
        jobs.append((ROOT / 'clinical_figure.py', output / 'figure3.pdf'))

    for script, dest in jobs:
        run(['python', str(script), '--out', str(dest)])
        print(f'Wrote {dest}')
        if args.png:
            convert_pdf_to_png(dest, args.png_dpi)
            print(f'Wrote {dest.with_suffix(".png")}')

    if args.tables:
        table_dir = REPO / 'tables' / 'conference'
        run(['python', str(ROOT / 'conference_tables.py'), '--out', str(table_dir)])
        print(f'Wrote table snippets to {table_dir}')
    return 0

if __name__ == '__main__':
    sys.exit(main())
