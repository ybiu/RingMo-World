"""Resolve relative video paths in a CSV manifest."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, required=True,
                        help='Root prepended to relative paths in the manifest')
    args = parser.parse_args()

    with args.input.open() as infile, args.output.open('w') as outfile:
        for line in infile:
            relative_path, label = line.strip().rsplit(' ', 1)
            outfile.write(f'{args.root / relative_path} {label}\n')


if __name__ == '__main__':
    main()
