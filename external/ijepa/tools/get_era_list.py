"""Create train and test manifests from an ERA video directory."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--train-output', type=Path, default=Path('train_files.csv'))
    parser.add_argument('--test-output', type=Path, default=Path('test_files.csv'))
    args = parser.parse_args()

    category_map = {}
    train_rows = []
    test_rows = []
    for path in sorted(args.root.glob('*.mp4')):
        parts = path.name.split('_')
        if len(parts) < 2 or parts[0] not in {'Tra', 'Test'}:
            continue
        category = parts[1]
        label = category_map.setdefault(category, len(category_map))
        row = [f'{path} {label}']
        (train_rows if parts[0] == 'Tra' else test_rows).append(row)

    for output, rows in ((args.train_output, train_rows), (args.test_output, test_rows)):
        with output.open('w', newline='') as handle:
            csv.writer(handle).writerows(rows)

    print(f'categories={len(category_map)} train={len(train_rows)} test={len(test_rows)}')


if __name__ == '__main__':
    main()
