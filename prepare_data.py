#!/usr/bin/env python3
"""FIX 8: download CIFAR once, before any array job starts.

Forty workers calling download=True against one data directory race on the
same tar and the same extraction path. Run this once per cluster filesystem,
then every job asserts the data is present and never downloads.

    python prepare_data.py --data-dir /mnt/.../hpo/data
"""
import argparse
import torchvision

p = argparse.ArgumentParser()
p.add_argument("--data-dir", required=True)
a = p.parse_args()

for cls in (torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR100):
    for train in (True, False):
        cls(root=a.data_dir, train=train, download=True)
        print(f"ready: {cls.__name__} train={train}")
print(f"\nAll CIFAR data under {a.data_dir}. Jobs may now run with download=False.")
