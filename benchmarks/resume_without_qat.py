"""Compatibility entry: resume the same suite through its normal checked launcher."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    subprocess.run([sys.executable,str(ROOT/'benchmarks/paper_products.py'),
                    '--output',str(args.output.resolve())],cwd=ROOT,check=True)
