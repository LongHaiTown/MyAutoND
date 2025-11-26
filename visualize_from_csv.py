"""Read a results CSV and create t-SNE and KernelPCA visualizations.

Usage example:
  python visualize_from_csv.py --csv results_pso\present80_related-key_best_weighted_differences.csv --num-bits 80 --out-prefix results_pso\present80_related-key

The script expects a CSV with a column named `Difference` and a column with the score
(it will search for a column containing "score" case-insensitive if `Weighted score` name differs).
"""
import argparse
import re
import numpy as np
import sys

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='Path to results CSV')
    p.add_argument('--num-bits', required=True, type=int, help='Number of bits for each difference')
    p.add_argument('--out-prefix', required=True, help='Prefix for output files')
    p.add_argument('--perplexity', type=float, default=30.0)
    return p.parse_args()

def extract_first_hex(s: str):
    if not isinstance(s, str):
        s = str(s)
    # find 0x... hex tokens
    m = re.search(r'0x[0-9a-fA-F]+', s)
    if m:
        return m.group(0)
    # fallback: find any hex-like group
    m2 = re.search(r'([0-9a-fA-F]+)', s)
    if m2:
        return '0x' + m2.group(1)
    return None

def hex_to_bitarray(hexstr: str, num_bits: int):
    # hexstr may start with 0x
    try:
        val = int(hexstr, 16)
    except Exception:
        # fallback: try interpret as int base 10
        val = int(hexstr, 0)
    b = bin(val)[2:]
    if len(b) < num_bits:
        b = b.zfill(num_bits)
    elif len(b) > num_bits:
        # take least-significant bits
        b = b[-num_bits:]
    return np.array([int(ch) for ch in b], dtype=np.uint8)

def main():
    args = parse_args()

    try:
        import pandas as pd
    except Exception as e:
        print('pandas is required to run this script. Install with `pip install pandas`')
        raise

    try:
        from visualization import visualize_differences
    except Exception as e:
        print('Could not import local visualization helpers (visualization.py). Make sure file exists.')
        raise

    df = pd.read_csv(args.csv)

    # Find score column
    score_col = None
    for c in df.columns:
        if 'score' in c.lower():
            score_col = c
            break
    if score_col is None:
        # fallback to last column
        score_col = df.columns[-1]

    diffs = df.get('Difference')
    if diffs is None:
        raise ValueError('CSV does not contain a `Difference` column')

    X = []
    scores = []
    float_re = re.compile(r'[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?')
    for idx, row in df.iterrows():
        raw = row['Difference']
        hx = extract_first_hex(raw)
        if hx is None:
            # try raw numeric (unlikely for Difference)
            try:
                arr = hex_to_bitarray(str(raw), args.num_bits)
            except Exception:
                # skip unparsable rows
                continue
        else:
            arr = hex_to_bitarray(hx, args.num_bits)
        # parse score robustly (handles values like "{0.6825}")
        raw_score = row[score_col]
        m = float_re.search(str(raw_score))
        if not m:
            # skip if no numeric score
            continue
        score = float(m.group(0))
        X.append(arr)
        scores.append(score)

    if len(X) == 0:
        print('No differences parsed from CSV; aborting')
        sys.exit(1)

    X = np.vstack(X)
    scores = np.array(scores)

    print(f'Parsed {X.shape[0]} differences, each {X.shape[1]} bits')

    res = visualize_differences(X, scores, args.out_prefix, tsne_kwargs={'perplexity': args.perplexity}, kpca_kwargs={'kernel':'rbf'})
    print('Done. Generated:')
    print(res)

if __name__ == '__main__':
    main()
