import time
import csv
import click
from tqdm import tqdm

from demo_distances import read_sequences, calculate_pairwise_distances


@click.command()
@click.argument("fasta_file", type=click.Path(exists=True))
@click.argument("num_sequences", type=int)
@click.argument("output_file", type=click.Path())
@click.option("--quiet", is_flag=True, help="Disable progress bar.")
def save_distances(fasta_file: str, num_sequences: int, output_file: str, quiet: bool):
    """Compute upper-triangular Levenshtein distances on first N sequences and save in demo_distances format."""
    start = time.time()
    seqs = read_sequences(fasta_file, num_sequences)
    total = num_sequences * (num_sequences - 1) // 2
    dists = tqdm(
        calculate_pairwise_distances(seqs),
        total=total,
        disable=quiet,
        desc="Distances",
    )
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f, delimiter=" ")
        writer.writerow(dists)
    elapsed = time.time() - start
    print(f"Wrote {num_sequences}×{num_sequences} upper-triangular distances to {output_file} in {elapsed:.2f}s")


if __name__ == "__main__":
    save_distances()
