"""
DNA Sequence Analysis and Mutation/Similarity Calculator
Group 13 - INF112 / MBG624 Python Term Project

Pipeline:
  1. Data input, validation and base statistics (Biopython, dict, pandas)
  2. Mutation and similarity calculation (Hamming distance, NumPy)
  3. Motif searching and set analysis (string searching, sets)
  4. Mutation severity classification

Usage:
  python dna_analysis.py                 -> runs with built-in demo data
  python dna_analysis.py --input         -> type the sequences by hand
  python dna_analysis.py data.csv        -> reads a CSV with columns: id, sequence
                                            (first row is used as the reference)
  python dna_analysis.py data.csv ref_id -> uses the row whose id == ref_id as reference
"""

import sys

import numpy as np
import pandas as pd
from Bio.Seq import Seq

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
VALID_BASES = "ATGC"

# Restriction enzyme recognition sites used as target motifs
MOTIFS = {
    "EcoRI": "GAATTC",
    "BamHI": "GGATCC",
    "HindIII": "AAGCTT",
}

# Severity thresholds based on the mutation percentage
SEVERITY_LEVELS = [
    (0.0, "Identical"),
    (2.0, "Low"),
    (10.0, "Moderate"),
    (float("inf"), "High"),
]


# ----------------------------------------------------------------------
# 1. Data input, validation and base statistics
# ----------------------------------------------------------------------
def clean_sequence(raw):
    """Upper-case the sequence, drop non-letters and mark invalid letters as N.

    Spaces, digits and punctuation are formatting noise and are removed.
    Any other letter becomes N, so that positions do not shift.
    Returns the cleaned sequence, the number of removed characters
    and the number of N positions.
    """
    seq = str(Seq(str(raw)).upper())  # Biopython Seq object
    cleaned = "".join(b if b in VALID_BASES else "N" for b in seq if b.isalpha())
    return cleaned, len(seq) - len(cleaned), cleaned.count("N")


def base_counts(seq):
    """Count A, T, G, C with a dictionary."""
    counts = {base: 0 for base in VALID_BASES}
    for base in seq:
        if base in counts:  # N is not counted
            counts[base] += 1
    return counts


def gc_percent(seq):
    """GC content as a percentage."""
    counts = base_counts(seq)
    total = sum(counts.values())  # only known bases
    if total == 0:
        return 0.0
    return (counts["G"] + counts["C"]) / total * 100


def build_dataframe(ids, raw_sequences):
    """Clean all sequences and collect statistics in a pandas DataFrame."""
    rows = []
    for seq_id, raw in zip(ids, raw_sequences):
        cleaned, removed, unknown = clean_sequence(raw)
        counts = base_counts(cleaned)
        rows.append(
            {
                "id": seq_id,
                "sequence": cleaned,
                "length": len(cleaned),
                "removed_chars": removed,
                "N": unknown,
                "A": counts["A"],
                "T": counts["T"],
                "G": counts["G"],
                "C": counts["C"],
                "GC_percent": round(gc_percent(cleaned), 2),
                "valid": sum(counts.values()) > 0,
            }
        )
    return pd.DataFrame(rows)


def read_input(csv_path=None):
    """Read sequences from a CSV file, or use demo data if no file is given."""
    if csv_path == "--input":  # type the sequences by hand
        ids = ["Reference"]
        seqs = [input("Reference sequence: ")]
        while True:
            raw = input(f"Sample_{len(ids)} sequence (empty line to finish): ")
            if not raw:
                return ids, seqs
            ids.append(f"Sample_{len(ids)}")
            seqs.append(raw)

    if csv_path:
        data = pd.read_csv(csv_path)
        data.columns = [c.strip().lower() for c in data.columns]
        if not {"id", "sequence"} <= set(data.columns):
            sys.exit("[ERROR] The CSV file must have the columns: id, sequence")
        data["sequence"] = data["sequence"].fillna("")  # empty cell is not "nan"
        if data["id"].duplicated().any():
            sys.exit("[ERROR] Sequence ids must be unique.")
        return data["id"].astype(str).tolist(), data["sequence"].astype(str).tolist()

    # Demo data (contains noisy characters on purpose)
    ids = ["Reference", "Sample_1", "Sample_2", "Sample_3", "Sample_4"]
    seqs = [
        "ATGGAATTCCGATCGGATCCTAGCTAAGCTTACGTAGCTA",
        "ATGGAATTCCGATCGGATCCTAGCTAAGCTTACGTAGCTA",  # identical
        "ATGGAATTCCGTTCGGATCCTAGCTAAGCTTACGTAGCTT",  # 2 mutations
        "ATGGAATACCGATCGGATCCTAGCTAAGCTAACGTAGCTA",  # 2 mutations (motifs broken)
        "ATGCAATACCGTTCGCATCCTACCTAAGCTAACGTTGCTA",  # many mutations
    ]
    # add noise to show the cleaning step
    seqs[2] = seqs[2][:20] + "N" + seqs[2][21:] + " 42"
    seqs[3] = seqs[3].lower() + "123"
    return ids, seqs


# ----------------------------------------------------------------------
# 2 & 4. Mutation and similarity calculation
# ----------------------------------------------------------------------
def hamming_distance_loop(ref, sample):
    """Position-by-position Hamming distance using a loop."""
    distance = 0
    for a, b in zip(ref, sample):
        if a != b and "N" not in (a, b):
            distance += 1
    return distance


def hamming_distance_numpy(ref, sample):
    """Same distance with NumPy arrays (also returns mismatch positions)."""
    ref_arr = np.array(list(ref))
    sample_arr = np.array(list(sample))
    known = (ref_arr != "N") & (sample_arr != "N")
    mismatches = np.where((ref_arr != sample_arr) & known)[0]
    return len(mismatches), mismatches


def similarity_percent(distance, length):
    """Similarity (%) = (1 - mutations / total length) * 100."""
    return (1 - distance / length) * 100


def classify_severity(mutation_percent):
    """Classify a sample according to its mutation percentage."""
    if mutation_percent == 0:
        return "Identical"
    for limit, label in SEVERITY_LEVELS[1:]:
        if mutation_percent <= limit:
            return label
    return "High"


def compare_to_reference(df, ref_id):
    """Compare every sample with the reference. Returns results and mutation positions."""
    ref_row = df[df["id"] == ref_id].iloc[0]
    ref_seq = ref_row["sequence"]

    results = []
    mutation_positions = {}  # sample id -> set of 1-based positions

    for _, row in df.iterrows():
        if row["id"] == ref_id:
            continue
        sample_seq = row["sequence"]

        # Hamming distance needs equal lengths
        if len(sample_seq) != len(ref_seq):
            print(
                f"[WARNING] {row['id']} skipped: length {len(sample_seq)} "
                f"differs from reference length {len(ref_seq)} (Hamming distance requires equal length)."
            )
            continue

        dist_loop = hamming_distance_loop(ref_seq, sample_seq)
        dist_np, positions = hamming_distance_numpy(ref_seq, sample_seq)
        assert dist_loop == dist_np  # both methods must agree

        compared = sum("N" not in (a, b) for a, b in zip(ref_seq, sample_seq))
        if compared == 0:
            print(f"[WARNING] {row['id']} skipped: no comparable positions.")
            continue
        mut_percent = dist_np / compared * 100
        results.append(
            {
                "id": row["id"],
                "mutations": dist_np,
                "mutation_percent": round(mut_percent, 2),
                "similarity_percent": round(similarity_percent(dist_np, compared), 2),
                "severity": classify_severity(mut_percent),
            }
        )
        mutation_positions[row["id"]] = set(int(p) + 1 for p in positions)

    return pd.DataFrame(results), mutation_positions


# ----------------------------------------------------------------------
# 3. Motif searching and set analysis
# ----------------------------------------------------------------------
def find_motif(seq, motif):
    """Return all (overlapping) 1-based start positions of a motif."""
    positions = []
    start = seq.find(motif)
    while start != -1:
        positions.append(start + 1)
        start = seq.find(motif, start + 1)
    return positions


def motif_table(df):
    """Search all motifs in all sequences. Returns a DataFrame and a dict of sets."""
    rows = []
    motif_sets = {}  # sample id -> set of motif names found
    for _, row in df.iterrows():
        found = set()
        for name, motif in MOTIFS.items():
            positions = find_motif(row["sequence"], motif)
            if positions:
                found.add(name)
            rows.append(
                {
                    "id": row["id"],
                    "motif": name,
                    "site": motif,
                    "count": len(positions),
                    "positions": positions,
                }
            )
        motif_sets[row["id"]] = found
    return pd.DataFrame(rows), motif_sets


def common_and_unique(sets_dict):
    """Common elements of all sets and unique elements of each set."""
    if not sets_dict:
        return set(), {}
    all_sets = list(sets_dict.values())
    common = set.intersection(*all_sets)
    unique = {}
    for key, s in sets_dict.items():
        others = set()
        for other_key, other_set in sets_dict.items():
            if other_key != key:
                others |= other_set
        unique[key] = s - others
    return common, unique


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    ids, raw_seqs = read_input(csv_path)
    ref_id = sys.argv[2] if len(sys.argv) > 2 else ids[0]

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)

    # Step 1
    df = build_dataframe(ids, raw_seqs)
    print("\n=== 1. Sequence statistics ===")
    print(df.drop(columns=["sequence"]).to_string(index=False))

    df = df[df["valid"]].reset_index(drop=True)

    if ref_id not in df["id"].values:
        sys.exit(f"[ERROR] Reference '{ref_id}' not found or has no valid bases.")

    # Steps 2 and 4
    results, mutation_positions = compare_to_reference(df, ref_id)
    print(f"\n=== 2. Mutation and similarity results (reference: {ref_id}) ===")
    if results.empty:
        print("No sample could be compared with the reference.")
    else:
        # Sorting: most similar sample first
        results = results.sort_values("similarity_percent", ascending=False)
        print(results.to_string(index=False))
        print(f"Average number of mutations: {results['mutations'].mean():.2f}")

    # Step 3: motifs
    motifs_df, motif_sets = motif_table(df)
    print("\n=== 3a. Motif search ===")
    print(motifs_df.to_string(index=False))

    # Set analysis: mutation positions
    mutated = {sid: pos for sid, pos in mutation_positions.items() if pos}
    common_mut, unique_mut = common_and_unique(mutated)
    print("\n=== 3b. Set analysis: mutation positions ===")
    print("Common to all mutated samples:", sorted(common_mut))
    for sid, pos in unique_mut.items():
        print(f"Unique to {sid}:", sorted(pos))

    # Set analysis: motifs
    common_motifs, unique_motifs = common_and_unique(motif_sets)
    print("\n=== 3c. Set analysis: motifs ===")
    print("Motifs shared by all sequences:", sorted(common_motifs))
    for sid, m in unique_motifs.items():
        print(f"Motifs unique to {sid}:", sorted(m))

    # Save outputs
    df.drop(columns=["valid"]).to_csv("sequence_statistics.csv", index=False)
    results.to_csv("mutation_results.csv", index=False)
    motifs_df.to_csv("motif_results.csv", index=False)
    print("\nResults saved: sequence_statistics.csv, mutation_results.csv, motif_results.csv")


if __name__ == "__main__":
    main()
