import random
import json
import pysam
import os
import argparse
from dataclasses import dataclass
from typing import List

CHROM = "chr_synth"
READ_LENGTH = 12_000                         # tech constant (PacBio HiFi / ONT)
SNPS_PER_READ = 8                            # MUST match derive_params(snps_per_read)
D_BAR = READ_LENGTH // SNPS_PER_READ         # 1500 bp uniform spacing
MIN_SPACING_BP = D_BAR // 2                  
COVERAGE = 8                                 
NUM_VARIANTS = 50
ERROR_RATE = 0.01
REF_LENGTH = 5 * READ_LENGTH                 # floor: G >= 5R  => banded, not clique
SEED = 10
BASES = ["A", "C", "G", "T"]

@dataclass
class VariantRecord:
    chrom: str
    pos: int            
    ref: str
    alts: List[str]     
    gt_h1: int          
    gt_h2: int          

def generate_random_sequence(length: int) -> str:
    return "".join(random.choices(BASES, k=length))

def generate_variants(num_variants: int, ref_seq: str) -> List[VariantRecord]:
    variants = []
    ref_len = len(ref_seq)
    
    # UNIFORM grid at D_BAR -> BP windows map to PREDICTABLE SNP counts.
    # max gap <= D_BAR*(1 + 2*jitter_frac) < overlap_bp (=2*D_BAR) => stitching always sees SNPs.
    spacing, jitter, offset = D_BAR, D_BAR // 10, READ_LENGTH
    raw = [offset + i * spacing + random.randint(-jitter, jitter) for i in range(num_variants)]
    positions = sorted({p for p in raw if 500 <= p < ref_len - 500})
    
    for pos_0based in positions:
        pos = pos_0based + 1
        ref_base = ref_seq[pos_0based]
        
        r = random.random()
        if r < 0.7:
            alt_base = random.choice([b for b in BASES if b != ref_base])
            alts = [alt_base]
            gts = [0, 1]
        #elif r < 0.9:
        else:
            if random.random() < 0.5:
                ins_seq = generate_random_sequence(random.randint(3, 7))
                alts = [ref_base + ins_seq]
            else:
                del_len = random.randint(2, 5)
                ref_del = ref_seq[pos_0based : pos_0based + del_len]
                ref_base = ref_del
                alts = [ref_del[0]]
            gts = [0, 1]
        # else:
        #     ins_seq1 = generate_random_sequence(random.randint(2, 4))
        #     ins_seq2 = generate_random_sequence(random.randint(2, 4))
        #     while ins_seq2 == ins_seq1:
        #         ins_seq2 = generate_random_sequence(random.randint(2, 4))
        #     alts = [ref_base + ins_seq1, ref_base + ins_seq2]
        #     gts = random.sample([1, 2], k=2)
            
        random.shuffle(gts)
        variants.append(VariantRecord(
            chrom=CHROM, pos=pos, ref=ref_base, alts=alts, gt_h1=gts[0], gt_h2=gts[1]
        ))
    return variants

def write_vcf(vcf_path: str, variants: List[VariantRecord], ref_len: int):
    with open(vcf_path, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write("##FILTER=<ID=PASS,Description=\"All filters passed\">\n")
        f.write("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n")
        f.write(f"##contig=<ID={CHROM},length={ref_len}>\n")
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n")
        for v in variants:
            alt_str = ",".join(v.alts)
            gt_str = f"{v.gt_h1}|{v.gt_h2}"
            f.write(f"{v.chrom}\t{v.pos}\t.\t{v.ref}\t{alt_str}\t60\tPASS\t.\tGT\t{gt_str}\n")

def simulate_reads_direct(bam_path: str, ref_seq: str, variants: List[VariantRecord], coverage: int, error_rate: float):
    chrom_len = len(ref_seq)
    header = pysam.AlignmentHeader.from_dict({
        'HD': {'VN': '1.6'},
        'SQ': [{'SN': CHROM, 'LN': chrom_len}],
        'RG': [{'ID': '1', 'SM': 'SAMPLE'}]
    })
    
    num_reads = (chrom_len * coverage) // READ_LENGTH
    
    with pysam.AlignmentFile(bam_path.replace(".bam", ".sam"), "w", header=header) as outf:
        for i in range(num_reads):
            start = random.randint(0, chrom_len - READ_LENGTH - 1)
            hap_idx = random.choice([1, 2])
            ref_pos = start
            read_seq = ""
            cigar = []
            read_len_so_far = 0
            
            overlapping = [v for v in variants if start <= v.pos - 1 < start + READ_LENGTH + 100]
            var_idx = 0
            
            while read_len_so_far < READ_LENGTH:
                if var_idx < len(overlapping) and ref_pos >= overlapping[var_idx].pos - 1:
                    if ref_pos > overlapping[var_idx].pos - 1:
                        var_idx += 1
                        continue
                    
                    v = overlapping[var_idx]
                    var_idx += 1
                    gt = v.gt_h1 if hap_idx == 1 else v.gt_h2
                    
                    if gt > 0:
                        alt_seq = v.alts[gt - 1]
                        ref_len = len(v.ref)
                        alt_len = len(alt_seq)
                        
                        if alt_len > ref_len: 
                            read_seq += alt_seq[0]; cigar.append((0, 1)); read_len_so_far += 1; ref_pos += 1
                            ins_len = min(alt_len - 1, READ_LENGTH - read_len_so_far)
                            if ins_len > 0:
                                read_seq += alt_seq[1:1+ins_len]; cigar.append((1, ins_len)); read_len_so_far += ins_len
                        elif ref_len > alt_len: 
                            read_seq += alt_seq[0]; cigar.append((0, 1)); read_len_so_far += 1; ref_pos += 1
                            if read_len_so_far < READ_LENGTH:
                                del_len = ref_len - 1; cigar.append((2, del_len)); ref_pos += del_len
                        else: 
                            read_seq += alt_seq; cigar.append((0, alt_len)); read_len_so_far += alt_len; ref_pos += ref_len
                    else: 
                        ref_len = len(v.ref)
                        if read_len_so_far + ref_len <= READ_LENGTH:
                            read_seq += v.ref; cigar.append((0, ref_len)); read_len_so_far += ref_len; ref_pos += ref_len
                        else:
                            rem = READ_LENGTH - read_len_so_far
                            read_seq += v.ref[:rem]; cigar.append((0, rem)); read_len_so_far += rem; ref_pos += rem
                else:
                    next_var_pos = overlapping[var_idx].pos - 1 if var_idx < len(overlapping) else start + READ_LENGTH + 100
                    dist = min(next_var_pos - ref_pos, READ_LENGTH - read_len_so_far, chrom_len - ref_pos)
                    if dist > 0:
                        read_seq += ref_seq[ref_pos:ref_pos+dist]; cigar.append((0, dist)); read_len_so_far += dist; ref_pos += dist
                    elif dist == 0 and read_len_so_far < READ_LENGTH:
                        rem = READ_LENGTH - read_len_so_far
                        read_seq += "N" * rem; cigar.append((4, rem)); read_len_so_far += rem

            read_seq_list = list(read_seq)
            qual_list = []
            for idx_base in range(len(read_seq_list)):
                if random.random() < error_rate:
                    read_seq_list[idx_base] = random.choice([b for b in BASES if b != read_seq_list[idx_base]])
                    qual_list.append(chr(33 + random.randint(15, 20)))
                else:
                    qual_list.append(chr(33 + random.randint(30, 40)))
            read_seq = "".join(read_seq_list)
            qual_str = "".join(qual_list)
            
            coal_cigar = []
            for op, clen in cigar:
                if coal_cigar and coal_cigar[-1][0] == op:
                    coal_cigar[-1] = (op, coal_cigar[-1][1] + clen)
                else:
                    coal_cigar.append((op, clen))
            
            a = pysam.AlignedSegment(header)
            a.query_name = f"read_{i}"
            a.query_sequence = read_seq
            a.flag = 0 
            a.reference_id = 0
            a.reference_start = start
            a.mapping_quality = 60
            a.cigar = coal_cigar
            a.query_qualities = pysam.qualitystring_to_array(qual_str)
            a.template_length = 0 
            a.tags = [("RG", "1")]
            outf.write(a)

def write_truth(truth_path: str, variants: List[VariantRecord]):
    truth = {"variants": [{"chrom": v.chrom, "pos": v.pos, "ref": v.ref, "alts": v.alts, "gt_h1": v.gt_h1, "gt_h2": v.gt_h2} for v in variants]}
    with open(truth_path, "w") as f:
        json.dump(truth, f, indent=2)

def run_generator(num_variants: int=NUM_VARIANTS, coverage: int=COVERAGE, error_rate: float=ERROR_RATE, seed: int=SEED, out_dir: str="benchmark_data"):
    random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    
    dynamic_ref_length = max(
        REF_LENGTH,                                  # >= 5R (banded)
        num_variants * D_BAR + 2 * READ_LENGTH       # grid span + reads at both ends
    )
    
    ref_seq = generate_random_sequence(dynamic_ref_length)
    ref_path = os.path.join(out_dir, "synthetic_ref.fa")
    with open(ref_path, "w") as f:
        f.write(f">{CHROM}\n{ref_seq}\n")
    pysam.faidx(ref_path)
    
    variants = generate_variants(num_variants, ref_seq)
    
    vcf_path = os.path.join(out_dir, "synthetic.vcf")
    write_vcf(vcf_path, variants, dynamic_ref_length)
    
    bam_path = os.path.join(out_dir, "synthetic.bam")
    sam_path = bam_path.replace(".bam", ".sam")
    simulate_reads_direct(bam_path, ref_seq, variants, coverage, error_rate)
    
    pysam.sort("-o", bam_path, sam_path)
    pysam.index(bam_path)
    os.remove(sam_path)
    
    truth_path = os.path.join(out_dir, "synthetic_truth.json")
    write_truth(truth_path, variants)
    
    return {
        "vcf": vcf_path,
        "bam": bam_path,
        "ref": ref_path,
        "truth": truth_path
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-variants", type=int, default=NUM_VARIANTS)
    parser.add_argument("--coverage", type=int, default=COVERAGE)
    parser.add_argument("--error-rate", type=float, default=ERROR_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", type=str, default="benchmark_data")
    args = parser.parse_args()
    
    run_generator(
        num_variants=args.num_variants,
        coverage=args.coverage,
        error_rate=args.error_rate,
        seed=args.seed,
        out_dir=args.out_dir
    )