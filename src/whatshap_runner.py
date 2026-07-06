import subprocess
import json
import tempfile
import os
import pysam
from typing import Dict, Optional, Tuple
import time

CONDA_ENV = "qtmbio"

def run_whatshap_phase(
    vcf_path: str,
    bam_path: str,
    ref_path: str,
    output_vcf: str,
    region: Optional[str] = None,
) -> Tuple[bool, float, str]:
    """Run WhatsHap phase via conda run.

    Args:
        vcf_path: Path to input VCF.
        bam_path: Path to sorted, indexed BAM.
        ref_path: Path to reference FASTA (required for indels).
        output_vcf: Path for phased output VCF.
        region: Optional region string (e.g., 'chr_synth:1-100000').

    Returns:
        Tuple of (success: bool, wall_clock_seconds: float, stderr: str).
    """
    cmd = [
        "conda", "run", "-n", CONDA_ENV, "--no-capture-output",
        "whatshap", "phase",
        "--output", output_vcf,
        "--reference", ref_path,
    ]
    if region:
        cmd += ["--region", region]
    cmd += [vcf_path, bam_path]

    t0 = time.perf_counter()
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    success = result.returncode == 0
    if not success:
        return False, elapsed, result.stderr
    return True, elapsed, result.stderr


import logging
logger = logging.getLogger(__name__)

def parse_whatshap_phased_vcf(phased_vcf: str) -> Dict[int, int]:
    """Extract H1 haplotype from WhatsHap-phased VCF.

    WhatsHap emits phased GT fields like '0|1' or '1|0'.
    Returns SNP-index -> H1 allele mapping using 0-based variant index.

    Args:
        phased_vcf: Path to WhatsHap output VCF.

    Returns:
        Dict mapping variant_index (0-based order) -> H1 allele integer.
    """
    haplotype: Dict[int, int] = {}
    phased_count = 0
    total_count = 0
    # vcf = pysam.VariantFile(phased_vcf)
    # for idx, rec in enumerate(vcf.fetch()):
    #     total_count += 1
    #     sample = list(rec.samples.values())[0]
    #     gt = sample['GT']
    #     if gt is None or None in gt:
    #         continue
    #     # Check for phased genotype (pipe notation)
    #     phased = sample.phased  # True if | was used by WhatsHap
    #     if not phased:
    #         # WhatsHap could not phase this site — skip or mark as missing
    #         continue
    #     haplotype[idx] = int(gt[0])
    #     phased_count += 1

    vcf = pysam.VariantFile(phased_vcf)
    
    # Do NOT use enumerate(), we must manually track the valid snp_idx
    snp_idx = 0 
    
    for rec in vcf.fetch():
        # 1. Exact same filter as data_ingestion.py to maintain index sync
        alts = [a for a in rec.alts if a and not a.startswith('<')]
        if not alts or len(alts) > 1:
            continue
            
        total_count += 1
        sample = list(rec.samples.values())[0]
        gt = sample['GT']
        
        # 2. Check for missing or unphased calls
        if gt is not None and None not in gt and sample.phased:
            haplotype[snp_idx] = int(gt[0])
            phased_count += 1
            
        # 3. Only increment snp_idx for variants that survived the filter
        snp_idx += 1
    vcf.close()
    logger.info("WhatsHap phased %d/%d variants", phased_count, total_count)
    if phased_count == 0:
        raise RuntimeError(
            "WhatsHap phased 0 variants. Read linkage is insufficient. "
            "Check variant spacing vs READ_LENGTH. See FIX F5."
        )
    return haplotype


def run_whatshap_stats(phased_vcf: str) -> Dict[str, float]:
    """Run whatshap stats on phased VCF to get block statistics."""
    cmd = [
        "conda", "run", "-n", CONDA_ENV, "--no-capture-output",
        "whatshap", "stats", "--tsv", "-", phased_vcf,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return {}
    # Parse TSV output
    lines = result.stdout.strip().split('\n')
    if len(lines) < 2:
        return {}
    headers = lines[0].split('\t')
    values = lines[1].split('\t')
    def _num(v):
        try: return float(v)
        except ValueError: return v
    return {h: _num(v) for h, v in zip(headers, values)}
    #return {h: float(v) if v.replace('.','',1).isdigit() else v for h, v in zip(headers, values)}
