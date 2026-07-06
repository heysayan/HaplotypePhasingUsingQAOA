"""Data Ingestion Module.

Parses BAM and VCF files using pysam to extract overlapping variant fragments
and construct a sparse Fragment Matrix F.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pysam
except ImportError:
    pysam = None  # Allow import without pysam for testing

logger = logging.getLogger(__name__)


ALLELE_MISSING   = -1   # Fragment does not span this position (gap in read coverage)
ALLELE_SPAN_DEL  = -2   # Fragment carries a spanning deletion over this coordinate (*)

@dataclass
class VariantPosition:
    """A single variant position supporting SNPs and indels."""

    chrom: str
    pos: int  # 0-based genomic position
    ref: str
    alts: List[str]

    @property
    def num_alleles(self) -> int:
        """Total allele count including REF."""
        return 1 + len(self.alts)

    def allele_index(self, seq: str) -> int:
        """Map a sequence string to its integer index.
        Returns 0 for REF, 1 for ALT1, 2 for ALT2, etc., or -1 if unrecognized.
        """
        if seq == self.ref:
            return 0
        for i, alt in enumerate(self.alts):
            if seq == alt:
                return i + 1
        return ALLELE_MISSING

SNPPosition = VariantPosition


@dataclass
class Fragment:
    """A read fragment covering one or more variant positions.

    Attributes:
        name: Read name from BAM.
        alleles: Dict mapping SNP index -> allele (0=ref, 1=alt1, ...).
        qualities: Dict mapping SNP index -> Phred quality score.
    """

    name: str
    alleles: Dict[int, int] = field(default_factory=dict)
    qualities: Dict[int, float] = field(default_factory=dict)

    @property
    def snp_indices(self) -> List[int]:
        return sorted(self.alleles.keys())


class DataIngestion:
    """Handles parsing of VCF and BAM files to build a Fragment Matrix."""

    def __init__(self) -> None:
        self.snps: List[VariantPosition] = []
        self.fragments: List[Fragment] = []
        self._snp_lookup: Dict[Tuple[str, int], int] = {}

    def load_vcf(self, vcf_path: str, region: Optional[str] = None) -> List[VariantPosition]:
        """Load variant positions from a VCF file."""
        if pysam is None:
            raise ImportError("pysam is required for VCF/BAM parsing")

        self.snps = []
        self._snp_lookup = {}

        vcf = pysam.VariantFile(vcf_path)
        records = vcf.fetch(region=region) if region else vcf.fetch()
        for rec in records:
            if not rec.alts:
                continue
            # Filter out monomorphic or symbolic alleles (<DEL>, <INS>, etc.)
            alts = [a for a in rec.alts if a and not a.startswith('<')]
            if not alts or len(alts) > 1: # Only bi-allelic variant sites
                continue
            variant = VariantPosition(
                chrom=rec.chrom,
                pos=rec.start,  # 0-based position
                ref=rec.ref,
                alts=alts,
            )
            idx = len(self.snps)
            self.snps.append(variant)
            self._snp_lookup[(rec.chrom, rec.start)] = idx

        vcf.close()
        logger.info("Loaded %d variants from VCF", len(self.snps))
        return self.snps

    def _extract_deletion(self, pread, variant: VariantPosition) -> Optional[str]:
        # pread.indel is the length of the indel (<0 for deletion)
        # we need to reconstruct the deleted seq: it is the ref sequence at pos...pos-pread.indel
        # Wait, pread doesn't contain the ref sequence. We can just take it from variant.ref.
        # But wait, variant.ref already has the deletion included?
        # A VCF deletion REF is 'ATCG', ALT is 'A'. So the deleted part is 'TCG'.
        # We can just return variant.ref if the length matches.
        del_len = -pread.indel
        # Let's find an alt that matches this deletion length? No, the allele_index needs the exact string.
        # The exact string in VCF for a deletion of length L is a REF of length L+1, ALT of length 1.
        # If pread.indel == -(len(variant.ref) - 1), then it matches.
        # So we can just return variant.ref to match the allele_index of REF? Wait, no!
        # If the read HAS the deletion, it matches the ALT allele!
        # So we should return the ALT allele string! 
        # But wait, what if there are multiple ALTs? We can find the ALT that corresponds to this deletion length.
        # Or even better, we can just say "if pread.indel < 0, let's find the ALT with length len(REF) + pread.indel".
        # Let's construct what pysam expects.
        for alt in variant.alts:
            if len(variant.ref) - len(alt) == del_len:
                return alt
        return None

    def _extract_insertion(self, pread, variant: VariantPosition) -> Optional[str]:
        # pread.indel > 0.
        # The read has inserted bases.
        # In pysam pileup, pread.alignment.query_sequence contains the inserted bases right after pread.query_position
        ins_len = pread.indel
        pos = pread.query_position
        if pos is not None and pos + 1 + ins_len <= len(pread.alignment.query_sequence):
            # The anchor base
            anchor = pread.alignment.query_sequence[pos]
            ins_seq = pread.alignment.query_sequence[pos + 1 : pos + 1 + ins_len]
            # VCF ALT is anchor + ins_seq
            return anchor + ins_seq
        return None

    def load_bam(self, bam_path: str, region: Optional[str] = None,
                 min_mapq: int = 20, min_baseq: int = 13,
                 skip_supplementary: bool = True,
                 skip_secondary: bool = True) -> List[Fragment]:
        if pysam is None:
            raise ImportError("pysam is required for VCF/BAM parsing")

        if not self.snps:
            raise ValueError("Load VCF before BAM to establish SNP positions")

        self.fragments = []
        fragments_by_name = {}

        samfile = pysam.AlignmentFile(bam_path, "rb")

        # Function to get or create fragment
        def get_frag(qname):
            if qname not in fragments_by_name:
                fragments_by_name[qname] = Fragment(name=qname)
            return fragments_by_name[qname]

        # Use pileup for everything to be consistent and handle indels/span-dels easily
        # Wait, pileup can be slow if we do it for the whole BAM.
        # We can just iterate over the variants!

        # for var_idx, variant in enumerate(self.snps):
        #     # We only need to pileup exactly at variant.pos
        #     for pileup_col in samfile.pileup(variant.chrom, variant.pos, variant.pos+1, truncate=True,
        #                                      min_mapping_quality=min_mapq, min_base_quality=0): # handle baseq manually
        #         if pileup_col.reference_pos != variant.pos:
        #             continue
                
        # Group SNPs by chromosome for efficient single-pass pileup
        chrom_snps = {}
        for var_idx, variant in enumerate(self.snps):
            chrom_snps.setdefault(variant.chrom, []).append((var_idx, variant))

        for chrom, snp_list in chrom_snps.items():
            # 1. Break the chromosome into chunks if SNPs are far apart
            MAX_GAP = 5000   # > D_BAR so adjacent grid SNPs share one pileup pass  # Jump the engine if gap is larger than 1kb
            chunks = []
            current_chunk = [snp_list[0]]

            for i in range(1, len(snp_list)):
                prev_pos = snp_list[i-1][1].pos
                curr_pos = snp_list[i][1].pos
                
                if curr_pos - prev_pos > MAX_GAP:
                    chunks.append(current_chunk)
                    current_chunk = [snp_list[i]]
                else:
                    current_chunk.append(snp_list[i])
            chunks.append(current_chunk)

            # 2. Run pileup ONLY on the dense chunks, skipping massive empty spaces
            for chunk in chunks:
                start_pos = chunk[0][1].pos
                end_pos = chunk[-1][1].pos + 1
                
                pos_to_var = {variant.pos: (var_idx, variant) for var_idx, variant in chunk}

                for pileup_col in samfile.pileup(chrom, start_pos, end_pos, truncate=True,
                                                 min_mapping_quality=min_mapq, min_base_quality=0):
                    
                    if pileup_col.reference_pos not in pos_to_var:
                        continue

                    var_idx, variant = pos_to_var[pileup_col.reference_pos]
                    for pread in pileup_col.pileups:
                        read = pread.alignment
                        if read.is_unmapped or read.is_duplicate:
                            continue
                        if skip_supplementary and read.is_supplementary:
                            continue
                        if skip_secondary and read.is_secondary:
                            continue

                        frag = get_frag(read.query_name)
                        
                        if pread.is_del and pread.query_position is None:
                            # Spanning deletion
                            frag.alleles[var_idx] = ALLELE_SPAN_DEL
                            frag.qualities[var_idx] = 30.0
                        elif pread.indel<0:
                            # Deletion at this position (starting here)
                            del_seq = self._extract_deletion(pread, variant)
                            allele_idx = variant.allele_index(del_seq) if del_seq else ALLELE_MISSING
                            if allele_idx != ALLELE_MISSING:
                                frag.alleles[var_idx] = allele_idx
                                frag.qualities[var_idx] = 30.0 # Assign default for indel
                        elif pread.indel > 0:
                            # Insertion
                            ins_seq = self._extract_insertion(pread, variant)
                            allele_idx = variant.allele_index(ins_seq) if ins_seq else ALLELE_MISSING
                            if allele_idx != ALLELE_MISSING:
                                frag.alleles[var_idx] = allele_idx
                                frag.qualities[var_idx] = 30.0
                        # else:
                        #     # Regular base
                        #     base = read.query_sequence[pread.query_position]
                        #     base_qual = read.query_qualities[pread.query_position] if read.query_qualities is not None else 30
                        #     if base_qual >= min_baseq:
                        #         allele_idx = variant.allele_index(base)
                        #         if allele_idx != ALLELE_MISSING:
                        #             frag.alleles[var_idx] = allele_idx
                        #             frag.qualities[var_idx] = float(base_qual)
                        else:
                            # Regular base (no indel on this read at this locus)
                            base = read.query_sequence[pread.query_position]
                            base_qual = read.query_qualities[pread.query_position] if read.query_qualities is not None else 30
                            if base_qual >= min_baseq:
                                is_indel_site = len(variant.ref) > 1 or any(len(a) > 1 for a in variant.alts)
                                if is_indel_site:
                                    # A read with NO indel here carries the REF allele.
                                    allele_idx = 0 if base == variant.ref[0] else ALLELE_MISSING
                                else:
                                    allele_idx = variant.allele_index(base)
                                if allele_idx != ALLELE_MISSING:
                                    frag.alleles[var_idx] = allele_idx
                                    frag.qualities[var_idx] = float(base_qual)
        samfile.close()
                                
        self.fragments = [f for f in fragments_by_name.values() if len(f.alleles) > 0]
        logger.info("Extracted %d fragments from BAM", len(self.fragments))
        return self.fragments

    def build_fragment_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        n_frags = len(self.fragments)
        n_snps = len(self.snps)

        allele_matrix = np.full((n_frags, n_snps), ALLELE_MISSING, dtype=np.int8)
        quality_matrix = np.zeros((n_frags, n_snps), dtype=np.float64)

        for i, frag in enumerate(self.fragments):
            for snp_idx, allele in frag.alleles.items():
                allele_matrix[i, snp_idx] = allele
                quality_matrix[i, snp_idx] = frag.qualities.get(snp_idx, 30.0)

        return allele_matrix, quality_matrix

    def load_from_fragments(self, fragments: List[Fragment],
                            snps: List[VariantPosition]) -> None:
        self.fragments = fragments
        self.snps = snps
        self._snp_lookup = {
            (s.chrom, s.pos): i for i, s in enumerate(snps)
        }
