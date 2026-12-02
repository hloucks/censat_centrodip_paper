# Data

Input data used in this study. Large files are not stored in this repository; each table below links to an
index file from the [HPRC Release 2 data tables](https://github.com/human-pangenomics/hprc_intermediate_assembly),
which lists the download location (S3 path) for every haplotype.

## HPRC Release 2 annotations

| Data | Description | Index file |
|---|---|---|
| CenSat annotations | Centromeric satellite annotation BED per haplotype | [censat_hprc_r2_v1.0.index.csv](https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/refs/heads/main/data_tables/annotation/censat/censat_hprc_r2_v1.0.index.csv) |
| Chromosome aliases | Contig-to-chromosome name mapping per haplotype | [chrom_alias_hprc_r2_v1.0.index.csv](https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/refs/heads/main/data_tables/annotation/chrom_assignment/chrom_alias_hprc_r2_v1.0.index.csv) |
| RepeatMasker | RepeatMasker annotation BED per haplotype | [repeat_masker_bed_hprc_r2_v1.0.index.csv](https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/refs/heads/main/data_tables/annotation/repeat_masker/repeat_masker_bed_hprc_r2_v1.0.index.csv) |
| ONT methylation | ONT CpG methylation (5mC) per haplotype | [ont_methylation_hprc_r2_v1.0.index.csv](https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/refs/heads/main/data_tables/annotation/methylation/ont_methylation_hprc_r2_v1.0.index.csv) |

## HPRC Release 2 assembly QC

| Data | Description | Index file |
|---|---|---|
| Flagger (HiFi) | HMM-Flagger assembly reliability calls from HiFi read alignments | [flagger_hifi_v0.1.csv](https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/refs/heads/main/data_tables/assembly_qc/flagger/flagger_hifi_v0.1.csv) |
| Flagger (ONT) | HMM-Flagger assembly reliability calls from ONT read alignments | [flagger_ont_v0.1.1.csv](https://raw.githubusercontent.com/human-pangenomics/hprc_intermediate_assembly/refs/heads/main/data_tables/assembly_qc/flagger/flagger_ont_v0.1.1.csv) |

Haplotypes with Flagger `Col` (collapsed) or `Err` (erroneous) calls overlapping an analyzed array were excluded
(see Methods).
