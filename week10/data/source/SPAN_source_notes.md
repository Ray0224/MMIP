# SPAN paper source and manual graphification notes

Paper: Cheng Wan et al., *Swift Parameter-free Attention Network for Efficient Super-Resolution*, CVPR Workshops, 2024, pp. 6246–6256.

Original source: https://openaccess.thecvf.com/content/CVPR2024W/NTIRE/papers/Wan_Swift_Parameter-free_Attention_Network_for_Efficient_Super-Resolution_CVPRW_2024_paper.pdf
Official implementation: https://github.com/hongyuanyu/SPAN

## Curated factual notes (paraphrased, not full paper)
- p.1: SISR efficient super-resolution; parameter-free attention; top-1 overall and runtime in NTIRE 2024 ESR.
- p.3: SPAN consists of six SPABs; each block uses three 3x3 convolutions, residual path, symmetric activation and elementwise multiplication. Multi-level features combine with concatenation and Pixel Shuffle generates the output.
- p.6 / Table 2: evaluated using Set5, Set14, BSD100, Urban100, Manga109. PSNR/SSIM and runtime/parameter count are reported; some results are x2 and x4.
- p.7 / Tables 3–4: removal of residual and attention modules provides ablation evidence.
- p.8: NTIRE competition configuration trained on DIV2K/LSDIR, uses NGswin as teacher, L1 and Adam.

**Data integrity:** The graph is hand-curated from the paper. Facts about the NTIRE competition training setup are specifically labelled as the challenge version, not all SPAN training configurations. The original PDF is linked rather than embedded. For rigorous source audit, download it into this folder.
