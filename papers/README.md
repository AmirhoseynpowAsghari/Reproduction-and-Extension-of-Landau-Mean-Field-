# papers/

## Provenance of the analysed article

The task statement refers to a PDF in this repository, but the repository contained only a
stub `README.md` at the starting commit (`ca47e1b`, one file). No PDF was present and the
file history contains no deleted PDF either (`git log --all --diff-filter=A` lists only
`README.md`).

The article was therefore located and read in full from the authors' preprint, which is the
same work as the journal article:

| item | value |
|---|---|
| Authors | D. Olascoaga-Rodríguez, F. Sastre, V. Romero-Rochín |
| Title | *Mean-field behavior of the finite size Ising model near its critical point* |
| Journal | Physica A: Statistical Mechanics and its Applications **697**, 131734 (2026) |
| DOI | 10.1016/j.physa.2026.131734 |
| Preprint | arXiv:2602.05212 (cond-mat.stat-mech), submitted 5 Feb 2026 |
| Publisher page | https://www.sciencedirect.com/science/article/pii/S037843712600470X |

The sandbox has no outbound access to `arxiv.org` (only GitHub, npm and PyPI are
reachable), so the binary PDF cannot be downloaded here. Instead:

* The article was read in full through the environment's web-reading tool, which *could*
  reach arXiv, and every number quoted from it was transcribed into
  `../results/tables/paper_reference_values.csv` (Table II) and
  `../results/tables/paper_reference_fits.csv` (values quoted in the text and figure
  captions). References in `paper_analysis.md` are given as
  *section / equation / figure / table* numbers, which are identical in the journal
  version, rather than as PDF page numbers, because the pagination of the journal typeset
  version was not accessible from here. No page-level claim is made that the transcript of
  the PDF could not support.
* `fetch_paper.sh` re-downloads the PDF into this directory on a machine with internet
  access: `bash papers/fetch_paper.sh`. Nothing else in the project depends on the PDF.

The numbers quoted in `paper_analysis.md` (e.g. Table II: $T_c^L$ and $a_0(L)$, $b(L)$,
$b'(L)$ for $L=10\ldots50$) were read directly from that transcript and are reproduced in
`results/tables/paper_reference_values.csv`.
