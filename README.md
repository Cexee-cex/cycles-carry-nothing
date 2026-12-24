# Cycles Carry Nothing: What Hodge Laplacians Can and Cannot Do for a Failing Supply Network

**Author:** Cexee · December 2026

## Abstract
Harmonic cycles of a network, the kernel of its 1-Hodge Laplacian, deliver nothing to any node in the standard linear flow model. The Laplacian does give the minimum-energy flow, which a simple feedback law reaches exponentially fast and tracks under contagion-driven demand up to an explicit lag. We prove a finite-horizon bound on the spectral gap under random link loss, show that no almost-sure version exists, and show that the first Betti number does not guarantee resilience. In simulations with 40% of links removed, a Laplacian-based router stayed within a few percent of a shortest-path router in unmet demand, far from a proposed 34% gain. Its clear advantage was a lower peak link load when capacity is unlimited. Real-world behaviour is untested.

## Files
- `paper.pdf`, `paper.tex`, `make_figures.py`, `cexee_style.sty`

## Reproduce
```bash
pip install numpy scipy matplotlib
python make_figures.py
xelatex paper.tex
```

## AI-Assistance Disclosure
Claude Sonnet 5.6 and Google Gemini assisted with framing, line-by-line proof verification, simulation code, and LaTeX typesetting. Final review by Cexee.
