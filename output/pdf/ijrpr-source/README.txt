Q-ClassicalNN research manuscript
=================================

Edit manuscript.txt for text, headings, captions, and page breaks.
Edit TABLES in build_paper.py for table text and values.
The supplied figures can be replaced with updated PNG files of the same names.

To render the PDF with a Python environment containing ReportLab:
  python build_paper.py Q-ClassicalNN_IJRPR_Research_Paper.pdf

The paper uses Times New Roman when installed in the macOS supplemental fonts
directory and otherwise falls back to the standard PDF Times family. The
journal masthead is from the supplied reference. The header identifies the
document as a submission manuscript and contains no assigned issue or pages.

The result figures are included. To regenerate them from the Q-ClassicalNN
repository, run make_figures.py from that repository's root using the project's
Python environment. It reads the transfer metrics and learning history in
results/transfer_learning/.
