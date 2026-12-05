Q-ClassicalNN survey paper source
================================

Open survey.tex with an IEEEtran-enabled LaTeX installation. Compile from
this directory with pdflatex or Tectonic. Include the figures directory
when uploading the source to a LaTeX editor.

figures/ contains every manuscript figure as a vector PDF and high-resolution
PNG. archived-figures/ contains the original Stage I plots. result-data/
contains the CSV and JSON snapshots used to prepare the figures and tables.

To refresh the figures from the full Q-ClassicalNN repository, use that
repository's Python environment and run the following from its root:

  PYTHONPATH=. python output/pdf/ieee-source/make_figures.py --project-root .

The sample prediction image is generated using the saved 55,000-image
checkpoint and the official MNIST test files already cached in the repository.

The CNN comparison was a separate diagnostic using the 1,000-image
reference test set and the saved eight-qubit angle checkpoint. The PyTorch
CNN used Conv2d(1, 8, 3, padding=1), a ReLU, MaxPool2d(2), Conv2d(8, 16, 3,
padding=1), a ReLU, MaxPool2d(2), flattening, and Linear(16*7*7, 10).
It used the first 200 official training examples per digit, seed 7, batch
size 32, five epochs, Adam at 0.001, and cross-entropy. A single CPU thread
timed seven passes over preloaded batches after an accuracy pass. The
median was 0.877236583 s for the angle simulator and 0.031094500 s for the
CNN. Accuracies were 34.3% and 86.9%, respectively. This diagnostic has no
saved confusion matrix and is reported only for its observed protocol.

The IBM workflow was checked with Qiskit statevector simulation. The paper
contains no physical-device result.

The author-supplied manuscript titled “Q-ClassicalNN: A Hybrid
Quantum-Classical Neural Network” is cited as an unpublished project
manuscript. Its four-qubit architecture and Table III timing anchor the
historical comparison. The filename does not establish publication status.
