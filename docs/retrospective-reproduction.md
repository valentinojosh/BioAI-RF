# Rebuild the presentation and verify retrospective results

## Build the PDFs from the public source

The source snapshot supplies the editable text and finished vector figures. In a Python environment with ReportLab, Pillow, and pypdf, run the following from the source root.

~~~powershell
python scripts/build_manuscript_pdf.py
python scripts/build_manuscript_pdf.py --technical
python scripts/build_manuscript_pdf.py --supplement
~~~

The builder uses Times New Roman from the Windows font directory, or from the directory passed with --fonts. The PDFs embed system font subsets and vector artwork. Poppler’s pdfinfo and pdftoppm can inspect the metadata and render the pages.

## Rebuild plots and image diagnostics from retained evidence

The [Phase I verification guide](../results/phase_i/reproduce.md) gives the commands for checking retained prediction and diagnostic records. These records are separate from the public source snapshot.

With the original diagnostic tables available, run the publication figure generator in the scientific Python environment with Arial installed. Its --diagnostics option selects the directory with the retained tables for matched degradation and the ROC curve. The generator reads those records and the published aggregate tables without reapplying image transformations.

~~~powershell
python scripts/draw_publication_figures.py --diagnostics outputs/retrospective_review/diagnostic-run
~~~

To repeat the pixel diagnostics, obtain the official archives and the approved MedMNIST-C wheel. The default provider location is data/providers. Select a fresh result directory and pass the archive directory with --data if it differs from the configured path.

~~~powershell
python scripts/run_retrospective.py --data data --output outputs/retrospective_review/reproduction
python scripts/verify_retrospective.py --diagnostics outputs/retrospective_review/reproduction --archives data
~~~

The scripts verify archive hashes and the identity of the retained predictions and training records. The [retrospective plan](retrospective-diagnostic-plan.md) defines the analysis. The [diagnostic report](../results/phase_i/diagnostics/report.md) explains the findings.
