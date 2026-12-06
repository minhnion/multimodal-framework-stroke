Archived 2026-12-06. Results of the first phase-2 run that are superseded:
- Strokeformer = self-written FT-Transformer with a per-fold self-supervised stage (replaced by the
  official Strokeformer code and checkpoint in third_party/Strokeformer);
- every fusion model used ClinicalModernBERT (the fusion encoder is now BioClinical-ModernBERT,
  chosen on validation in Table 3);
- tables, figures and analyses of that run.
Kept for reference only; not part of the current report.

Added 2026-12-06 (later): checkpoint selection changed from lowest validation loss to highest
validation AUC for every neural model. Moved here, selected on validation loss:
- tabnet, ft_transformer, tabtransformer, text_* (the first run's tabular DL and text-only models);
- aborted_t2_valloss/: fold 0 of the official Strokeformer from the aborted first Table 2 run.
