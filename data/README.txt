DATA ACCOMPANYING TALKING CELLS

Reference data: 540 episodes (18 qualification, 6 restraint-band,
12 staged-reference, 216 commons-sensitivity and 288 aid-sensitivity episodes).
Main language-model data: 18 episodes in the reached conditions.
Adaptation ablation: 24 separate commons episodes, not pooled with the main study.

File-to-condition correspondence:
llm_L0_verified.csv: solo survival.
llm_L1_verified.csv: commons.
llm_L2_verified.csv: coded aid.
llm_L1_ablation_verified.csv and llm_L1_ablation_groups.csv:
commons adaptation-pathway ablation.
In the arm column, none means no textual adaptation, W means working memory,
W+G adds an inherited note, and W+G+T additionally enables teaching.
The source identifiers are retained in data files for reproducibility.

The two export CSVs contain available secondary measurements.
Final collapsed area differs from its late-window average; late windows use
the executed duration. Empty conditional aid rates are not zero observations.
Technical errors produce null actions and are excluded from behavioural rates.
The code archive documents the full column definitions.

retrospective_paired_contrasts.csv contains descriptive adjacent-treatment
differences in final collapsed area, paired by environmental seed. Negative
differences favour the added pathway. There are three pairs per contrast;
bootstrap resampling does not add independent worlds. These are retrospective
comparisons, not confirmatory tests.

These processed summaries do not include the full event/model-response archives.
Historical convention, spurious communication-influence and shared-cache cases
in the article are separate from the present main experiment and ablation.
