# A Leakage-Aware Temporal Evaluation of Engagement Prediction in a Creator Intelligence Prototype

**Article**

**Siddharth [AUTHOR SURNAME]***

1. [Department, Institution, City, Country; author email]

\* Correspondence: [corresponding author email]

## Abstract

Creators often want to estimate how a planned video may perform before publication, but historical models can rely on statistics that are only observed after a video is published. This study audits and evaluates the engagement-prediction component of Socially, a creator-intelligence prototype. We use the India subset of the Trending YouTube Video Statistics dataset and retain one first-trending observation for each video. The outcome is likes divided by views at that observation, modeled on a base-10 logarithmic scale. Five predictors are retained: publication hour, weekday, month, and two same-channel history summaries built from earlier videos whose outcomes satisfy a conservative two-calendar-day availability buffer. We compare a median baseline, Ridge regression, Random Forest, and XGBoost using timestamp-grouped chronological development, validation, and test periods, with five expanding-window folds in the development period. Random Forest is selected on validation and achieves a final-test R² of 0.580 and RMSE of 0.438 log10 units across 3,265 later videos. Its test performance is weaker for unseen channels than for channels represented during fitting. These results demonstrate a temporal evaluation for this historical, trending-selected population; they do not establish performance for ordinary uploads, current YouTube content, or other platforms. The broader Socially application is a prototype, and its recommendation, forecasting, and generative modules are not evaluated here.

**Keywords:** YouTube; engagement prediction; information leakage; temporal validation; random forest; creator analytics; machine learning

## 1. Introduction

Social platforms provide creators with a large volume of content and performance information, while the practical task of planning a future upload remains difficult. A creator may need to interpret past activity, choose a topic, decide when to publish, and prepare a title or description. A unified creator-intelligence application can place descriptive analytics, prediction, content discovery, and creative assistance in one workflow. However, combining modules in an application does not by itself demonstrate that their outputs are accurate or useful. Each analytical component requires a clearly defined target, available inputs, and an evaluation matched to its intended use.

This work examines the engagement-prediction module of Socially. The project documentation describes Socially as a Python and Streamlit prototype intended to support YouTube and Instagram creators through account observations, engagement prediction, content recommendations, trend forecasting, and AI-assisted content generation. At the implementation stage documented for this study, the broader product is approximately 40% complete: public YouTube channel lookup and descriptive views are implemented, while recommendation, forecasting, and generative features remain planned or unvalidated. The present paper therefore reports an empirical evaluation of the engagement component and treats the broader application as prototype context.

A key methodological issue is whether a feature could have been known at the intended prediction time. Video views, likes, comments, and aggregates computed from future or whole-dataset observations are not valid inputs for a genuine pre-publication estimate. Repeated daily observations of the same video can also place substantially overlapping records in both training and test sets. Random partitions do not reproduce deployment to a later period and can conceal leakage caused by feature construction. A chronological split addresses ordering, but it must be accompanied by safeguards for feature availability and for whether training labels would have been observed before the evaluation period.

Prior work has studied machine-learning approaches to YouTube video popularity, although prediction targets, horizons, input fields, and datasets differ across studies [2]. Random Forest and gradient-boosted tree methods are established estimators rather than novel contributions of this work [3,4]. The present study makes a narrower contribution: it documents the leakage risks in a creator-facing engagement prediction task, constructs buffered same-channel history features, and evaluates several regressors using chronological partitions and label-availability cutoffs.

The research questions are:

1. How well do publication-time attributes and buffered prior channel history estimate the observed likes-to-views ratio among videos in the historical India trending dataset?
2. Which of the compared regression estimators has the lowest error on a later chronological test period?
3. How does the selected estimator perform for channels seen during final fitting compared with unseen channels?

The outcome is measured when a video first appears in the dataset’s trending snapshots. It is not a fixed post-publication horizon, and the analyzed population excludes videos that never appeared in the trending list. Consequently, the study does not claim a validated predictor for all prospective YouTube videos.

## 2. Materials and Methods

### 2.1. Study design and data source

We conducted a retrospective supervised regression experiment using the India (`INvideos.csv`) subset of the Trending YouTube Video Statistics dataset distributed through Kaggle [1]. The dataset contains daily snapshots of videos selected for YouTube’s trending list and associated public metadata. The Kaggle data card identifies the dataset license as CC0 (public domain); authors should still verify the terms and provenance of the exact downloaded copy before redistributing files. The analyzed source CSV had 37,352 rows and 16 columns. Category identifiers were mapped with `IN_category_id.json`.

The variables in the raw video data include video and channel identifiers, trending date, title, category, publication time, tags, views, likes, dislikes, comment count, thumbnail URL, availability flags, and description. The experiment does not use most of these fields as predictors because they are unavailable before publication, reflect post-publication outcomes, or were not included in the validated prediction-time schema.

### 2.2. Cleaning and record definition

The project cleaner parsed `trending_date` using the source’s `%y.%d.%m` representation, parsed `publish_time` as UTC, converted status fields to Boolean values, filled missing descriptions with empty strings, normalized the literal `[none]` tag value, removed rows marked as broken or removed, removed exact duplicates, sorted snapshots by trending date, retained the first observed trending record for each `video_id`, and joined human-readable category names.

The cleaned table contained 16,306 records, one per unique video, across 1,421 channels. The source publication times ranged from 27 May 2017 to 13 June 2018. First-trending observation dates ranged from 14 November 2017 to 14 June 2018. The raw dataset had 561 missing descriptions; these were filled by the preprocessing routine. The cleaned table contained 69 missing category names, treated as `Unknown` for category summaries. Eleven source rows were flagged as removed or broken. Cleaning also removed exact duplicate rows and repeated daily observations for videos; these cleaning counts represent stages that can overlap and should not be summed as disjoint categories.

### 2.3. Outcome and feature availability

For video \(i\), the engagement ratio was defined as

\[
r_i = \frac{\mathrm{likes}_i}{\max(\mathrm{views}_i,1)}.
\]

The model target was

\[
z_i = \log_{10}\left(\max(r_i,10^{-6})\right).
\]

The floor of \(10^{-6}\) makes the transformed target finite when a ratio is zero. The ratio is measured at the first recorded trending observation. The cleaned dataset’s median likes-to-views ratio was 0.00825 (0.825%), the mean was 0.02171, and the range was 0 to 0.38192. No retained video had zero views.

The final feature set contained five variables. The source CSV does not include a stable channel ID in the feature-generation input, so `channel_title` is used as a proxy key for channel identity. This is a limitation: two distinct channels with the same display title could be merged, while a title change could split one channel into separate histories. The reported 1,421 channel count is therefore the count of distinct channel-title strings, not verified channel IDs.

| Feature | Definition | Intended availability |
|---|---|---|
| `publish_hour` | Hour of publication in UTC | At scheduling or publication |
| `publish_dayofweek` | UTC weekday, Monday = 0 | At scheduling or publication |
| `publish_month` | UTC calendar month | At scheduling or publication |
| `channel_median_eng` | Median likes-to-views ratio from eligible earlier videos by the same channel | Only when prior outcomes are available; otherwise missing |
| `channel_video_count` | Count of eligible earlier videos by the same channel | Only counts eligible prior observations; zero when none exist |

For a video published on UTC date \(d\), a same-channel history record was eligible only if it belonged to an earlier-published video and its trending observation date was no later than \(d-2\) calendar days. The current video was excluded from its own history features. Because the source records trending observations by date only and supplies neither exact collection time nor collection timezone, the two-day buffer is a conservative operational rule; it cannot prove the precise time at which each statistic became available. If a channel had no eligible history, the median feature remained missing and the count was set to zero.

Temporal history features were constructed on the complete first-trending table before partition fitting, then filtered for each row by the earlier-publication and observation-date rules above. Consequently, an earlier validation or test video can contribute to the history features of a later validation or test video if its target observation date clears that later row's two-day cutoff. This represents a rolling-availability prediction protocol: historical outcomes may update channel context once they are observable, while the supervised estimator remains fitted only on eligible training labels. This was implemented as a static, date-filtered simulation, not a production event replay; exact observation-time availability cannot be established from the dataset.

The earlier V1 feature set had 14 fields, including information that was unavailable before publication or could reflect later outcomes. V2 removed outcome-derived fields such as views, likes, and `days_to_trend`, status indicators such as `comments_disabled` and `ratings_disabled`, text/category fields without a validated prediction-time pipeline, and whole-dataset channel aggregates. The V2 model uses only the five features listed above. A median imputer and standard scaler are fitted within each training fold and are not fitted on validation or test observations.

### 2.4. Chronological partitions and model fitting

Data were sorted by publication timestamp. Unique timestamps were split into chronological development, validation, and final-test windows with nominal proportions of 60%, 20%, and 20%; records with an identical publication timestamp remained together. The validation window began at 5 March 2018 13:30:44 UTC and the final test began at 24 April 2018 10:29:33 UTC. Candidate partition sizes were 9,783 development videos, 3,258 validation videos, and 3,265 test videos. No video identifier or publication timestamp crossed a partition boundary.

Since a video’s target may be observed after its publication date, training rows also had to meet a label-availability cutoff relative to the upcoming evaluation window. Selection-stage fitting used 9,579 development records whose observation dates were on or before 3 March 2018. Final fitting used 12,881 development-plus-validation records whose observation dates were on or before 22 April 2018. These cutoffs apply the same two-day calendar buffer before each evaluation window.

Four estimators were compared:

- Median baseline: `DummyRegressor(strategy="median")`.
- Ridge regression: `alpha=1.0`.
- Random Forest regression: 300 trees, maximum depth 12, minimum leaf size 5, random seed 42, and one worker.
- XGBoost regression: 500 trees, maximum depth 6, learning rate 0.05, row subsample 0.8, column subsample 0.8, minimum child weight 5, random seed 42, and one worker.

Each estimator used a pipeline with median imputation and standard scaling. The learned estimator with the lowest validation RMSE on the log target was selected. Final test results were calculated after selection and were not used to choose the model. No final-test set was passed to XGBoost as an evaluation set. Five expanding-window time-series folds were also evaluated within the development window, respecting timestamp grouping and label-availability cutoffs.

### 2.5. Metrics and subgroup analysis

We report \(R^2\), root mean squared error (RMSE), and mean absolute error (MAE) on the log10 target. For scale interpretation, predictions and log targets were exponentiated to the likes-to-views ratio and the same metrics were calculated on that scale. Therefore, ratio-scale metrics are calculated against the floored target values \(\max(r_i,10^{-6})\), not the unfloored raw ratios when these equal zero. In the cleaned data, 393 of 16,306 observed ratios were zero because likes were zero; views were nonzero. Those zero ratios are represented as \(10^{-6}\) during ratio-scale scoring. Ratio-scale errors multiplied by 100 are reported in percentage points. Log-scale and ratio-scale metrics characterize different error behavior and should not be treated as interchangeable. The selected model’s final-test scores were also computed separately for channel-title keys with at least one video in the final fit and channel-title keys absent from final fit.

Permutation feature importance used the selected model on the final test data, negative RMSE scoring, ten repetitions, and random seed 42. It is a descriptive measure of performance degradation under feature permutation; it is not a causal effect.

## 3. Results

### 3.1. Validation performance

Random Forest achieved the lowest validation RMSE among the learned models (0.6225 log10 units), followed by XGBoost (0.6922) and Ridge regression (0.7153). It was therefore selected before final-test evaluation. Validation results for all estimators are shown in Table 1.

**Table 1. Chronological validation performance (n = 3,258).**

| Model | R² (log10 target) | RMSE (log10 target) | MAE (log10 target) | RMSE (ratio, percentage points) | MAE (ratio, percentage points) |
|---|---:|---:|---:|---:|---:|
| Median baseline | -0.0010 | 0.8251 | 0.5182 | 3.289 | 1.738 |
| Ridge | 0.2479 | 0.7153 | 0.4260 | 23.483 | 2.520 |
| Random Forest | 0.4303 | 0.6225 | 0.2827 | 1.513 | 0.743 |
| XGBoost | 0.2956 | 0.6922 | 0.3212 | 1.816 | 0.861 |

### 3.2. Final chronological test performance

On the final test set of 3,265 later videos, Random Forest achieved an R² of 0.5803 and an RMSE of 0.4385 log10 units. Its log-scale MAE was 0.2098. Its ratio-scale MAE was 0.00836, equivalent to 0.836 percentage points. XGBoost achieved a log RMSE of 0.4549; Ridge achieved 0.5392; and the median baseline achieved 0.6951. Complete final-test metrics are shown in Table 2.

**Table 2. Final chronological test performance (n = 3,265).**

| Model | R² (log10) | RMSE (log10) | MAE (log10) | R² (ratio) | RMSE (ratio, percentage points) | MAE (ratio, percentage points) |
|---|---:|---:|---:|---:|---:|---:|
| Median baseline | -0.0550 | 0.6951 | 0.4915 | -0.2939 | 3.583 | 2.018 |
| Ridge | 0.3653 | 0.5392 | 0.3362 | -8.3490 | 9.630 | 2.127 |
| Random Forest | 0.5803 | 0.4385 | 0.2098 | 0.7068 | 1.705 | 0.836 |
| XGBoost | 0.5482 | 0.4549 | 0.2353 | 0.6666 | 1.819 | 0.888 |

Ridge’s ratio-scale RMSE was 9.630 percentage points despite moderate log-scale error. Exponentiating log predictions creates asymmetric ratio errors and makes RMSE sensitive to a small number of large misses. Both scales are therefore reported.

### 3.3. Expanding-window cross-validation and channel subgroups

Mean five-fold expanding-window RMSE (log10 target) was 0.8422 (standard deviation 0.0385) for the median baseline, 0.7366 (0.0583) for Ridge, 0.5025 (0.0436) for Random Forest, and 0.5379 (0.0461) for XGBoost.

For the selected Random Forest, the seen-channel subset included 2,839 test videos and had log RMSE 0.4275 and ratio MAE 0.758 percentage points. The unseen-channel subset included 426 videos and had log RMSE 0.5056 and ratio MAE 1.351 percentage points. Performance was weaker for channels absent from the final fitting set.

### 3.4. Permutation importance

The largest mean increase in log-target RMSE under permutation was for prior channel median engagement (0.4623098; standard deviation 0.0078344), followed by publication hour (0.0328102; 0.0128232) and prior channel video count (0.0211997; 0.0091530). Publication weekday and month had smaller estimated increases (0.0002471 ± 0.0011862 and 0.0000666 ± 0.0000558, respectively). The actual output is `outputs/metrics/research_v2_permutation_importance.csv`, with columns `feature`, `mean`, and `std`; the plotted version is `outputs/plots/research_v2/10_permutation_importance.png` and `.pdf`. These values describe this fitted model and test sample only; they do not imply that changing a publication hour will cause engagement to change.

## 4. Discussion

The results show that publication-time calendar features combined with buffered prior channel history can estimate the observed likes-to-views ratio within this historical trending-video population. The selected Random Forest outperformed the median baseline, Ridge regression, and XGBoost on the final test log RMSE. The chronological design and label cutoffs make this evaluation more closely aligned with prediction into a later period than a random split, while the feature audit removes fields that would not be appropriate for a pre-publication estimate.

The V2 scores are lower than the previously reported V1 Random Forest result (R² approximately 0.86 and RMSE approximately 0.25). That contrast is not a controlled comparison of model versions: V1 used an 80/20 random split and 14 features, including fields that may encode post-publication or target information, while V2 uses five restricted features, chronological partitions, and observation-time cutoffs. V1’s larger score should not be interpreted as evidence of superior prospective prediction. A rigorous paired comparison would require refitting both feature definitions on identical, leakage-controlled chronological partitions.

Prior channel median engagement had the largest permutation importance, indicating that historical channel-level behavior is strongly associated with this target in the sample. The lower unseen-channel performance is practically relevant because creators with little or no historical data are a cold-start case. Calendar features alone did not eliminate that gap. A future model intended for new creators should be evaluated explicitly on channels held out entirely during training, and should avoid relying on channel history when such information is unavailable.

The study differs from broader YouTube popularity-prediction work in its narrow target and data protocol. For example, Aljamea and Zeng forecast next-hour popularity using a different dataset and feature setting [2]. Scores from studies with different horizons, regions, selection mechanisms, or targets cannot be compared directly. The present target is engagement at first trending observation, not next-hour views, a fixed seven-day outcome, or overall popularity.

The channel-title proxy also weakens channel-level conclusions: the seen/unseen comparison is defined by title-string presence, not verified channel identifiers. In addition, the rolling-history calculation permits eligible earlier validation/test outcomes to inform later rows' channel features. This is appropriate only for the stated rolling-availability scenario; it would not represent a fixed-origin forecast in which test-period histories are frozen at test start. The results should therefore be read under the implemented rolling context update rule.

These findings should not be read as validation of the complete Socially platform. The project documentation describes an integrated creator workflow spanning descriptive analytics, engagement prediction, recommendation, forecasting, and content generation. At the time of this paper, only the engagement model has the leakage-aware evaluation reported here. The recommendation and trend-forecasting modules and the generative content feature remain planned or unvalidated; no claims about their accuracy, relevance, or usability are supported by this experiment. Account Health is descriptive and was not evaluated as a validated health score.

## 5. Conclusions

We audited and re-evaluated the engagement-prediction component of a creator-intelligence prototype using a prediction-time feature set and chronological evaluation. A Random Forest trained with publication-time attributes and buffered same-channel history achieved a final-test R² of 0.580 and log10 RMSE of 0.438 on 3,265 later videos from the India trending dataset. Its errors were larger for channels not represented during final model fitting. These findings support further investigation of temporally valid channel-history signals within this selected population. They do not establish reliable prediction for ordinary uploads, current YouTube content, other geographies, or creators without historical channel observations.

Further work should use a contemporary dataset containing trending and non-trending videos, exact timestamped measurements at a fixed outcome horizon, and covariates available at the intended decision time. Evaluation should include channel-held-out splits, uncertainty calibration, external validation, and a controlled V1/V2 comparison. Separate user and system studies are needed to assess the usefulness of Socially’s broader proposed workflow.

## 6. Limitations

The dataset is restricted to India-region videos that appeared in a historical trending list. Selection into that list means these observations are not representative of all published videos. Data are from 2017–2018, so changes in YouTube’s platform, audience behavior, and video formats may invalidate learned patterns. The outcome is recorded at a variable time—the first trending observation—rather than at a fixed period after publication. This limits interpretation as a true pre-publication estimate of a defined future horizon.

The source provides day-level trending dates without exact observation times or timezone metadata. The two-day feature buffer reduces the chance of using outcomes that were unavailable at publication but cannot prove exact availability. The channel-title proxy can merge or split real channels when titles collide or change. The final test includes only 426 unseen-title-key videos, so subgroup estimates are less stable than the overall score. Ratio-scale metrics floor 393 zero engagement ratios in the complete dataset to \(10^{-6}\). Permutation importance is sample- and model-dependent. No prediction intervals, calibration analysis, prospective trial, causal analysis, or contemporary external validation were performed.

The following ten V2 test functions in `tests/test_research_v2.py` were invoked directly and passed: `test_current_video_target_is_excluded_from_own_history`, `test_future_observation_target_changes_cannot_change_earlier_features`, `test_publication_precedes_target_observation_and_buffer_is_enforced`, `test_unseen_channel_has_explicit_missing_history`, `test_zero_views_target_is_finite`, `test_chronological_partitions_are_unique_and_ordered`, `test_duplicate_video_ids_are_rejected_before_feature_building`, `test_final_feature_schema_has_only_prediction_time_features`, `test_pipeline_imputer_is_fitted_on_training_data_only`, and `test_duplicate_ids_never_cross_chronological_partitions`. They were not run by the pytest runner: `pytest` was absent from the environment, and installation returned no candidates from the configured package index. The existing full pytest suite was not run. Separately, `compileall` passed for the app and changed model modules; the saved model loaded and returned a finite no-history prediction; and Streamlit `AppTest` rendered Overview, Engagement Prediction, Account Health, Content Recommendations, Trend Forecasting, and AI Content Studio with zero app exceptions each. These checks do not substitute for full pytest execution or external model validation.

## 7. Implementation Status

Socially is an approximately 40%-complete prototype according to the supplied project documentation. The tested system includes a Streamlit interface, public YouTube channel lookup and snapshot display, descriptive account observations, and the V2 engagement prediction page. The V2 model, configuration, metrics, and figures are included in the project artifacts. The current public channel-data workflow is distinct from the historical Kaggle model dataset.

The project’s intended account-health scoring, content recommendation, trend forecasting, AI content generation, Instagram integration, user authentication, and database-backed storage are not validated deliverables of this study. Some are planned modules or future architecture. A user-facing demonstration or placeholder page should not be described as an implemented, evaluated model. The broader product’s usability, accuracy, latency, security, and creator benefit have not been formally measured.

## 8. Supplementary Materials

The project artifact set contains the V2 training code, fitted pipelines, feature schema and training configuration, metrics in JSON/CSV format, five-fold CV results, permutation-importance output, and twelve figures in PNG and PDF formats. The generated PNG filenames are `01_dataset_reduction.png`, `02_category_distribution.png`, `03_target_distribution.png`, `04_chronological_splits.png`, `05_model_r2.png`, `06_model_rmse.png`, `07_model_mae.png`, `08_actual_vs_predicted.png`, `09_residual_distribution.png`, `10_permutation_importance.png`, `11_chronological_cv_performance.png`, and `12_v1_v2_contextual_comparison.png`. Matching vector PDFs with the same twelve stems are in `outputs/plots/research_v2/`. The importance CSV is `outputs/metrics/research_v2_permutation_importance.csv`; final/validation metrics are in `outputs/metrics/research_v2_results.json` and `.csv`; fold metrics are in `outputs/metrics/research_v2_cv_folds.csv`. Before submission, archive a versioned source-code snapshot and supporting files in a repository or recognized data repository and replace this paragraph with its persistent URL/DOI. The locally bundled derived analysis table and trained model have not yet been deposited in a persistent public archive.

## Author Contributions

Conceptualization, S.[SURNAME]; methodology, S.[SURNAME]; software, S.[SURNAME]; validation, S.[SURNAME]; formal analysis, S.[SURNAME]; data curation, S.[SURNAME]; writing—original draft preparation, S.[SURNAME]; writing—review and editing, S.[SURNAME]; visualization, S.[SURNAME]. The author has read and agreed to the published version of the manuscript. **Replace initials and confirm this statement accurately reflects every contributor before submission.**

## Funding

This research received no external funding. **Confirm this statement and the article processing charge funding information before submission.**

## Institutional Review Board Statement

Not applicable. This study analyzed an existing public dataset and did not recruit human participants or collect private account data.

## Informed Consent Statement

Not applicable.

## Data Availability Statement

The source dataset is available from the Kaggle “Trending YouTube Video Statistics” dataset (datasnaek/youtube-new) [1]. The project’s source code, derived experiment table, fitted model, configuration, and metrics are not yet assigned a persistent public archive DOI. Archive the versioned code and permissible supporting artifacts before submission and replace this statement with stable links. Confirm the license and redistribution terms for the exact source files before uploading copies.

## Acknowledgments

The author acknowledges the maintainers of the public Kaggle dataset. During preparation of this manuscript, OpenAI ChatGPT (GPT-6) was used to assist with drafting and editing text and organizing descriptions of project methods and results. The author reviewed and edited the generated material and takes responsibility for the manuscript. **Confirm the tool/model identification and disclosure wording against Preprints.org’s current policy before submission.**

## Conflicts of Interest

The author declares no conflicts of interest. **Confirm that this statement reflects all relevant financial and non-financial interests.**

## References

1. Mitchell, J. *Trending YouTube Video Statistics*. Kaggle dataset. Available online: https://www.kaggle.com/datasets/datasnaek/youtube-new (accessed 7 December 2026). The Kaggle data card reports CC0: Public Domain.
2. Aljamea, A.; Zeng, X.-J. Predicting the Popularity of YouTube Videos: A Data-Driven Approach. In *Advances in Computational Intelligence Systems*; Springer: Cham, Switzerland, 2024; pp. 625–639. https://doi.org/10.1007/978-3-031-47508-5_48.
3. Breiman, L. Random Forests. *Machine Learning* **2001**, *45*, 5–32. https://doi.org/10.1023/A:1010933404324.
4. Chen, T.; Guestrin, C. XGBoost: A Scalable Tree Boosting System. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*; 2016; pp. 785–794. https://doi.org/10.1145/2939672.2939785.

*Preprint, not peer reviewed.*
