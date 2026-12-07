# Methodology and known limits

## Engagement prediction

The saved estimator predicts `log10(likes / views)` from the 2017–2018 India trending dataset. The training script makes a time-ordered holdout, but channel median engagement and channel video count are calculated over the whole training partition and then used for its own rows. Those training features can include the row's target and later videos from its channel, potentially inflating training and cross-validation estimates. Test partition channel features use training statistics only. The artifact was not changed during UI restructuring.

## Account observations

Current public data is described directly: counts in the fetched sample, age of its latest upload, and median gaps between sampled upload dates. Small samples are explicitly called insufficient. These are exploratory descriptions, not validated health measurements. No composite score or historical growth claim is generated.

Unavailable subscriber counts, disabled video statistics, and absent fields stay missing; actual zero counts stay zero. The API cannot provide watch time, impressions, or audience demographics for arbitrary public channels.

## Policy and retention

Non-authorized YouTube API data must be refreshed or deleted within the applicable 30-day window. Derived metrics and extended statistical-data storage require applicable policy approval. Raw snapshots are git-ignored. Refresh or remove them on time, and do not persist derived summaries without confirming the current policy and permissions.
