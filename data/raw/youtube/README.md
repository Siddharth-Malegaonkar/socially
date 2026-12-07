# YouTube research dataset

Research V2 uses the India (`INvideos.csv`) portion of the Kaggle dataset [Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new) and its `IN_category_id.json` category mapping.

The raw CSV is intentionally not committed because it is approximately 60 MB. Download the dataset from Kaggle and place these files in this directory:

- `INvideos.csv`
- `IN_category_id.json`

Then run `python -m src.models.research_v2 audit` or `python -m src.models.research_v2 train` from the project root. The Kaggle data card lists the dataset as CC0; verify the terms and attribution for the version you download before redistributing data.

API-derived channel snapshots are also excluded from Git. Do not commit `.env`, API credentials, or private account data.
