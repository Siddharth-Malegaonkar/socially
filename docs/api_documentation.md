# YouTube API integration

The app uses the YouTube Data API v3 through `google-api-python-client`. `YOUTUBE_API_KEY` is loaded from `.env` using python-dotenv and must never be logged, committed, or exposed in the UI.

`src/data_collection/youtube_api.py` resolves a public handle or channel ID, fetches the channel's uploads playlist, paginates playlist items, and batches video detail requests. The bounded collector defaults to 30 recent videos per channel and stores raw rows in separate `channels.csv` and `channel_videos.csv` files. It never modifies `INvideos.csv`.

The UI holds fetched data in Streamlit session state and caches the fetch function in process memory for one hour. Raw non-authorized API snapshots are temporary and must be refreshed or deleted within 30 days. No derived channel metrics are written to disk.

Before external release, review the current [YouTube API Services Developer Policies](https://developers.google.com/youtube/terms/developer-policies) and [derived metrics and storage policies](https://developers.google.com/youtube/terms/derived-metrics-policy), plus applicable API client terms and privacy policy requirements.
