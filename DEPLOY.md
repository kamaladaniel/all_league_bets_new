# Deploy Football Stats Chrome (Streamlit)

## Local test
```bash
cd football_stats_chrome
pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0
```
Open the Network URL on your phone (same Wi-Fi).

## Streamlit Community Cloud
1. Create a new GitHub repo and upload **all files inside** `football_stats_chrome`.
2. Go to https://share.streamlit.io → New app
3. Main file path: `app.py`
4. Secrets (Advanced settings):
```toml
SSTATS_API_KEY = "t5w5uj33gxo0dgcx"
```
5. Deploy. Open the public URL on your phone.

## Important
- There are **724 leagues**. On free hosting only select a few leagues at a time.
- Keep "Only leagues with fixtures on this date" ON.
- Free apps sleep when idle and can be CPU-throttled if you select too many leagues.
