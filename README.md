How to set up.

1. Install uv from the following link
https://docs.astral.sh/uv/getting-started/installation/

2. Set python version using the following command
`bash
uv python pin 3.12
`

3. Create Environment and install dependencies
`bash
uv sync
`

4. Run the dashboard
`bash
streamlit run dashboard.py
`