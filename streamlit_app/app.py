# streamlit_app/app.py
# Entry point — the dashboard WITHOUT authentication.
# Run with: streamlit run streamlit_app/app.py
#
# All UI lives in dashboard.render() (Task 1.13); app_auth.py is the
# auth-gated entry point that calls the same render().

import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dashboard import render

render()
