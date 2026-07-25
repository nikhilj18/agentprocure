# streamlit_app/app_auth.py
# Run: streamlit run streamlit_app/app_auth.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import yaml
import bcrypt

st.set_page_config(
    page_title="AgentProcure",
    page_icon="🔧",
    layout="wide"
)

# ── Load credentials ──────────────────────────────────────
cfg_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'auth_config.yaml'
)
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)

# Never rely on the demo cookie key from the tracked YAML in a real
# deployment — allow an env override (see .env.example / auth_config.yaml).
cfg.setdefault('cookie', {})['key'] = (
    os.getenv('AUTH_COOKIE_KEY') or cfg.get('cookie', {}).get('key')
)

users = cfg['credentials']['usernames']

# ── Session state init ────────────────────────────────────
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username  = None
    st.session_state.role      = None
    st.session_state.name      = None

# ── LOGIN SCREEN ──────────────────────────────────────────
if not st.session_state.logged_in:
    st.markdown("## 🔧 AgentProcure")
    st.markdown("#### AI-Enabled Procurement Intelligence")
    st.divider()

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.markdown("### Sign In")
        uname = st.text_input("Username", placeholder="e.g. admin")
        passw = st.text_input("Password", type="password")

        if st.button("Sign In", type="primary", use_container_width=True):
            if uname in users:
                stored_hash = users[uname]['password'].encode()
                if bcrypt.checkpw(passw.encode(), stored_hash):
                    st.session_state.logged_in = True
                    st.session_state.username  = uname
                    st.session_state.role      = users[uname]['role']
                    st.session_state.name      = users[uname]['name']
                    st.rerun()
                else:
                    st.error("Incorrect password.")
            else:
                st.error("Username not found.")

        st.divider()
        st.markdown("**Demo accounts:**")
        st.markdown("- `admin` / `admin123` — Full access")
        st.markdown("- `buyer` / `buyer123` — View + Approve")
        st.markdown("- `viewer` / `viewer123` — Read only")

    st.stop()

# ── AUTHENTICATED — render the shared dashboard body ──────
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dashboard import render

# set_page_config was already called above, so configure=False here.
render(role=st.session_state.role, configure=False,
       auth_user=st.session_state.name)
