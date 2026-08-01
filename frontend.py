import streamlit as st
import requests

BACKEND_URL = "https://smart-hiring-platform-6zzi.onrender.com"

st.set_page_config(page_title="TalentAI - Smart Hiring Platform", layout="wide", page_icon="🤖")

st.title("🤖 TalentAI: Smart Hiring & Candidate Intelligence Platform")
st.markdown("Automated candidate ranking, AI-powered resume summaries, and RAG recruiter assistant using **Mistral AI**.")

# Sidebar setup
st.sidebar.header("🛠️ Admin Controls")
if st.sidebar.button("🔄 Sync/Index `data/` Folder Resumes"):
    try:
        res = requests.post(f"{BACKEND_URL}/index-resumes")
        if res.status_code == 200:
            st.sidebar.success(f"Indexed {res.json()['indexed_count']} resumes!")
        else:
            st.sidebar.error("Failed to index resumes.")
    except Exception as e:
        st.sidebar.error(f"Error connecting to backend: {e}")

# Fetch active candidates list
@st.cache_data(ttl=10)
def get_candidates():
    try:
        res = requests.get(f"{BACKEND_URL}/candidates")
        if res.status_code == 200:
            return res.json().get("candidates", [])
    except:
        return []
    return []

candidates_list = get_candidates()
st.sidebar.info(f"📁 **Total Candidates in Index:** {len(candidates_list)}")

# Tabs interface
tab1, tab2, tab3 = st.tabs(["🎯 Candidate Matching Engine", "📄 Resume Intelligence & Summaries", "💬 AI Recruiter Assistant"])

# TAB 1: MATCHING ENGINE
with tab1:
    st.header("Match & Rank Candidates")
    jd_input = st.text_area("Paste Job Description (JD) here:", height=180, placeholder="Requirements: Senior Python Developer with FastAPI, Docker, and ML experience...")
    top_k = st.slider("Number of top matches to display:", 1, 10, 5)

    if st.button("🚀 Match Candidates", type="primary"):
        if not jd_input.strip():
            st.warning("Please enter a Job Description.")
        else:
            with st.spinner("Analyzing vectors and computing match scores with Mistral Embeddings..."):
                payload = {"job_description": jd_input, "top_k": top_k}
                res = requests.post(f"{BACKEND_URL}/match-candidates", json=payload)
                
                if res.status_code == 200:
                    matches = res.json()["matches"]
                    if not matches:
                        st.info("No candidates found.")
                    for idx, match in enumerate(matches, 1):
                        score = match["match_score"]
                        color = "green" if score >= 70 else "orange" if score >= 40 else "red"
                        
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.subheader(f"#{idx} Candidate: `{match['candidate_id']}`")
                            st.write(match["snippet"])
                        with col2:
                            st.metric(label="Match Score", value=f"{score}%")
                        st.divider()
                else:
                    st.error("Failed to match candidates.")

# TAB 2: RESUME INTELLIGENCE
with tab2:
    st.header("AI Candidate Summary")
    if candidates_list:
        selected_candidate = st.selectbox("Select Candidate Resume:", candidates_list)
        if st.button("✨ Generate AI Summary"):
            with st.spinner("Summarizing resume with Mistral AI..."):
                res = requests.post(f"{BACKEND_URL}/candidate-summary", params={"candidate_id": selected_candidate})
                if res.status_code == 200:
                    st.markdown("### Executive Summary")
                    st.write(res.json()["summary"])
                else:
                    st.error("Error generating summary.")
    else:
        st.warning("No candidate resumes found. Add PDF resumes to the `data/` folder and click sync in the sidebar.")

# TAB 3: RAG RECRUITER ASSISTANT
with tab3:
    st.header("Chat with Recruiter Assistant")
    
    selected_chat_cand = st.selectbox("Focus on Specific Candidate (Optional):", ["All Candidates"] + candidates_list)
    user_query = st.text_input("Ask a question about candidates or hiring policies:")
    
    if st.button("Ask Assistant") and user_query:
        cand_id = None if selected_chat_cand == "All Candidates" else selected_chat_cand
        with st.spinner("Searching vectors and generating response..."):
            payload = {"question": user_query, "candidate_id": cand_id}
            res = requests.post(f"{BACKEND_URL}/chat", json=payload)
            if res.status_code == 200:
                st.markdown("### Assistant Answer:")
                st.write(res.json()["answer"])
            else:
                st.error("Error communicating with AI assistant.")