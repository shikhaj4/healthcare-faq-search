import streamlit as st, sys
from pathlib import Path

# Fix import paths
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.search import query as run_query
import subprocess, os

st.set_page_config(page_title="Healthcare FAQs Search System", layout="wide")
st.title("Healthcare FAQs — Intelligent Search System")

chunking_strategy = st.selectbox("Choose Chunking Strategy", ["sliding", "sentence", "paragraph"])
query_text = st.text_area("Enter your medical query:", height=120)

persist_dir = Path(f"./chroma_db/{chunking_strategy}")
if not persist_dir.exists() or not any(persist_dir.iterdir()):
    st.warning(f"No index for '{chunking_strategy}'. Building one...")
    subprocess.run([
        "python", "-m", "src.ingest",
        "--input", "data/raw/healthcare_magic.json",
        "--chunking", chunking_strategy
    ])

if st.button("Search"):
    with st.spinner("Processing query..."):
        result = run_query(query_text, chunking_strategy)

    st.markdown("### Top Reranked Passages")
    for i, r in enumerate(result["reranked"]):
       # st.markdown(f"**{i+1}. (score: {r['score']:.3f})**")
        st.write(r["text"])
        st.markdown("---")

    # st.markdown("### 💬 Generated Answer")
    # clean_answer = result["answer"].strip()
    # st.success(clean_answer)

