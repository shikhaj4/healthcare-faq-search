import subprocess
print("=== Healthcare FAQs Search System ===")
print("Launching Streamlit UI...")
subprocess.run(["streamlit", "run", "src/ui_app.py"])
