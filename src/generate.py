from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"
_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def generate(context: str, query: str):
    prompt = f"""
You are a concise and factual medical assistant.
Answer the user's question based only on the context provided.
Do not restate or mention the question.
Give your response directly and clearly.

Context:
{context}

Answer:
"""
    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    outputs = _model.generate(**inputs, max_new_tokens=128, temperature=0.3)
    answer = _tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    # Post-process to remove any leading question echoes
    for prefix in ["Question:", "User asked", "Patient asked", "Q:", "You asked"]:
        if answer.lower().startswith(prefix.lower()):
            answer = answer.split(":", 1)[-1].strip()
    return answer
