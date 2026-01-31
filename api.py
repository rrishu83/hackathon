from fastapi import FastAPI
import requests

app = FastAPI()

# 🔐 Put your Hugging Face token here
API_TOKEN = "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"

# ✅ Fast & reliable free model
MODEL = "HuggingFaceH4/zephyr-7b-beta"

HEADERS = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type": "application/json"
}

HF_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL}"


def generate(prompt: str):
    try:
        response = requests.post(
            HF_URL,
            headers=HEADERS,
            json={"inputs": prompt},
            timeout=60
        )

        # If HF returns error text (model loading etc.)
        if response.status_code != 200:
            return {"error": response.text}

        try:
            return response.json()
        except:
            return {"raw": response.text}

    except Exception as e:
        return {"error": str(e)}


@app.get("/llm")
def llm(question: str):

    prompt = f"""
    Analyze the following social media data and answer clearly:

    {question}
    """

    result = generate(prompt)

    # Error handling
    if "error" in result:
        return result

    if "raw" in result:
        return {"answer": result["raw"]}

    # Normal HF response format
    if isinstance(result, list):
        return {"answer": result[0]["generated_text"]}

    return result


@app.get("/")
def home():
    return {"status": "LLM API running"}
