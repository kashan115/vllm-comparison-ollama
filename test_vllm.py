import requests
import json

# Test vLLM server
url = "http://localhost:8000/v1/completions"

payload = {
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "prompt": "Hello, how are you?",
    "max_tokens": 50
}

try:
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()

    result = response.json()
    print("✅ vLLM Server Test Successful!\n")
    print(f"Prompt: {payload['prompt']}")
    print(f"\nCompletion: {result['choices'][0]['text']}")
    print(f"\nModel: {result['model']}")
    print(f"Tokens Generated: {result['usage']['completion_tokens']}")
    print(f"Total Time: {result.get('usage', {}).get('total_time', 'N/A')}")
except requests.exceptions.ConnectionError:
    print("❌ Error: Could not connect to vLLM server at http://localhost:8000")
    print("Make sure the server is running!")
except Exception as e:
    print(f"❌ Error: {e}")
