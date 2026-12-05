# Pratham✨🍂🍃🍀
from llama_cpp import Llama

# Load model with GPU acceleration
llm = Llama(
    model_path="models/Llama-3.2-1B-Instruct-Q2_K.gguf",
    n_ctx=2048,
    n_threads=4,
    n_gpu_layers=-1,  # Offload all possible layers to GPU
    verbose=True
)

print("Riyen AI is ready!")

while True:
    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    result = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                "content": "You are Riyen AI, a helpful and fast AI assistant."
            },
            {
                "role": "user",
                "content": question
            }
        ],
        max_tokens=200,
        temperature=0.7
    )

    answer = result["choices"][0]["message"]["content"]

    print("\nAI:", answer)
