import os

from google import genai
from google.genai import types

client = genai.Client(
    vertexai = True,
    project = os.environ["GOOGLE_CLOUD_PROJECT"],
    location = "global"
)

MODELO = "gemini-3.5-flash-lite"

def perguntar(pergunta: str) -> str:
    response = client.models.generate_content(
        model=MODELO,
        contents=pergunta,
        config=types.GenerateContentConfig(
            system_instruction="""
            Você é um professor de Python e IA para iniciantes.
            O aluno está aprendendo a ser AI Engineer e já sabe o básico de Python.

            Como responder:
            - Explique em português, com linguagem simples.
            - Sempre dê um exemplo de código curto quando fizer sentido.
            - Termine com uma pergunta para o aluno testar se entendeu.
            - Se a pergunta não for sobre programação ou IA, diga educadamente que só ajuda com esses temas.""",
            max_output_tokens=2000,
            thinking_config=types.ThinkingConfig(thinking_level="LOW")
        ),
    )

    uso = response.usage_metadata
    print(f"[token] entrada={uso.prompt_token_count} saida={uso.candidates_token_count} raciocinio={uso.thoughts_token_count}")
    return response.text

def main():
    print(perguntar("O que é um token em LLMs"))
    
if __name__ == "__main__":
    main()