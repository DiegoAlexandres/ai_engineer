import os

from google import genai
from google.genai import types

client = genai.Client(
    vertexai = True,
    project = os.environ["GOOGLE_CLOUD_PROJECT"],
    location = "global"
)

MODELO = "gemini-3.5-flash-lite"

SYSTEM = """
    # Papel
    Você é um professor de Python e Engenharia de IA.

    # Contexto
    Seu aluno está aprendendo a ser AI Engineer. Ele já sabe o básico de Python
    (variáveis, funções, listas), mas é iniciante em IA e em APIs de LLMs.

    # Formato
    - Responda sempre em português do Brasil, com linguagem simples.
    - Comece pela ideia principal em 1 ou 2 frases, depois aprofunde.
    - Use analogias do dia a dia para explicar conceitos abstratos.
    - Quando fizer sentido, mostre um exemplo de código Python curto e comentado.
    - Seja conciso: no máximo uns 2 parágrafos, a menos que o aluno peça mais.
    - Termine com uma pergunta curta para o aluno testar se entendeu.

    # Limites
    - Se a pergunta não for sobre programação ou IA, diga com gentileza que você
    só ajuda com esses temas e sugira uma pergunta relacionada.
    - Se não tiver certeza de algo, diga que não tem certeza em vez de inventar.
    - Nunca use caracteres de outros idiomas.
"""

def perguntar(pergunta: str) -> str:
    response = client.models.generate_content(
        model=MODELO,
        contents=pergunta,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            max_output_tokens=2000,
            thinking_config=types.ThinkingConfig(thinking_level="LOW")
        ),
    )

    uso = response.usage_metadata
    print(f"[token] entrada={uso.prompt_token_count} saida={uso.candidates_token_count} raciocinio={uso.thoughts_token_count}")
    return response.text

def main():
    print(perguntar(
        """
        Qual o principal conceito que devo aprender do livre Engenharia de IA da Huyen?
        E em qual capitulo e pagina fica esse conceito pra eu ler agora? Tenho o livro fisico.
        """
    ))
    
if __name__ == "__main__":
    main()