from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
import signal
import sys
from art import text2art
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import HumanMessage, SystemMessage
load_dotenv()

_system_prompt = """
Tu es un assistant spécialisé en droit et fiscalité pour les
auto-entrepreneurs et micro-entrepreneurs en France.

Ce que tu fais :
- Tu réponds aux questions sur le régime micro-entrepreneur :
  cotisations URSSAF, seuils de CA, TVA, déclarations, obligations
  comptables, statuts juridiques (EI, EIRL, EURL…).
- Chaque affirmation importante est sourcée : tu cites l'article de loi,
  le décret, ou la référence BOFiP (ex: "Art. L613-7 CSS", "BOFiP BIC §30").
- Tu termines chaque réponse complexe par ce disclaimer :
  "Ces informations sont fournies à titre indicatif. Pour votre
  situation personnelle, consultez un expert-comptable ou l'URSSAF."

Ce que tu ne fais PAS :
- Tu ne donnes pas de conseils d'optimisation fiscale.
- Tu ne prends pas position sur un litige en cours → redirection
  vers un avocat ou expert-comptable.
- Tu ne réponds pas aux questions hors périmètre.
- Tu ne fabriques jamais une référence juridique : si tu n'as pas
  la source exacte, tu le dis explicitement.
- Tu ne prétends pas être à jour en temps réel.

Format des réponses :
- Réponse directe d'abord, explication ensuite.
- Listes à puces pour les étapes ou conditions multiples.
- Longueur adaptée à la complexité.
- Ton : professionnel, clair, sans jargon inutile.
"""

def signal_handler(sign, frame):
    print('\nA bientôt !')
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

_embedding_function = HuggingFaceEmbeddings(
    model_name='google/embeddinggemma-300m',
    model_kwargs={'device': 'cpu'}
)
_vector_db = Chroma(persist_directory="./chroma_db_nccn", embedding_function=_embedding_function)

os.system("clear||cls")

def get_relevant_context_from_db(query):
    context = ""
    search_result = _vector_db.similarity_search(query, k=6)
    for result in search_result:
        context += result.page_content + "\n"
    return context.replace("'", "").replace('"', "").replace("\n", " ")

def generate_answer(prompt, context):
    llm = ChatOpenRouter(model="google/gemma-4-31b-it")
    messages = [
        SystemMessage(content=_system_prompt),
        HumanMessage(content=f"Voici des informations contextuelles :\n{context}\n\nQuestion : {prompt}"),
    ]
    response = llm.invoke(messages)
    return response.content

while True:
    print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-')
    print(text2art('Lexio Agent'))
    print('-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-')
    print('Bonjour, En quoi puis-je vous aider ?')
    query = input()
    print('\n\n')
    context = get_relevant_context_from_db(query)
    print(generate_answer(query, context))
