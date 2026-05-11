# Lexio Agent

Agent RAG spécialisé en droit et fiscalité pour les auto-entrepreneurs et micro-entrepreneurs en France.

---

## Ce que c'est

Un assistant en ligne de commande qui répond à vos questions fiscales et juridiques en s'appuyant sur une base de documents vectorisée (ChromaDB). Il cite ses sources, refuse de fabriquer des références légales, et vous redirige vers un professionnel quand nécessaire.

**Stack :** LangChain · ChromaDB · HuggingFace Embeddings (`google/embeddinggemma-300m`) · OpenRouter (`google/gemma-4-31b-it`)

---

## Prérequis

- Python 3.10+
- Une clé API [OpenRouter](https://openrouter.ai/)

---

## Installation

```bash
git clone https://github.com/lucas-gtd/rag-agent.git
cd rag-agent
python -m venv venv
source venv/bin/activate  # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

Créez un fichier `.env` à la racine :

```env
OPENROUTER_API_KEY=sk-or-...
```

---

## Indexer des documents

Placez vos PDF dans le dossier racine, ajoutez-les dans `generate_embeddings.py`, puis :

```bash
python generate_embeddings.py
```

Les embeddings sont persistés dans `./chroma_db_nccn`.

---

## Lancer l'agent

```bash
python main.py
```

Posez vos questions en français. `Ctrl+C` pour quitter.

---

## Périmètre

| Couvert                              | Hors périmètre                  |
| ------------------------------------ | ------------------------------- |
| Cotisations URSSAF, seuils CA, TVA   | Optimisation fiscale            |
| Déclarations, obligations comptables | Litiges en cours                |
| Statuts EI / EIRL / EURL             | Questions hors micro-entreprise |
| Et d'autres encore...                | Recette de crêpes pour 6        |

> Les réponses sont fournies à titre indicatif. Pour votre situation personnelle, consultez un expert-comptable ou l'URSSAF.
