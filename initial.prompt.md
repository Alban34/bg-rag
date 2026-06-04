Tu es un expert en RAG (Retrieval-Augmented Generation). Aide-moi à concevoir un service RAG pour répondre en français à des questions sur des règles de jeux de société.

**Contexte et contraintes :**
- Les règles sont fournies au format PDF en anglais, qui peuvent être natifs (texte sélectionnable) ou scannés (images nécessitant OCR).
- Le système doit démarrer avec 1 jeu, mais être conçu pour évoluer facilement vers plusieurs dizaines de jeux. Chaque chunk indexé doit porter les métadonnées du jeu d'origine pour permettre un filtrage par jeu.
- L'utilisateur sélectionne le jeu avant de poser sa question : le retrieval est restreint aux règles du jeu choisi.
- Les réponses générées doivent toujours être en français, même si la source est en anglais.
- Le LLM utilisé doit être accessible gratuitement via une API cloud (par exemple : Google Gemini, Mistral AI, ou Groq + Llama).
- La base vectorielle doit être un service cloud séparé et persistant (Qdrant Cloud free tier ou Pinecone free tier), afin que les données indexées survivent aux redémarrages de l'hébergeur.
- L'application sera publique (pas d'authentification requise) : l'URL suffit pour y accéder.
- L'interface doit être simple et rapide : l'objectif est d'obtenir une réponse en quelques secondes en cours de partie, sans relire tout un livret.
- Le service doit être accessible depuis n'importe quel appareil (téléphone, tablette, laptop à la table de jeu). Le plan doit évaluer les options d'hébergement cloud **totalement gratuites** (ex. Hugging Face Spaces, Render free tier) ; si aucune option gratuite viable n'existe, le fallback est un déploiement sur réseau local.

**Livrable attendu :**
Un plan d'architecture détaillé couvrant :
1. L'ingestion des PDFs : extraction de texte natif + fallback OCR, chunking, génération d'embeddings, stockage dans une base vectorielle.
2. Le pipeline RAG : retrieval des chunks pertinents + génération de la réponse en français.
3. La stack technique recommandée : langage (Python), framework RAG (LangChain ou LlamaIndex), vector store cloud gratuit (Qdrant Cloud ou Pinecone free), modèle d'embedding multilingue, LLM gratuit.
4. L'interface utilisateur : une interface web légère (Streamlit ou Gradio) avec un sélecteur de jeu et un champ de question, utilisable depuis n'importe quel appareil en cours de partie.
5. Le déploiement : évaluation des options d'hébergement cloud gratuites (Hugging Face Spaces, Render free tier…) avec étapes de mise en ligne ; si aucune option gratuite n'est viable, décrire le déploiement en réseau local comme fallback.
6. La structure du projet : arborescence des dossiers, fichiers principaux, dépendances (`requirements.txt` ou `pyproject.toml`).

**Format de sortie :** Le plan doit être produit sous forme d'un fichier Markdown structuré (`PLAN.md`), avec des titres de sections numérotés, des sous-sections, des blocs de code pour les exemples de commandes ou d'arborescence, et des listes à puces pour les choix techniques.

**Critère de succès :** Le plan doit être suffisamment détaillé et sans ambiguïté pour que je puisse implémenter le projet étape par étape.