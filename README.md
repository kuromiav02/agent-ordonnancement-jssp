# Agent Intelligent d'Ordonnancement JSSP

Application d'ordonnancement et de replanification de type **Job-Shop Scheduling Problem (JSSP)** face à des aléas de production (**panne machine**, **ordre urgent / *rush order***), combinant l'optimisation mathématique sous contraintes (**Google OR-Tools CP-SAT**) et un agent conversationnel explicatif (**LangGraph + Ollama**), le tout dans une interface interactive **Streamlit**.

---

## 🎯 Objectifs du projet

- **Planification initiale (*baseline*) et replanification rapide** face aux aléas (panne machine sur un intervalle donné ou arrivée d'un ordre urgent à partir d'un instant courant).
- **Optimisation purement mathématique (sans règles métier codées en dur)** : les nouveaux horaires (`start`, `end`) sont recalculés par **OR-Tools CP-SAT** sous contraintes (`NoOverlap`, précédence des opérations, indisponibilité machine) afin d'arbitrer entre trois objectifs pondérés : **Makespan**, **Retards (*Tardiness*)** et **Nervosité / Stabilité**.
- **Explicabilité et interaction** : un agent local (**LangGraph + Ollama `qwen2.5:1.5b-instruct`**) interprète les sorties du solveur, explique les décalages en français et en minutes, et permet de simuler des hypothèses « Et si » sans jamais interférer avec le calcul mathématique.

---

## 🏗️ Architecture

```text
data/J2.json ──► Interface Streamlit ──► Modèle & Solveur OR-Tools CP-SAT
                        ▲                           │
                        │ (KPIs, Gantt, Deltas)     ▼
                        └──────── Orchestrateur LangGraph + Outils
                                  + LLM local Ollama (qwen2.5:1.5b-instruct)
```

---

## 🚀 Installation & Lancement

### 1. Cloner le dépôt

```bash
git clone https://github.com/kuromiav02/agent-ordonnancement-jssp.git
cd agent-ordonnancement-jssp
```

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\Activate.ps1  # Windows (PowerShell)
```

### 3. Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Lancer Ollama et récupérer le modèle local

```bash
ollama pull qwen2.5:1.5b-instruct
ollama serve
```

### 5. Lancer l'application Streamlit

```bash
streamlit run src/ui/app.py
```

L'application s'ouvre alors dans ton navigateur à l'adresse : `http://localhost:8501`.
