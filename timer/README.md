# Chronomètre de soutenance

Ouvrir le Streamlit local du projet, puis lancer le chronomètre en double-cliquant sur [lancer.cmd](lancer.cmd). Depuis la racine du dépôt, la commande équivalente est la suivante.

~~~powershell
.\.venv\Scripts\python.exe -m timer.app
~~~

Le chronomètre lit les créneaux de [speech.md](../streamlit/speech.md). Avec le planning actuel, les douze parties s’enchaînent automatiquement de 00:00 à 20:00, puis les questions durent jusqu’à 30:00. **Démarrer** lance le décompte et **Réinitialiser** ramène le plan au début. Le temps global continue de s’afficher après 30:00 pour signaler le dépassement.

Le voyant compare la partie prévue au dernier onglet affiché dans le Streamlit local de ce dépôt.

- **Vert** quand l’onglet affiché correspond à la partie prévue et qu’il reste plus de 30 secondes, ou quand il est en avance.
- **Orange** pendant les 30 dernières secondes de la partie prévue, si son onglet est affiché.
- **Rouge** si l’onglet affiché correspond à une partie précédente pendant la présentation, ou à partir de la fin des questions.
- **Gris** avant le départ ou en attente d’un onglet Streamlit reconnu.

Pendant les questions, le voyant suit leur décompte et passe à l’orange à 29:30. Les barres indiquent la progression globale et le temps consommé dans chaque créneau du plan. Elles restent visibles dès l’ouverture de la fenêtre et après 30:00. Pour la synchronisation pendant la présentation, utiliser le Streamlit local et le chronomètre sur le même ordinateur, depuis le même dossier de projet.
