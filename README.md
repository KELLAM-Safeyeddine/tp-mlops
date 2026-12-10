# Comptes rendus des TP MLOps

**Auteur : KELLAM Safeyeddine**

Ce document rassemble les réponses aux **77 questions de compte rendu des TP 01 à 11**, dans l'ordre des énoncés.

Les valeurs numériques proviennent des énoncés. Les temps, débits et scores peuvent varier selon la machine, les versions et le protocole expérimental.

## Sommaire

- [TP 01 - Boîte à outils MLOps](#tp-01---découvrir-la-boîte-à-outils-mlops)
- [TP 02 - Pipeline MLOps simple](#tp-02---mettre-en-œuvre-un-pipeline-mlops-simple)
- [TP 03 - Modèles et artefacts dans MLflow](#tp-03---enregistrer-modèles-et-artefacts-dans-mlflow)
- [TP 04 - Versionnement avec DVC](#tp-04---versionner-données-et-expérimentations-avec-dvc)
- [TP 05 - AutoML et low-code](#tp-05---explorer-les-plateformes-automl-et-low-code)
- [TP 06 - Création et déploiement AutoML](#tp-06---créer-et-déployer-un-modèle-via-une-plateforme-automl)
- [TP 07 - Automatisation des workflows](#tp-07---automatiser-les-workflows-mlops)
- [TP 08 - Explicabilité XAI](#tp-08---appliquer-des-techniques-xai)
- [TP 09 - Docker et Kubernetes](#tp-09---conteneuriser-un-modèle-avec-docker-et-le-déployer-sur-kubernetes)
- [TP 10 - API REST et sécurité](#tp-10---construire-déployer-et-sécuriser-lapi-rest-du-modèle)
- [TP 11 - Applications web et mobile](#tp-11---applications-web-et-mobile--flask-django-flutter-ou-react-native)

## TP 01 - Découvrir la boîte à outils MLOps

### 1. Quelle différence entre un paramètre et une métrique dans MLflow ? Donner un exemple de chaque.

Un **paramètre** décrit la configuration choisie avant l'exécution, par exemple `n_estimators=300` ou `max_depth=12`. Une **métrique** mesure un résultat obtenu pendant ou après l'exécution, par exemple `f1=0,8636` ou une durée d'entraînement. Les paramètres permettent de comprendre les réglages utilisés et les métriques de comparer leurs résultats.

### 2. Deux exécutions ont un F1 très proche, mais des durées très différentes : laquelle promouvoir ?

Si l'écart de F1 est négligeable au regard de la variabilité de l'évaluation, je privilégie l'exécution la plus rapide, à condition qu'elle respecte les besoins métier. Elle réduit le coût de réentraînement et facilite les mises à jour. Je vérifie aussi le rappel des fraudes, les fausses alertes, la mémoire et la latence d'inférence : un entraînement rapide ne garantit pas une prédiction rapide.

### 3. À quoi sert l'alias `production` plutôt qu'un numéro de version dans le service d'inférence ?

L'alias `production` est un nom stable qui pointe vers la version actuellement validée. Le code peut charger `models:/fraude@production` sans contenir un numéro de version à modifier à chaque promotion. Un retour arrière consiste à réaffecter cet alias à une ancienne version. Un modèle déjà chargé en mémoire doit toutefois être rechargé, ou le service redémarré, pour prendre en compte le changement.

### 4. Que contient le fichier `.dvc`, et pourquoi Git ne doit-il pas suivre le CSV lui-même ?

Le fichier `.dvc` contient des métadonnées sur le fichier suivi : son chemin, son empreinte de contenu et sa taille, notamment. Il ne contient pas les lignes du CSV. Les données sont conservées dans l'espace de travail, le cache DVC et, après `dvc push`, le stockage distant. Pour les données volumineuses de ce projet, Git conserve le petit fichier de suivi afin d'éviter de grossir avec chaque version du CSV.

### 5. Quelles informations supplémentaires journaliser pour rendre une exécution reproductible ?

Deux informations essentielles sont **le commit Git exact du code** et **la version du jeu de données**, identifiée par son empreinte DVC. Il faut également conserver les graines aléatoires, le découpage apprentissage/test, les versions des bibliothèques et de Python. Cela permet de retrouver le même code, les mêmes données et le même environnement.

## TP 02 - Mettre en œuvre un pipeline MLOps simple

### 1. Pourquoi l'entraînement ne doit-il pas refaire lui-même le découpage train/test ?

Le découpage doit être produit et conservé par l'étape de préparation. L'entraînement et l'évaluation utilisent ainsi les mêmes partitions pour toutes les expériences. Un nouveau découpage modifierait les exemples évalués et rendrait les comparaisons moins fiables ; un découpage incohérent pourrait même placer des exemples d'apprentissage dans le test. La séparation des étapes évite aussi de répéter inutilement la préparation.

### 2. Quel intérêt ont les exécutions parent et enfants ?

L'exécution parente représente le pipeline complet et porte son état global. Les enfants isolent la préparation, l'entraînement et l'évaluation, avec leurs durées, paramètres, métriques et artefacts. On peut identifier précisément l'étape en échec et comparer son comportement entre plusieurs pipelines tout en conservant le lien avec l'exécution complète.

### 3. Comment choisir le seuil de validation fixé à 0,82 dans le TP ?

Le seuil d'acceptation du modèle doit découler des objectifs métier et des performances d'une référence existante. Je l'établis sur des données de validation représentatives, en considérant le coût des fraudes manquées et des fausses alertes, puis je le confirme sur un test indépendant. Je complète le F1 par des contraintes de rappel, de latence et de stabilité. Ce seuil de qualité du pipeline est distinct du seuil de probabilité utilisé pour classer une transaction.

### 4. Que se passe-t-il si deux étudiants utilisent des `params.yaml` différents sans les versionner ?

Ils peuvent obtenir des modèles et des métriques différents à partir d'un code apparemment identique, sans pouvoir expliquer précisément l'écart. Il devient difficile de reproduire une exécution ou de savoir quelle configuration a été déployée. Il faut donc versionner `params.yaml` dans Git et journaliser les paramètres effectivement utilisés dans MLflow, avec le commit correspondant.

### 5. Quelle étape serait la plus coûteuse sur un vrai jeu de données, et quelles conséquences ?

Dans un projet d'apprentissage classique, l'entraînement, surtout avec recherche d'hyperparamètres et validation croisée, est souvent l'étape la plus coûteuse. Sur des données très volumineuses, la préparation et les entrées/sorties peuvent toutefois dominer : il faut mesurer chaque étape. Cela justifie le cache, la réutilisation des données préparées, des budgets de calcul et une exécution sur des ressources adaptées.

### 6. Avec `stratify=df['fraude']`, le F1 passe de 0,8636 à 0,7849. Le modèle est-il devenu moins bon ?

Ces valeurs de l'énoncé correspondent à **deux découpages différents**. La stratification conserve approximativement la proportion de fraudes dans chaque partition, mais change les exemples utilisés pour entraîner et tester le modèle. Le F1 mesure la performance du modèle entraîné sur le test considéré ; sa baisse ne prouve donc pas une dégradation générale de l'algorithme. Pour comparer correctement les configurations, il faut utiliser les mêmes partitions et, idéalement, plusieurs plis de validation stratifiée.

## TP 03 - Enregistrer modèles et artefacts dans MLflow

### 1. Citer trois éléments du dossier `model`, en plus du modèle sérialisé, et leur utilité.

| Élément | Utilité |
|---|---|
| `MLmodel` | Décrit les formats de chargement, ou *flavors*, et la signature des entrées/sorties. |
| `requirements.txt` | Liste les dépendances Python nécessaires au chargement et à l'inférence. |
| `conda.yaml` | Décrit un environnement Conda permettant de reconstituer l'environnement du modèle. |

Le dossier présenté dans le TP contient aussi `python_env.yaml`, qui décrit l'environnement Python utilisé.

### 2. Quelle différence entre une version et un alias ? Pourquoi utiliser un alias en inférence ?

Une version numérotée identifie un modèle enregistré précis et ses artefacts. Un alias est une référence modifiable, par exemple `staging` ou `production`, attribuée à une version. Le service utilise cet alias pour suivre la décision de promotion sans modifier son code. Le changement est pris en compte lors de la prochaine résolution et du chargement du modèle ; il ne remplace pas spontanément un objet déjà en mémoire.

### 3. Quelles informations mobiliser pour expliquer une décision prise il y a six mois ?

Je retrouve la version exacte du modèle utilisée à cette date, l'identifiant de son exécution MLflow, le commit Git, la version des données, les paramètres et l'environnement. Pour reconstituer la décision individuelle, il faut également disposer des entrées autorisées à être conservées, du prétraitement, du seuil de décision, de la sortie et de l'identifiant horodaté de la requête. Les métriques et artefacts d'évaluation donnent le contexte de validation ; une explication locale archivée aide à justifier ce cas précis. L'alias `production` actuel ne suffit pas, car il a pu changer depuis.

### 4. Pourquoi journaliser le commit Git et la version des données comme tags ?

Ces tags relient l'exécution à ses deux sources principales : le code et les données. Une différence de résultat peut alors être attribuée à un changement de programme, de données ou de configuration. Il faut préférer une référence précise et retrouvable, telle qu'un commit et une empreinte DVC, à une simple étiquette ambiguë comme « données récentes ».

### 5. Quel intérêt a la signature du modèle pour l'équipe chargée de l'API ?

La signature décrit le contrat technique attendu par le modèle, notamment les noms et types des colonnes. L'équipe API peut construire son schéma de requête en accord avec ce contrat et détecter tôt les champs obligatoires absents ou incompatibles. La signature ne remplace pas les validations métier : un montant positif et une valeur de `nuit` dans `{0,1}` doivent être contrôlés explicitement.

**Remarque sur l'énoncé :** à l'étape 7, la requête affichée est identique à la requête valide de l'étape 6. Pour démontrer le rejet d'une entrée invalide, il faut réellement supprimer une colonne obligatoire ou envoyer un type incompatible.

## TP 04 - Versionner données et expérimentations avec DVC

### 1. Pourquoi la taille de `.git` ne redescend-elle pas après suppression du gros fichier ?

Si le fichier a été commité, sa suppression dans un commit suivant ne supprime pas les versions conservées dans l'historique Git. Elles restent nécessaires pour consulter les anciens commits. Il faut éviter de commiter de gros jeux de données et les suivre avec DVC dès le départ. Une éventuelle réécriture de l'historique serait une opération distincte, à coordonner avec les autres utilisateurs du dépôt.

### 2. Que contient `.dvc`, et où sont réellement les données ?

Le fichier `.dvc` est un petit fichier de métadonnées décrivant les sorties suivies : chemin, empreinte et taille, notamment. Les données elles-mêmes sont présentes dans l'espace de travail et dans le cache DVC local ; `dvc push` permet de les copier vers le stockage distant configuré. Git conserve les métadonnées permettant de retrouver la version correspondante.

### 3. Quel risque si un collègue fait `git checkout v1` sans `dvc checkout` ?

Le code et les fichiers de suivi reviennent à `v1`, mais le CSV de l'espace de travail peut rester dans une autre version. Le collègue entraîne alors un ancien code sur de nouvelles données et obtient des résultats qui ne correspondent pas à `v1`. `dvc checkout` remet les données en accord avec les métadonnées, si elles sont disponibles dans le cache ; sinon, il faut les récupérer avec `dvc pull`.

### 4. Pourquoi modifier seulement `max_depth` ne relance-t-il pas la préparation ?

DVC suit les dépendances et les paramètres déclarés pour chaque étape dans `dvc.yaml`. Si `max_depth` ne concerne que l'entraînement, aucune dépendance de la préparation n'a changé : ses sorties existantes ou mises en cache restent utilisables. L'entraînement est recalculé et l'évaluation l'est aussi si son modèle d'entrée change. Ce comportement suppose que les dépendances soient correctement déclarées.

### 5. DVC et MLflow se recouvrent-ils ? Pourquoi utiliser les deux ?

Il existe un recouvrement dans le suivi des expériences et des métriques. DVC apporte surtout le versionnement des données et des fichiers volumineux, la description des dépendances du pipeline et le cache des étapes. MLflow apporte le suivi centralisé des exécutions, les artefacts, le packaging des modèles et le registre avec versions et alias. Ensemble, ils relient la reproduction du pipeline au choix et au déploiement du modèle.

## TP 05 - Explorer les plateformes AutoML et low-code

### 1. Pourquoi le kNN a-t-il 0,904 d'exactitude, mais 0,478 de F1 ? Pourquoi la normalisation améliore-t-elle le F1 à 0,780 ?

Les transactions honnêtes sont très majoritaires : les prédire correctement suffit à obtenir une bonne exactitude globale, même si de nombreuses fraudes sont manquées. Le F1 de la classe fraude combine sa précision et son rappel, ce qui rend cette faiblesse visible. Le kNN utilise des distances : sans normalisation, le montant, dont l'échelle est élevée, peut dominer les autres variables. La normalisation rééquilibre leurs contributions et améliore les voisins sélectionnés. Les trois scores sont des références de l'énoncé.

### 2. Pourquoi l'absence de « Replicable training » pose-t-elle problème ? Quels réglages équivalents utiliser ?

La forêt aléatoire utilise des tirages aléatoires pour construire ses arbres. Sans graine fixée, deux exécutions peuvent donner des modèles et des scores différents, ce qui complique les comparaisons et le diagnostic des régressions. Dans KNIME, on active **Use static random seed** pour le learner et une graine fixe pour le partitionneur ; dans scikit-learn, on renseigne `random_state`, par exemple `42` ; dans FLAML, on fixe le paramètre `seed` de la recherche. Il faut aussi conserver les données, partitions, versions et budgets : fixer une graine seule ne garantit pas toute la reproductibilité.

### 3. Que coûtent 29 fraudes manquées et 15 fausses alertes ? Comment déplacer l'équilibre ?

Une fraude manquée peut entraîner une perte financière directe, souvent plus importante que le traitement d'une fausse alerte. Mais les fausses alertes ont aussi un coût : mobilisation des équipes, paiement légitime refusé et insatisfaction du client. Le choix dépend donc du montant des opérations et des coûts métier. Abaisser le seuil de probabilité de fraude augmente généralement le rappel, au prix de davantage de fausses alertes ; le relever produit l'effet inverse.

### 4. Pourquoi KNIME exige-t-il `Number to String` ? Quel geste équivalent dans Orange ?

Dans le workflow du TP, `fraude` est lue comme un entier, alors que les learners de classification KNIME attendent une cible nominale. `Number to String` transforme ses valeurs en catégories « 0 » et « 1 ». Dans Orange, il faut déclarer `fraude` comme variable **categorical**, puis comme cible. Sans cela, l'outil peut interpréter la cible comme une grandeur numérique, proposer une régression ou empêcher de sélectionner la cible dans un classifieur.

### 5. Comparer le composant AutoML KNIME et FLAML : automatisation, responsabilités et traces.

| Aspect | Composant AutoML KNIME du TP | FLAML |
|---|---|---|
| Automatisation | Préparation intégrée au composant, comparaison de familles, optimisation par validation croisée et sélection. | Recherche de familles de modèles et d'hyperparamètres dans un budget donné. |
| Travail restant | Vérifier la cible, les données, les fuites, la métrique, les partitions et le déploiement. | Préparer les données, fixer la validation, la métrique, le budget, puis organiser le packaging et le déploiement. |
| Trace | Workflow et réglages exportés en `.knwf`, classement et résultats du composant. | Configuration gagnante, historique `reports/flaml.log` lorsque configuré, paramètres et métriques enregistrés dans MLflow. |
| Sortie | Workflow de déploiement exportable par `Workflow Writer`. | Modèle Python retenu, à enregistrer avec son environnement. |

Les deux outils automatisent une recherche ; le choix du problème métier et la validation finale restent à notre charge.

### 6. Comment versionner `.ows`, `.knwf` et `.pkcls` ? Que manque-t-il pour servir en production ?

Le workflow Orange `fraude-tp5.ows`, textuel, peut être suivi directement dans Git. Le workflow KNIME `.knwf`, qui est une archive, et le modèle sérialisé `.pkcls` peuvent être suivis avec DVC s'ils sont volumineux ou changent souvent ; leurs fichiers de suivi sont alors commités dans Git et leurs contenus envoyés vers le stockage DVC. Il faut conserver les versions des outils et extensions ainsi que les données utilisées.

Orange exporte un modèle mais ne fournit pas à lui seul un service d'inférence de production : il faut une API Python et son infrastructure. KNIME Analytics Platform permet de construire et d'exécuter les workflows sur le poste ; dans le parcours de l'énoncé, leur exposition REST, leur planification et leur gestion côté serveur passent par KNIME Business Hub. Dans les deux cas, le déploiement doit prévoir disponibilité, validation, sécurité et surveillance.

### 7. Les meilleurs scores du manuel et de FLAML remettent-ils en cause le low-code ? Pour quel public le recommander ?

Non : un résultat sur ce jeu et ces réglages ne démontre pas une supériorité générale. Les protocoles ne sont d'ailleurs pas strictement identiques : partitions non stratifiées ou stratifiées, et partage différent dans le composant AutoML KNIME. Le low-code reste utile aux analystes métier, aux débutants et aux équipes qui veulent explorer rapidement les données ou partager un workflow lisible. Pour comparer les performances, il faut imposer les mêmes données de test et la même métrique ; pour produire un service, il faut aussi examiner l'export et l'exploitation.

## TP 06 - Créer et déployer un modèle via une plateforme AutoML

### 1. Qu'est-ce qu'un Stacked Ensemble ? Quelles conséquences pour expliquer une décision ?

Un Stacked Ensemble combine les prédictions de plusieurs modèles de base à l'aide d'un méta-modèle, généralement entraîné à partir de prédictions obtenues hors du pli d'apprentissage. Il peut améliorer les performances en combinant des modèles complémentaires. Son explication est plus complexe, car la décision dépend de plusieurs modèles et de leur combinaison. Une explication destinée au client doit porter sur la décision finale ; l'importance des variables d'un seul modèle de base ne suffit pas à la justifier.

### 2. Pourquoi fixer `max_models`, `seed` et exclure Deep Learning ? Que perdrait-on avec `max_runtime_secs=60` ?

`max_models` fixe un budget en nombre de modèles et `seed` stabilise les tirages aléatoires. Le TP exclut Deep Learning parce que sa configuration par défaut ne garantit pas la reproductibilité recherchée. Un budget de 60 secondes dépend de la puissance et de la charge du poste : le nombre de candidats évalués peut varier entre deux exécutions. On perd donc la stabilité de la recherche et potentiellement du modèle retenu, même avec une même graine.

### 3. Pourquoi H2O est-il environ 50 fois plus lent que FLAML ici ? Lequel choisir pour un paiement en temps réel ?

Dans le montage du TP, le service MLflow H2O échange avec un serveur H2O distinct fonctionnant sur Java. Il subit des coûts de communication, de conversion des données et de calcul d'un ensemble de modèles. Le modèle FLAML retenu est un LightGBM beaucoup plus compact, servi dans une chaîne Python plus simple. L'énoncé donne une médiane de **6 à 8 ms pour FLAML** et indique un écart d'environ 50 fois avec H2O. Entre ces deux solutions, je privilégie FLAML pour une autorisation en temps réel, après validation du rappel, des fausses alertes et de la latence sous charge.

### 4. Que révèle « Object ... not found » ? Comment détecter automatiquement cette panne ?

Le message montre que le point de terminaison dépend d'un modèle chargé dans la mémoire d'un serveur H2O externe. Après le redémarrage de ce serveur, l'objet a disparu, même si le service HTTP MLflow est encore accessible. Une surveillance doit envoyer périodiquement une requête d'inférence valide et contrôler le statut, le format, la valeur attendue et le temps de réponse. Un flux Node-RED peut journaliser l'incident et alerter ; une tâche Prefect peut superviser le rechargement et sa vérification. Tester seulement l'ouverture du port ne suffit pas.

### 5. Quel modèle déployer si le manuel a le meilleur F1 ? Quels autres critères considérer ?

Je retiendrais la forêt manuelle comme premier candidat si elle respecte le budget de latence et de ressources : l'énoncé lui attribue un F1 de **0,8669**, contre **0,8464** pour H2O et **0,8359** pour FLAML dans ce TP. Si les contraintes de réponse ou de mémoire sont prioritaires, le modèle FLAML peut être préférable malgré son score inférieur. Il faut comparer rappel, fausses alertes, calibration, explicabilité, équité, robustesse, dépendances et facilité de retour arrière. Le meilleur F1 seul ne suffit pas à décider d'une mise en production.

### 6. Que conserver pour reconstruire le modèle H2O dans deux ans ?

Il faut conserver les scripts et leur commit Git, les données versionnées avec DVC, les partitions, les graines, les paramètres de recherche et les configurations des modèles. Il faut aussi archiver les versions exactes d'H2O, de Java, de Python et des dépendances, ainsi que les caractéristiques utiles de l'environnement de calcul. Le modèle binaire, le classement AutoML, les journaux et les artefacts MLflow permettent de vérifier la reconstruction. Une simple graine ou un binaire sans environnement ne suffisent pas à garantir une reconstruction identique.

## TP 07 - Automatiser les workflows MLOps

### 1. Quelle différence entre Prefect, Node-RED et une chaîne d'intégration continue ?

| Outil | Rôle principal | Déclenchement typique | Trace versionnée |
|---|---|---|---|
| Prefect | Orchestrer les étapes Python, leurs dépendances, états et réessais. | Planification, appel d'API ou lancement manuel. | Code Python du workflow et configuration de déploiement. |
| Node-RED | Relier des événements, appels HTTP et notifications dans une interface graphique. | Bouton, minuterie, message ou erreur. | Export JSON du flux. |
| Intégration continue | Vérifier automatiquement les modifications du code, lancer les tests et construire les artefacts. | Push, demande de fusion ou autre événement du dépôt. | Fichier de configuration de la chaîne. |

Ces outils sont complémentaires : Node-RED peut déclencher un traitement Prefect dont le code a été vérifié par la CI.

### 2. Le workflow échoue lundi à 6 h : comment prévenir l'équipe et que doit-elle trouver ?

Une alerte doit être envoyée par un canal surveillé, avec l'heure, l'identifiant de l'exécution et un lien vers son détail. L'équipe doit trouver l'étape fautive, l'exception, les journaux, les réessais effectués, le commit, la version des données et les paramètres. Node-RED peut interroger l'état du workflow ou recevoir un événement, puis router une notification et enregistrer l'incident. Il faut aussi pouvoir distinguer une panne technique d'un refus du modèle par la règle de qualité.

### 3. Pourquoi deux réessais sur le pipeline, mais aucun sur la validation ?

Une tâche de pipeline peut rencontrer une panne temporaire, telle qu'un service indisponible ou un problème réseau. Un nombre limité de réessais espacés peut permettre de terminer le traitement. Une validation qui refuse un F1 insuffisant exprime une décision de qualité : répéter la même vérification ne corrige pas le modèle. Il faut également s'assurer que relancer la tâche de pipeline n'entraîne pas des effets indésirables, tels que des promotions ou notifications répétées.

### 4. Quels risques si n'importe qui peut déclencher le réentraînement ? Quelles protections ajouter ?

Des déclenchements répétés peuvent saturer les ressources, créer des exécutions concurrentes et augmenter les coûts. Un utilisateur pourrait aussi lancer un traitement sur des données inadaptées. Il faut authentifier les utilisateurs, limiter les rôles autorisés, contrôler les paramètres, limiter la fréquence et empêcher les exécutions concurrentes incompatibles. La promotion en production doit rester conditionnée aux contrôles de qualité et être tracée.

### 5. Que s'est-il passé avec la règle `otherwise` ? Quelle leçon en tirer ?

Lors de la panne, le nœud HTTP a aussi transmis un message contenant une erreur. Ce message ne correspondait pas à « fraude = 1 » et a donc suivi `otherwise`, affiché à tort comme « Transaction normale ». Il faut accepter explicitement `0` et `1`, vérifier le statut HTTP et le schéma, puis traiter séparément les erreurs et valeurs inconnues. Une absence de résultat valide ne doit jamais être assimilée à un résultat normal ; les scénarios de panne doivent être testés.

### 6. Quels avantages et risques présente l'interface graphique ? L'export JSON règle-t-il tout ?

Une interface graphique facilite la construction et la lecture du flux, notamment pour des utilisateurs peu familiers du code. Elle peut cependant masquer des réglages, favoriser des modifications non revues et créer un écart entre le flux exécuté et celui conservé dans Git. L'export JSON donne une version partageable, mais ne garantit pas l'absence de secrets, la présence des bonnes extensions, la configuration des services ni l'exécution de tests. Il faut exporter régulièrement, revoir les changements et vérifier la réimportation dans un environnement maîtrisé.

### 7. Quel événement autre qu'une date ou un clic pourrait déclencher le réentraînement ?

Une dérive persistante des données ou une baisse de performance sur des transactions dont les étiquettes sont désormais connues peut déclencher une nouvelle recherche. On peut surveiller la distribution des variables, le taux de données invalides et les métriques calculées après réception des labels. Le déclenchement doit utiliser un seuil, une fenêtre d'observation et un volume minimal, afin d'éviter de réagir à une fluctuation isolée. L'arrivée d'un nouveau lot de données validées est un autre événement possible.

## TP 08 - Appliquer des techniques XAI

### 1. Quelle phrase adresser à Mme Benali et quel contrefactuel proposer ? Pourquoi pas 92 mois d'ancienneté ?

**Phrase client :** « Votre paiement de 1 800 MAD a été signalé pour vérification principalement en raison de son montant et de sa réalisation pendant la nuit. »

**Contrefactuel :** « Dans la simulation du modèle, le même paiement effectué de jour aurait été classé à faible risque. » L'énoncé donne un score passant de **0,8899 à environ 0,098**, sous le seuil de 0,5. Un montant de **530 MAD** donne aussi environ **0,415**, mais le montant d'un achat n'est pas toujours modifiable. Atteindre 92 mois d'ancienneté n'est pas une action immédiate possible : la cliente a 30 mois d'ancienneté. Ces résultats décrivent le modèle et ne constituent pas une preuve causale ni une garantie sur un futur paiement.

### 2. MDI, permutation et SHAP global donnent-ils le même classement ? Comment expliquer `nuit` à 0,093 et 0,193 ?

Non. Selon l'énoncé, MDI classe les variables ainsi : `montant`, `anciennete`, `freq_24h`, `nuit`. La permutation donne `montant`, `freq_24h`, `anciennete`, `nuit`, les deux variables intermédiaires ayant des valeurs très proches ; SHAP global donne `montant`, `anciennete`, `nuit`, `freq_24h`.

La MDI mesure la réduction d'impureté cumulée dans les arbres et favorise souvent les variables offrant beaucoup de possibilités de coupure. La permutation mesure la baisse du F1 sur le test quand on brouille une variable. Ainsi, `nuit` peut avoir une faible MDI (**0,093**) tout en étant utile aux prédictions, avec une baisse de F1 de **0,193** après permutation. Ces nombres ne sont pas exprimés dans la même unité et ne se comparent pas directement comme deux pourcentages. SHAP global mesure encore autre chose : la moyenne des contributions absolues aux prédictions.

### 3. Quelles contributions LIME sont stables ? Lesquelles changent de signe ? Quelle règle avant de communiquer ?

Le **montant** et **nuit** restent des contributions positives dominantes dans les essais de l'énoncé. Avec 500 voisins, l'ancienneté change de signe selon la graine, de **-0,007 à +0,060** ; avec 2 000 voisins, la fréquence varie encore de **-0,037 à +0,012**. Avant de communiquer une raison, il faut vérifier sa stabilité sur plusieurs graines et tailles de voisinage, ainsi que la fidélité locale de l'explication. Les petites contributions instables ne doivent pas être présentées comme des causes certaines.

### 4. Quelle information a révélé la fuite ? Pourquoi un F1 de 0,93 doit-il alerter ?

La variable `statut_enquete` devient dominante dans l'importance par permutation (**0,754**), alors qu'elle n'est connue qu'après l'enquête. Elle apporte donc une information indisponible au moment réel du paiement et très proche de la cible. Le F1 passe de **0,8636 à 0,9323** : cette hausse brusque doit conduire à vérifier l'origine et la disponibilité temporelle des variables. Un bon score seul ne prouve pas une fuite, mais cette variable et son importance permettent ici de la diagnostiquer.

### 5. Logistique à 0,8593 ou forêt à 0,8636 : laquelle choisir pour bloquer des paiements ?

Je privilégierais la logistique avec `log(montant)` comme premier candidat, car elle offre une explication plus simple pour une perte de F1 limitée à **0,0043**, soit **0,43 point de pourcentage**. Cette décision doit être confirmée sur le rappel, les fausses alertes, la calibration et les performances par groupe : le F1 global ne décrit pas tous les risques. Pour un usage aussi sensible, je prévois un contrôle métier et une procédure de vérification humaine des cas contestés. Le choix de la forêt reste possible si un gain métier réel est démontré et si ses décisions peuvent être expliquées de façon fiable.

### 6. Pourquoi le groupe B subit-il davantage de fausses alertes sans être vu par le modèle ? Quelle métrique d'équité choisir ?

Le groupe B est plus fréquent parmi les comptes récents, et le modèle utilise l'ancienneté. Cette variable agit donc comme un **proxy** du groupe : retirer la colonne de groupe ne supprime pas les différences de traitement. Les références donnent un taux de faux positifs de **2,13 % pour B**, contre **1,08 % pour A**, soit environ **1,97 fois plus** et un écart de **1,05 point de pourcentage**.

Pour étudier le préjudice subi par les clients honnêtes, je choisis en priorité l'écart de **taux de faux positifs**, `FP / (FP + TN)`. Je surveille aussi le rappel par groupe afin de ne pas égaliser les fausses alertes en laissant passer davantage de fraudes. L'égalité des seuls taux d'alerte serait insuffisante ici, puisque les taux réels de fraude diffèrent entre les groupes.

### 7. Comment comparer les explications d'Orange et d'H2O ?

Il faut d'abord utiliser le même dossier, la même classe cible, et identifier le modèle, le prétraitement et la population de référence de chaque explication. Si Orange répartit l'effet de `nuit` sur plusieurs colonnes encodées, il faut regrouper ces contributions pour revenir à la variable métier. Les contributions H2O en log-cotes ne se comparent pas numériquement aux contributions exprimées en probabilité : la probabilité s'obtient par `sigmoïde(biais + somme des contributions)`. Appliquer séparément la sigmoïde à chaque contribution ne produit pas une décomposition additive en probabilité. Si les modèles ou références diffèrent, on compare surtout les variables dominantes et les signes, en précisant ces différences.

### 8. Si la colonne de fuite est renommée `montant_verifie`, quel garde-fou fonctionne encore ? Calculer sa part.

Le garde-fou fondé sur la **concentration de l'importance** ne dépend pas du nom. Avec les valeurs de l'énoncé :

```text
Somme des importances positives = 0,754 + 0,285 + 0,056 + 0,046 + 0,045
                               = 1,186
Part de la première variable    = 0,754 / 1,186
                               ≈ 0,6358 = 63,6 %
```

Cette part dépasse le seuil de **60 %** : le second garde-fou refuse donc le modèle. Ce signal déclenche une investigation ; une forte importance n'est pas, à elle seule, une preuve de fuite.

**Précision sur le code fourni :** le premier garde-fou utilise une liste de variables autorisées, et non seulement une recherche du nom `statut_enquete`. `montant_verifie` serait également rejetée si elle n'est pas ajoutée à cette liste. Le second garde-fou reste utile même si la colonne a été admise à tort.

### 9. Quels éléments permettent de reconstituer la décision dans six mois ?

Il faut conserver la version exacte du modèle, son exécution MLflow, son environnement, le code et les données versionnés, ainsi que le prétraitement et le seuil utilisés. Pour ce dossier, il faut retrouver les valeurs `montant=1800`, `anciennete=30`, `freq_24h=4`, `nuit=1`, le score **0,8899** et la décision, avec un identifiant et une date. L'explication SHAP locale, ses contributions, sa valeur de base, la configuration de l'explainer et la fiche modèle permettent de documenter la justification. Les graphiques globaux et mesures d'équité donnent le contexte, mais ne remplacent pas la trace de la décision individuelle.

## TP 09 - Conteneuriser un modèle avec Docker et le déployer sur Kubernetes

### 1. Quelle différence entre image et conteneur ? Comment prendre en compte une modification de `api/main.py` ?

Une image est un paquet versionné contenant le code, le modèle, les dépendances et la configuration de lancement. Un conteneur est une instance exécutée à partir de cette image, avec son propre état d'exécution. Dans le TP, le code est copié dans l'image : modifier le fichier sur le poste ne modifie donc pas le conteneur existant. Il faut reconstruire l'image, puis recréer le conteneur ; dans Kubernetes, il faut aussi rendre la nouvelle image disponible au cluster et mettre à jour le Deployment.

### 2. Pourquoi utiliser `==` dans `requirements.txt` ? Quel risque avec scikit-learn sans version ?

`==` impose la version indiquée d'une dépendance au lieu d'installer une version différente lors d'une reconstruction ultérieure. L'énoncé indique que le modèle a été entraîné avec **scikit-learn 1.9.1** : charger son fichier sérialisé dans une autre version peut provoquer une incompatibilité, une erreur ou un changement de comportement. Le chargement doit donc utiliser l'environnement validé à l'entraînement. Pour reproduire tout l'environnement, il faut également maîtriser les dépendances transitives et l'image de base.

### 3. Quelles sont les deux durées de reconstruction et pourquoi cet écart ?

Les **références de l'énoncé** sont **0,6 s** avec le bon ordre et **50,3 s** avec le mauvais ordre, soit un rapport d'environ **83,8**.

Avec `COPY requirements.txt` puis `RUN pip install`, la modification de `api/main.py` ne change pas les couches d'installation des dépendances : Docker les réutilise. Avec `COPY . .` avant l'installation, chaque changement de code invalide cette couche et les couches suivantes ; les dépendances sont réinstallées. La reconstruction est donc beaucoup plus longue.

### 4. Quelle différence entre `RUN` et `CMD` ? Pourquoi `0.0.0.0` ? `EXPOSE` suffit-il ?

`RUN` exécute une commande pendant la construction de l'image, par exemple l'installation des dépendances. `CMD` définit la commande de démarrage par défaut du conteneur. `--host 0.0.0.0` fait écouter le serveur sur toutes les interfaces du conteneur ; une écoute sur `127.0.0.1` resterait limitée à sa boucle locale. `EXPOSE 8000` documente le port mais ne le publie pas : avec Docker, il faut par exemple `-p 8000:8000` ; avec Kubernetes, il faut un mode d'accès approprié, tel qu'un Service avec un tunnel `port-forward` dans le TP.

### 5. Quels rôles jouent Deployment, Service et `app: fraude-api` ? Et si le selector utilise `app: fraude` ?

Le **Deployment** déclare le nombre de réplicas, leur image et la stratégie de mise à jour ; il permet de maintenir l'état souhaité et de remplacer les pods disparus. Le **Service** fournit une adresse stable et dirige les connexions vers les pods correspondant à son sélecteur. L'étiquette `app: fraude-api` relie les pods au sélecteur du Service. Si celui-ci cherche `app: fraude` et qu'aucun pod prêt ne porte cette étiquette, il n'a aucun backend disponible : l'API n'est plus joignable par ce Service.

### 6. Pourquoi les pods passent-ils de `0/1` à `1/1` ? Que risquerait-on sans `readinessProbe` avec la version 2.1 ?

`0/1` signifie qu'aucun des conteneurs attendus dans ce pod n'est encore prêt ; `1/1` signifie que le conteneur est prêt. Le processus démarre et charge le modèle avant que `/health` réponde correctement à la sonde. La version 2.1 plante au démarrage : elle ne devient pas prête, et les anciens pods continuent de servir. Sans sonde de disponibilité, Kubernetes pourrait considérer trop tôt un conteneur démarré comme prêt, lui envoyer du trafic et réduire les anciens réplicas, avec un risque d'erreurs pendant le déploiement.

### 7. Combien d'erreurs pendant la mise à jour ? À quoi sert `preStop` ?

La mesure de préparation publiée dans l'énoncé est de **538 requêtes et 0 erreur** avec `preStop`. Le même énoncé rapporte **7 erreurs sur 533 requêtes** lors d'un essai sans cette ligne.

Le hook `preStop` exécute ici `sleep 5` avant l'arrêt du processus. Ce délai laisse le temps aux changements de routage de se propager et aux requêtes en cours d'aboutir avant l'arrêt gracieux. Il réduit les erreurs de transition, sans constituer à lui seul une garantie universelle d'absence de coupure.

### 8. Tableau « avantage / mesure obtenue » : cohérence, portabilité et évolutivité.

| Avantage | Observation ou mesure de référence dans l'énoncé |
|---|---|
| Cohérence | Le dossier de Mme Benali donne une probabilité de **0,8899** en local, dans Docker et dans Kubernetes. |
| Portabilité | `docker save` puis `docker load` conservent l'identifiant de l'image ; l'archive de référence fait environ **219 Mo**. Le transfert conserve l'environnement logiciel, sous réserve d'une plateforme compatible. |
| Répartition | Avec 2 pods, le client reçoit **67 réponses de chacun**, sans erreur dans l'exemple fourni. |
| Évolutivité | Après passage de **2 à 4 pods**, les réponses proviennent des 4 pods, sans erreur dans la sortie fournie. Cela démontre la distribution, sans mesurer à lui seul le débit maximal. |
| Auto-réparation | Après suppression d'un pod, Kubernetes en crée un nouveau pour rétablir les **4 réplicas** attendus. |

## TP 10 - Construire, déployer et sécuriser l'API REST du modèle

### 1. Pour `montant=abc`, pourquoi la réponse 422 de FastAPI aide-t-elle davantage que la réponse 500 de Flask ?

Dans les implémentations comparées, le **422** indique que la requête contient une donnée non conforme et précise le champ concerné. Le développeur client peut corriger `montant`, qui doit être numérique. Un **500** indique une erreur interne du serveur et ne décrit pas correctement cette erreur de saisie. Ce comportement vient des validations mises en place : Flask peut lui aussi être programmé pour retourner une erreur client explicite.

### 2. Quelle différence entre 404, 405 et 422 ?

| Code | Sens dans le TP | Exemple |
|---|---|---|
| 404 | La ressource demandée n'existe pas. | Appeler une route inconnue. |
| 405 | La route existe, mais la méthode HTTP n'est pas autorisée. | Faire un `GET` sur une route prévue pour `POST`. |
| 422 | La route et la méthode conviennent, mais les données ne respectent pas le schéma. | Envoyer `montant="abc"`, un montant négatif ou un champ obligatoire absent. |

### 3. Quelles médianes et quel rapport ? Pourquoi les cinq tests passent-ils avec `main_lent.py` ? Quel test manque ?

Les **références de l'énoncé** pour 200 requêtes avec un client sont :

| Version | Médiane | Débit de référence |
|---|---:|---:|
| Modèle chargé une seule fois | 21,5 ms | 47 req/s |
| Modèle rechargé à chaque appel | 82,1 ms | 12 req/s |

Le rapport des médianes vaut **82,1 / 21,5 ≈ 3,82** : le rechargement rend les appels environ 3,8 fois plus lents dans cet essai. Les tests fonctionnels passent, car le résultat et les validations restent corrects ; ils ne vérifient pas le temps de réponse. Un test de performance ou de charge, avec un seuil de latence médiane ou p95 dans un environnement défini, aurait détecté cette régression.

### 4. Quels débits avec un et deux processus ? La limite de 60 requêtes/minute reste-t-elle exacte ?

L'énoncé donne **27 req/s avec un processus** et **83 req/s avec deux processus**, pour 400 requêtes et 20 clients, soit un gain d'environ **3,07** dans cet essai. Ces chiffres sont des références dépendantes de la machine.

La limite globale n'est plus garantie : le compteur du TP est en mémoire et chaque processus possède le sien. Avec deux processus, une même clé peut consommer le quota de chacun, jusqu'à environ **120 requêtes par minute** selon la répartition ; le compteur est aussi réinitialisé au redémarrage. Pour imposer une limite commune, il faut une passerelle ou un stockage partagé, avec une mise à jour atomique des compteurs.

### 5. Une clé aléatoire de 43 caractères aurait-elle été protégée en HTTP ? Que combiner ?

Non. La longueur et l'aléa rendent la clé difficile à deviner, mais ne la chiffrent pas pendant son transport. Un observateur du trafic HTTP peut lire une clé longue comme une clé courte. Il faut combiner **un secret robuste et une authentification correcte** avec **HTTPS**, en vérifiant le certificat du serveur. La clé doit aussi pouvoir être révoquée et renouvelée.

### 6. Comment empêcher des millions d'essais de clés rejetées avant le limiteur ?

Il faut ajouter une limitation **avant l'authentification**, par exemple dans une passerelle ou un middleware qui compte aussi les échecs 401 par adresse source et par fenêtre de temps. Une temporisation progressive, des blocages temporaires et une alerte sur les séries d'échecs complètent cette protection. Le quota par clé authentifiée reste utile, mais ne protège pas les tentatives qui n'atteignent jamais cette étape. Les compteurs doivent être communs aux différents processus et réplicas.

### 7. Pourquoi `.env` est-il dans `.gitignore` et `.dockerignore` ? Où placer la clé en production ?

`.gitignore` évite d'ajouter le fichier au dépôt et à son historique, tandis que `.dockerignore` l'exclut du contexte de construction pour éviter qu'il soit copié dans l'image. Les deux protections couvrent des chemins de diffusion différents. En production, la clé doit être fournie à l'exécution depuis un gestionnaire de secrets ou un mécanisme de secrets de l'infrastructure, avec des accès restreints. Si elle a déjà été publiée, l'ajouter aux fichiers d'exclusion ne suffit pas : il faut la révoquer et la remplacer.

### 8. Pourquoi une probabilité pour `nuit=7` est-elle plus dangereuse qu'une erreur 500 ?

`nuit=7` ne respecte pas le domaine métier `{0,1}`, mais un modèle peut quand même calculer une sortie numérique. Une réponse réussie et plausible masque alors l'invalidité de l'entrée et peut conduire à une décision financière injustifiée. Une erreur 500 est visible comme un échec ; cette prédiction erronée peut passer inaperçue. L'API doit refuser l'entrée avant l'inférence, avec un message de validation explicite.

### 9. Quelles pratiques relèvent du code et lesquelles du déploiement ?

| Pratique | Partie assurée par le code | Partie assurée par le déploiement |
|---|---|---|
| 1. HTTPS | Configuration des URL clientes et vérification des certificats. | Terminaison TLS, certificats, renouvellement et restriction des accès HTTP. |
| 2. Clé d'API | Lecture de l'en-tête, comparaison et refus des clés invalides. | Distribution, rotation et contrôle d'accès aux secrets. |
| 3. Secrets | Lecture à l'exécution, absence de valeur secrète dans le code et les logs. | Gestionnaire de secrets, injection et exclusion de l'image et du dépôt. |
| 4. Validation | Schémas, types, bornes et refus des champs inconnus. | Limites complémentaires sur la taille des requêtes à l'entrée du service. |
| 5. Limite de débit | Règles de quota et réponses 429 si le limiteur est dans l'API. | Passerelle ou compteurs partagés entre processus et réplicas. |
| 6. Erreurs discrètes | Messages maîtrisés et traitement des exceptions. | Mode debug désactivé et accès restreint aux traces internes. |
| 7. Sans privilèges | Ne pas exiger des droits élevés pour fonctionner. | Utilisateur non privilégié dans le conteneur et permissions des fichiers. |
| 8. Journal | Événements utiles, identifiant de requête et absence de secrets ou de données personnelles inutiles. | Collecte, accès, conservation et surveillance des journaux. |

Certaines pratiques exigent donc une coopération entre l'application et son environnement d'exécution.

## TP 11 - Applications web et mobile : Flask, Django, Flutter ou React Native

### 1. Pourquoi Flask v1 donne-t-il un verdict pour un montant de -5 ? Où vérifier les données ?

Le modèle a appris une relation numérique et ne connaît pas automatiquement les règles métier. Une fois le montant négatif converti en nombre, il peut traverser les arbres et produire une probabilité. Les données sont maintenant vérifiées dans le formulaire Flask et son traitement serveur, dans les formulaires Django, dans l'application mobile pour guider la saisie, et surtout dans le schéma Pydantic de l'API pour les parcours qui l'appellent. Les contrôles côté interface améliorent l'expérience, mais ne remplacent jamais les contrôles du serveur.

### 2. Comparer le chargement de `model.pkl` dans Flask et l'appel API dans Django lors d'une nouvelle version.

| Aspect | Flask charge directement `model.pkl` | Django appelle l'API |
|---|---|---|
| Mise à jour | Remplacer le modèle et recharger ou redémarrer chaque instance du site. | Mettre à jour le service d'inférence central. |
| Dépendances | Le site embarque les bibliothèques du modèle et doit rester compatible avec le fichier. | Le site dépend du contrat HTTP ; les bibliothèques ML restent côté API. |
| Cohérence | Risque de versions différentes entre plusieurs sites ou instances. | Les clients utilisent le service central et la version qu'il expose. |
| Contraintes | Pas d'appel réseau d'inférence, mais déploiement du modèle couplé au site. | Appel réseau à gérer : délai d'attente, indisponibilité et erreurs. |

Si le contrat de l'API reste compatible, Django n'a pas besoin d'être modifié lors d'un simple changement de modèle.

### 3. À quoi servent les fichiers Django ? Que conserve sa base en plus du journal API ?

| Fichier | Rôle |
|---|---|
| `models.py` | Déclare la structure persistée, notamment le modèle `Verification`. |
| `forms.py` | Décrit les champs du formulaire et valide les valeurs saisies. |
| `views.py` | Traite la requête web, appelle l'API, gère les erreurs et prépare la réponse ou l'enregistrement. |
| `urls.py` | Associe les chemins URL aux vues. |
| `admin.py` | Configure la consultation des vérifications dans l'administration Django. |

La base du TP conserve la date, les quatre entrées métier, la probabilité, le verdict et l'identifiant de requête. Le journal de l'API conserve notamment cet identifiant, la version du modèle, la probabilité et la durée, sans recopier les données du dossier. La base permet de consulter l'historique métier ; le journal facilite le diagnostic technique. L'identifiant commun relie les deux traces sans multiplier les données sensibles dans les logs.

### 4. Pourquoi CORS est-il nécessaire dans le navigateur, mais pas pour Django ou une application native ? Que faire pour le port 8090 ?

Le navigateur applique la politique de même origine : le protocole, l'hôte et le port définissent une origine. Une page sur `http://localhost:8081` ou `:8082` appelle une API sur un autre port ; l'API doit donc autoriser explicitement cette origine avec CORS. L'appel effectué par le serveur Django et celui d'une application native ne sont pas soumis à cette politique du navigateur. Pour une nouvelle page sur le port 8090, on ajoute son origine exacte, par exemple `http://localhost:8090`, dans `ORIGINES_WEB`, puis on recharge la configuration de l'API. CORS ne remplace pas l'authentification.

### 5. Que désigne `localhost` dans l'émulateur ? Pourquoi `10.0.2.2` échoue-t-il dans Chrome ? Comment utiliser `kIsWeb` et un vrai téléphone ?

Dans l'émulateur Android, `localhost` désigne l'émulateur lui-même. Avec l'émulateur Android standard du TP, `10.0.2.2` est l'adresse spéciale permettant de joindre la boucle locale du poste hôte. Cette adresse n'a pas ce rôle dans Chrome sur le poste, qui utilise `localhost` pour joindre l'API locale. En Flutter, `kIsWeb` permet de sélectionner l'adresse correspondant à l'exécution web ou Android. Sur un téléphone réel connecté au même réseau, on utilise l'adresse locale du poste, par exemple `http://192.168.1.20:8000`, avec un serveur accessible sur le réseau et un pare-feu correctement configuré.

### 6. Pourquoi tester la couche service avant l'écran ? Que se passerait-il au cas 5 sans délai d'attente ?

La couche service concentre la construction des requêtes, l'authentification, le décodage et la traduction des erreurs. La tester séparément permet de vérifier le contrat avant d'ajouter les interactions de l'écran : résultat normal, entrée invalide, mauvaise clé, connexion refusée et serveur qui accepte la connexion sans répondre. Au cas 5, sans délai explicite, l'appel pourrait rester bloqué longtemps et maintenir l'écran en chargement. Un timeout borne l'attente et permet d'afficher une erreur compréhensible, puis de réessayer.

### 7. Quels sont les quatre états de l'écran ? Pourquoi désactiver le bouton pendant l'appel ?

Les quatre états sont **initial/saisie**, **chargement**, **succès avec résultat** et **erreur**. Le bouton est désactivé pendant le chargement pour empêcher les doubles soumissions, les appels concurrents inutiles et les résultats affichés dans un ordre incohérent. Il redevient disponible lorsque l'appel se termine, avec succès ou en erreur.

### 8. Pourquoi le passage d'uvicorn à un conteneur ne demande-t-il pas de modifier les applications ?

Le conteneur expose le même contrat HTTP : routes, méthodes, en-têtes, schémas JSON et codes de réponse. Le port publié et la configuration maintiennent une adresse accessible aux clients, tandis que la même clé et les origines CORS autorisées sont fournies à l'API. Les applications dépendent de ce contrat et de cette adresse, pas de la façon dont le serveur est lancé. La conteneurisation change donc le déploiement sans changer l'interface consommée.

### 9. Quand la clé reste-t-elle secrète ? Que prévoir pour une application grand public ?

La clé reste côté serveur lorsque Django la lit depuis son `.env` et effectue lui-même l'appel à l'API : le navigateur ne reçoit pas cette clé. Une clé embarquée dans une application mobile, ou dans sa version web, peut être extraite du paquet ou du code livré ; elle ne doit pas être considérée comme un secret partagé fiable. Pour une application grand public, il faut une authentification des utilisateurs, des jetons à durée courte et des droits limités, une gestion de révocation et des quotas. Une passerelle ou un serveur intermédiaire peut conserver les secrets d'accès au service interne.

### 10. Que changer avant publication pour remplacer le HTTP en clair ?

Côté API, il faut exposer une URL **HTTPS** avec un certificat valide et une configuration TLS adaptée, directement ou via une passerelle. Côté application, il faut utiliser cette URL de production, retirer les exceptions de développement autorisant le HTTP en clair et conserver la vérification des certificats. Il faut également remplacer les clés de démonstration et éviter toute configuration qui ignore les erreurs de certificat. L'application publiée doit alors échanger avec l'API via une connexion chiffrée et authentifiée.
