# Analyse de corrélation — Couple arbres de transmission

Application de bureau **100 % locale** (PyQt5, aucun serveur web) qui compare une
**mesure de couple embarquée** à une **référence banc** sur arbres de transmission,
et produit les éléments attendus dans un rapport de stage d'ingénieur :

* les métriques de **concordance** (Bland & Altman) : biais, σd, limites d'accord ;
* les métriques de la **caractéristique statique** : pente `a`, ordonnée `b` ;
* une **figure à deux sous-graphiques** : régression + Bland-Altman ;
* une **zone de texte** dans l'interface, dont les valeurs se recopient
  directement dans le tableau du rapport (bloc « tabulé » prêt à coller).

Aucune donnée ne quitte le poste de travail.

---

## 1. Installation

```bash
pip install pyqt5 asammdf matplotlib pandas scipy
```

ou, de façon équivalente :

```bash
pip install -r requirements.txt
```

Vérification de l'installation, sans ouvrir l'interface (génère un jeu de
données de démonstration, enchaîne les 4 types d'analyse × 3 régressions, écrit
un aperçu PNG) :

```bash
python analyse_couple_correlation.py --selftest
```

## 2. Lancement

```bash
python analyse_couple_correlation.py            # interface vide
python analyse_couple_correlation.py --demo     # interface + jeu de démonstration
python analyse_couple_correlation.py essai1.mf4 essai2.mf4   # fichiers pré-chargés
```

## 3. Mode d'emploi

1. **Sélectionner les fichiers d'acquisition** — `.mf4`, `.mdf`, `.mdf4`, `.dat`
   (via `asammdf`) et `.csv`, `.txt`, `.tsv` (via `pandas`). Plusieurs fichiers
   peuvent être sélectionnés : ils sont concaténés après synchronisation.
2. **Renseigner le mapping des signaux** — quatre champs libres :
   | Champ | Exemple |
   |---|---|
   | Référence voie gauche | `CRoue_Gene_G` |
   | Référence voie droite | `CRoue_Gene_D` |
   | Mesure embarquée voie gauche | `CRoue_Trans_G` |
   | Mesure embarquée voie droite | `CRoue_Trans_D` |

   Dès que des fichiers sont sélectionnés, l'application inventorie les signaux
   présents : les champs proposent une **complétion automatique** et sont
   **pré-remplis** lorsque les noms suivent une convention reconnaissable
   (`…_Gene_G` / `…_Trans_D`, `ref`/`banc`, `gauche`/`droite`, `left`/`right`).
   Les noms saisis sont ensuite persistés d'une session à l'autre.
3. **Choisir le type d'analyse** :
   * **Voie Gauche** — `CRoue_Trans_G` en fonction de `CRoue_Gene_G` ;
   * **Voie Droite** — idem côté droit ;
   * **Essieu Complet (Somme G+D)** — les voies gauche et droite sont **sommées
     après synchronisation temporelle**, puis la somme mesurée est comparée à la
     somme de référence ;
   * **Symétrie (Mesure G vs Mesure D)** — compare les deux mesures embarquées
     entre elles (axe X = voie gauche, axe Y = voie droite) ; utile pour juger
     du déséquilibre gauche/droite sans référence banc.
4. **Choisir la régression** (voir §5) et, si besoin, le pas de
   rééchantillonnage et le filtre de couple bas.
5. **Générer l'Analyse** (ou `Ctrl+Entrée`). Le calcul s'exécute dans un thread
   séparé : l'interface reste réactive sur des fichiers volumineux.

Boutons d'export : **copier les résultats**, **exporter le rapport** (`.txt`),
**exporter la figure** (PNG/PDF/SVG à 300 dpi) et **exporter les points
synchronisés** (`.csv`, séparateur `;` et virgule décimale, exploitable
directement dans Excel).

## 4. Traitement des données

* **Lecture** — `asammdf` pour les MDF/MF4 ; en cas d'occurrences multiples d'un
  même nom de canal, la première est retenue et l'événement est journalisé. Pour
  les CSV, le séparateur est détecté automatiquement (`,` `;` tabulation), la
  virgule décimale et les lignes d'unités sous l'en-tête sont gérées, et la
  colonne de temps est reconnue par son nom (`Time`, `Temps`, `t`, `timestamps`…
  avec conversion ms → s si l'en-tête le précise).
* **Signal absent** — l'analyse s'arrête sur un message explicite nommant le
  fichier et proposant les noms de canaux les plus proches.
* **Synchronisation** — tous les signaux sont projetés par interpolation
  linéaire sur une **base de temps commune** couvrant l'intersection temporelle
  des voies (pas réglable ; « Automatique » reprend le pas le plus fin des
  signaux). Les signaux du banc et de la mesure embarquée peuvent donc avoir des
  fréquences d'échantillonnage différentes.
* **Nettoyage** — valeurs `NaN` et `±inf` supprimées, horodatages dupliqués ou
  non monotones corrigés, et **trous d'acquisition** (interruption supérieure à
  10 fois le pas médian du signal) neutralisés plutôt que comblés par
  interpolation.
* **Concaténation** — chaque fichier est synchronisé séparément, puis les
  fichiers sont concaténés (une colonne `fichier` et un temps cumulé sont
  conservés dans l'export CSV).
* **Somme G + D** — réalisée **après** la synchronisation temporelle, jamais sur
  les signaux bruts.
* **Filtre optionnel** — « Exclure |référence| < X N·m » écarte les points à
  couple quasi nul (roue non chargée), qui gonflent artificiellement la
  dispersion relative. Désactivé par défaut.

## 5. Calculs statistiques

Avec `d = Mesure − Référence` et `n` le nombre de points exploitables :

| Grandeur | Définition |
|---|---|
| **Biais** (N·m) | moyenne des différences `d̄` |
| **σd** (N·m) | écart-type des différences (`ddof = 1`) |
| **LoA** (N·m) | limites d'accord `d̄ ± 1,96 σd`, bornes supérieure et inférieure affichées séparément |
| **IC 95 % du biais** | `d̄ ± t₀,₉₇₅ · σd/√n` |
| **IC 95 % des LoA** | `LoA ± t₀,₉₇₅ · σd · √(1/n + 1,96²/(2(n−1)))` |
| **Pente `a`** | coefficient directeur de `Mesure = a · Référence + b` |
| **Ordonnée `b`** (N·m) | ordonnée à l'origine de la même régression |

Complétées par : pourcentage de points dans les LoA, biais rapporté à l'étendue
de la référence, RMSE, MAE, erreur absolue maximale, coefficients `r` et `R²`.

Trois méthodes de régression sont proposées :

* **Deming** *(par défaut)* — tient compte des erreurs de mesure sur **les deux
  axes**, ce qui est le cas ici (le banc n'est pas exempt d'incertitude). Le
  rapport des variances d'erreur est pris à `λ = 1` (incertitudes comparables) ;
  les intervalles de confiance sont obtenus par **jackknife** (méthode de
  Linnet), calculé en O(n) via les moments.
* **Passing-Bablok** — non paramétrique (médiane des pentes deux à deux),
  insensible aux points aberrants et à la distribution des erreurs. L'algorithme
  étant en O(n²), au-delà de 2 000 points un sous-échantillon aléatoire
  **reproductible** (graine fixe) est utilisé, ce qui est signalé dans le
  rapport.
* **OLS** — moindres carrés classiques (`scipy.stats.linregress`), fournis à
  titre de comparaison ; ils sont de toute façon rappelés dans le rapport.

Si une méthode échoue (données dégénérées), le repli sur l'OLS est automatique
et mentionné dans le journal de traitement.

## 6. Graphiques

La figure comporte les deux sous-graphiques côte à côte.

**Graphique 1 — Régression (caractéristique statique)**
axe X : couple de référence ; axe Y : couple mesuré ; nuage de points
(`alpha = 0,3`), **première bissectrice `y = x` en pointillés** (accord parfait)
et **droite de régression `y = a·x + b`** en trait plein coloré, avec un encart
rappelant `a`, `b` et `R²`. Le repère est orthonormé pour que l'écart à la
bissectrice se lise sans biais visuel.

**Graphique 2 — Bland-Altman**
axe X : moyenne des deux mesures ; axe Y : différence `Mesure − Référence` ;
nuage de points (`alpha = 0,3`), **ligne continue** pour le biais, **lignes
pointillées** pour les deux limites d'accord, et **zones ombrées
(`fill_between`)** pour les intervalles de confiance à 95 % du biais et des LoA.
Les trois niveaux sont étiquetés directement avec leur valeur.

La palette (bleu / orange / aqua) est vérifiée pour les déficiences de vision
des couleurs ; les lignes se distinguent aussi par leur style et leurs
étiquettes, jamais par la couleur seule. Au-delà de 30 000 points, les nuages
sont décimés **pour l'affichage seulement** — les statistiques restent calculées
sur la totalité des points, et la figure le précise.

## 7. Sortie texte

La zone de résultats est structurée en quatre parties : contexte de l'essai,
concordance Bland-Altman, caractéristique statique, puis un **tableau de synthèse
tabulé**. Ce dernier se colle dans Word puis se convertit en tableau
(« Insertion → Tableau → Convertir le texte en tableau », séparateur : tabulation) :

```
Configuration   n   Biais (N·m)  σd (N·m)  LoA inf. (N·m)  LoA sup. (N·m)  Pente a  Ordonnée b (N·m)  R²
Essieu Complet  20999  3.52      10.52     -17.09          24.13           1.0074   0.64              0.9998
```

Un journal de traitement liste enfin tout ce qui a été fait sur les données
(points écartés, occurrences multiples, replis de méthode…), à joindre au
rapport pour la traçabilité.

## 8. Fichiers du dépôt

| Fichier | Rôle |
|---|---|
| `analyse_couple_correlation.py` | l'application complète (interface, traitement, statistiques, tracés) |
| `requirements.txt` | dépendances |
| `README.md` | ce document |
