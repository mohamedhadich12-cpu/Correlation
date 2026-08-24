#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 Analyse de corrélation des mesures de couple sur arbres de transmission
===============================================================================

Application de bureau (PyQt5, 100 % locale, aucun serveur web) destinée à
comparer une **mesure embarquée** de couple roue à une **référence banc**.

Elle produit, pour un rapport de stage d'ingénieur :

  * les métriques de concordance (Bland-Altman) : biais, sigma_d, limites
    d'accord (LoA) et leurs intervalles de confiance à 95 % ;
  * les métriques de la caractéristique statique : pente ``a`` et ordonnée à
    l'origine ``b`` (régression de Deming, de Passing-Bablok ou OLS) ;
  * une figure à deux sous-graphiques : régression + Bland-Altman.

Formats d'acquisition acceptés : ``.mf4`` / ``.mdf`` / ``.dat`` (via ``asammdf``)
et ``.csv`` / ``.txt`` (via ``pandas``).

-------------------------------------------------------------------------------
 Installation des dépendances
-------------------------------------------------------------------------------

    pip install pyqt5 asammdf matplotlib pandas scipy

-------------------------------------------------------------------------------
 Utilisation
-------------------------------------------------------------------------------

    python analyse_couple_correlation.py              # lance l'interface
    python analyse_couple_correlation.py --demo       # interface + jeu d'essai
    python analyse_couple_correlation.py --selftest   # vérification sans GUI

===============================================================================
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import traceback
from dataclasses import dataclass, field
from difflib import get_close_matches
from typing import Dict, List, Optional, Sequence, Tuple

# Le binding Qt doit être choisi avant que matplotlib ne charge son backend.
os.environ.setdefault("QT_API", "pyqt5")

# --------------------------------------------------------------------------- #
#  Vérification des dépendances (message explicite plutôt qu'un traceback)     #
# --------------------------------------------------------------------------- #
_MISSING: List[str] = []

try:
    import numpy as np
except ImportError:  # pragma: no cover
    _MISSING.append("numpy")

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    _MISSING.append("pandas")

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover
    _MISSING.append("scipy")

try:
    import matplotlib
    from matplotlib.figure import Figure
except ImportError:  # pragma: no cover
    _MISSING.append("matplotlib")

try:
    from PyQt5 import QtCore, QtGui, QtWidgets
except ImportError:  # pragma: no cover
    _MISSING.append("pyqt5")

if _MISSING:  # pragma: no cover
    sys.stderr.write(
        "\n[ERREUR] Modules Python manquants : {}\n"
        "         Installez les dependances avec la commande :\n\n"
        "             pip install pyqt5 asammdf matplotlib pandas scipy\n\n".format(
            ", ".join(sorted(_MISSING))
        )
    )
    raise SystemExit(2)

# asammdf est optionnel : il n'est indispensable que pour les fichiers MDF/MF4.
try:
    from asammdf import MDF

    HAVE_ASAMMDF = True
    ASAMMDF_ERROR = ""
except Exception as _exc:  # pragma: no cover - dépend de l'installation
    MDF = None  # type: ignore[assignment]
    HAVE_ASAMMDF = False
    ASAMMDF_ERROR = str(_exc)


# --------------------------------------------------------------------------- #
#  Constantes générales                                                        #
# --------------------------------------------------------------------------- #
APP_NAME = "Analyse Correlation Couple"
APP_TITLE = "Analyse de corrélation — Couple arbres de transmission"
APP_VERSION = "1.0"
ORG_NAME = "EssaisTransmission"

DEFAULT_UNIT = "N·m"
Z95 = 1.959963984540054          # quantile normal à 97,5 %
DEFAULT_RASTER = 0.01            # 100 Hz : base de temps commune par défaut
MIN_RASTER = 1e-4
MAX_RASTER = 1.0
MAX_SAMPLES = 6_000_000          # garde-fou mémoire au rééchantillonnage
GAP_FACTOR = 10.0                # trou temporel = 10 x le pas médian du signal
PB_MAX_POINTS = 2000             # Passing-Bablok : O(n²) -> sous-échantillonnage
PLOT_MAX_POINTS = 30_000         # décimation du nuage de points (affichage seul)

# Palette validée (contraste + daltonisme) — voir README, section "Graphiques".
C_POINTS = "#2a78d6"             # nuage de points          (bleu)
C_MODEL = "#eb6834"              # modèle : régression / biais (orange)
C_LIMITS = "#1baf7a"             # limites d'accord         (aqua)
C_REFERENCE = "#52514e"          # droite y = x, zéro       (gris neutre)
C_SURFACE = "#fcfcfb"            # fond de figure
C_INK = "#0b0b0b"                # texte principal
C_INK_SOFT = "#52514e"           # texte secondaire
C_GRID = "#d8d7d2"               # grille discrète

# Rôles de signaux manipulés par l'application.
ROLE_REF_G = "ref_g"
ROLE_REF_D = "ref_d"
ROLE_MES_G = "mes_g"
ROLE_MES_D = "mes_d"

ROLE_LABELS: Dict[str, str] = {
    ROLE_REF_G: "Référence voie gauche",
    ROLE_REF_D: "Référence voie droite",
    ROLE_MES_G: "Mesure embarquée voie gauche",
    ROLE_MES_D: "Mesure embarquée voie droite",
}

ROLE_PLACEHOLDERS: Dict[str, str] = {
    ROLE_REF_G: "CRoue_Gene_G",
    ROLE_REF_D: "CRoue_Gene_D",
    ROLE_MES_G: "CRoue_Trans_G",
    ROLE_MES_D: "CRoue_Trans_D",
}

MDF_EXTENSIONS = (".mf4", ".mdf", ".mdf4", ".dat")
CSV_EXTENSIONS = (".csv", ".txt", ".tsv")

TIME_COLUMN_CANDIDATES = (
    "time", "times", "timestamp", "timestamps", "temps", "t", "zeit",
    "time_s", "abs_time", "seconds", "sec",
)


class DataError(Exception):
    """Erreur « métier » : fichier illisible, signal absent, données vides…

    Ces erreurs sont destinées à être montrées telles quelles à l'utilisateur.
    """


# --------------------------------------------------------------------------- #
#  Modes d'analyse                                                             #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AnalysisMode:
    """Décrit ce qui est porté par l'axe X (référence) et l'axe Y (mesure)."""

    key: str
    label: str
    roles: Tuple[str, ...]        # signaux à charger
    ref_roles: Tuple[str, ...]    # signaux sommés pour l'axe X
    mes_roles: Tuple[str, ...]    # signaux sommés pour l'axe Y
    ref_title: str                # libellé de l'axe X
    mes_title: str                # libellé de l'axe Y


MODES: Tuple[AnalysisMode, ...] = (
    AnalysisMode(
        key="gauche",
        label="Voie Gauche",
        roles=(ROLE_REF_G, ROLE_MES_G),
        ref_roles=(ROLE_REF_G,),
        mes_roles=(ROLE_MES_G,),
        ref_title="Couple de référence — voie gauche",
        mes_title="Couple mesuré (embarqué) — voie gauche",
    ),
    AnalysisMode(
        key="droite",
        label="Voie Droite",
        roles=(ROLE_REF_D, ROLE_MES_D),
        ref_roles=(ROLE_REF_D,),
        mes_roles=(ROLE_MES_D,),
        ref_title="Couple de référence — voie droite",
        mes_title="Couple mesuré (embarqué) — voie droite",
    ),
    AnalysisMode(
        key="essieu",
        label="Essieu Complet (Somme G+D)",
        roles=(ROLE_REF_G, ROLE_REF_D, ROLE_MES_G, ROLE_MES_D),
        ref_roles=(ROLE_REF_G, ROLE_REF_D),
        mes_roles=(ROLE_MES_G, ROLE_MES_D),
        ref_title="Couple de référence — essieu (G + D)",
        mes_title="Couple mesuré (embarqué) — essieu (G + D)",
    ),
    AnalysisMode(
        key="symetrie",
        label="Symétrie (Mesure G vs Mesure D)",
        roles=(ROLE_MES_G, ROLE_MES_D),
        ref_roles=(ROLE_MES_G,),
        mes_roles=(ROLE_MES_D,),
        ref_title="Couple mesuré (embarqué) — voie gauche",
        mes_title="Couple mesuré (embarqué) — voie droite",
    ),
)

MODES_BY_KEY: Dict[str, AnalysisMode] = {m.key: m for m in MODES}

REGRESSION_METHODS = ("Deming", "Passing-Bablok", "OLS (moindres carrés)")


# =========================================================================== #
#                                                                             #
#   1.  LECTURE ET SYNCHRONISATION DES FICHIERS D'ACQUISITION                 #
#                                                                             #
# =========================================================================== #
@dataclass
class RawSignal:
    """Un signal brut, tel qu'il sort du fichier d'acquisition."""

    name: str
    time: np.ndarray
    values: np.ndarray
    unit: str = ""
    source: str = ""

    @property
    def median_dt(self) -> float:
        """Pas d'échantillonnage médian du signal (s)."""
        if self.time.size < 2:
            return float("nan")
        return float(np.median(np.diff(self.time)))


def _clean_time_series(time: np.ndarray, values: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Nettoie un couple (temps, valeurs) : NaN/inf, tri, horodatages dupliqués."""
    time = np.asarray(time, dtype=float).ravel()
    values = np.asarray(values, dtype=float).ravel()

    size = min(time.size, values.size)
    if size == 0:
        raise DataError("Le signal « {} » ne contient aucun échantillon.".format(name))
    time, values = time[:size], values[:size]

    finite = np.isfinite(time) & np.isfinite(values)
    if not finite.any():
        raise DataError(
            "Le signal « {} » ne contient que des valeurs invalides (NaN/inf).".format(name)
        )
    time, values = time[finite], values[finite]

    # np.interp exige une base de temps strictement croissante.
    order = np.argsort(time, kind="stable")
    time, values = time[order], values[order]
    keep = np.ones(time.size, dtype=bool)
    if time.size > 1:
        keep[1:] = np.diff(time) > 0
    return time[keep], values[keep]


def _resolve_name(wanted: str, available: Sequence[str], source: str) -> str:
    """Retrouve un signal dans un fichier : exact, puis insensible à la casse.

    Lève une ``DataError`` détaillée (avec suggestions) si le signal est absent :
    c'est le cas d'erreur le plus fréquent en exploitation.
    """
    wanted = wanted.strip()
    if not wanted:
        raise DataError("Nom de signal vide.")
    if wanted in available:
        return wanted

    lowered = {str(name).strip().lower(): name for name in available}
    key = wanted.lower()
    if key in lowered:
        return lowered[key]

    suggestions = get_close_matches(wanted, [str(a) for a in available], n=5, cutoff=0.5)
    message = "Signal « {} » introuvable dans {}.".format(wanted, source)
    if suggestions:
        message += "\nSignaux au nom proche : " + ", ".join(suggestions)
    else:
        message += "\nLe fichier contient {} signaux (voir la liste déroulante " \
                   "de complétion des champs).".format(len(available))
    raise DataError(message)


# --------------------------------------------------------------------------- #
#  Fichiers MDF / MF4                                                          #
# --------------------------------------------------------------------------- #
def list_mdf_channels(path: str) -> List[str]:
    """Renvoie la liste des signaux disponibles dans un fichier MDF/MF4."""
    if not HAVE_ASAMMDF:
        raise DataError(
            "Le module « asammdf » est requis pour lire {}.\n"
            "Installez-le avec : pip install asammdf\n{}".format(
                os.path.basename(path), ASAMMDF_ERROR
            )
        )
    mdf = MDF(path)
    try:
        return sorted(str(name) for name in mdf.channels_db)
    finally:
        mdf.close()


def read_mdf(path: str, wanted: Dict[str, str], log) -> Dict[str, RawSignal]:
    """Extrait les signaux demandés d'un fichier MDF/MF4 avec ``asammdf``.

    ``wanted`` associe un rôle (``ref_g``, ``mes_d``…) au nom du signal.
    """
    if not HAVE_ASAMMDF:
        raise DataError(
            "Le module « asammdf » est requis pour lire les fichiers MDF/MF4.\n"
            "Installez-le avec : pip install asammdf"
        )

    source = os.path.basename(path)
    try:
        mdf = MDF(path)
    except Exception as exc:
        raise DataError("Ouverture impossible de {} :\n{}".format(source, exc)) from exc

    signals: Dict[str, RawSignal] = {}
    try:
        channels_db = mdf.channels_db
        available = list(channels_db)

        for role, name in wanted.items():
            real_name = _resolve_name(name, available, source)
            entries = channels_db[real_name]
            group, index = entries[0]
            if len(entries) > 1:
                log(
                    "{} : le signal « {} » apparaît {} fois ; "
                    "la première occurrence (groupe {}) est utilisée.".format(
                        source, real_name, len(entries), group
                    )
                )

            try:
                signal = mdf.get(real_name, group=group, index=index)
            except Exception as exc:
                raise DataError(
                    "Lecture impossible du signal « {} » dans {} :\n{}".format(
                        real_name, source, exc
                    )
                ) from exc

            samples = np.asarray(signal.samples)
            if samples.dtype.kind not in "fiub":
                raise DataError(
                    "Le signal « {} » de {} n'est pas numérique (type {}). "
                    "Un signal de couple est attendu.".format(real_name, source, samples.dtype)
                )

            time, values = _clean_time_series(signal.timestamps, samples, real_name)
            unit = str(getattr(signal, "unit", "") or "")
            signals[role] = RawSignal(real_name, time, values, unit=unit, source=source)
    finally:
        mdf.close()

    return signals


# --------------------------------------------------------------------------- #
#  Fichiers CSV / texte                                                        #
# --------------------------------------------------------------------------- #
def _read_csv_frame(path: str) -> pd.DataFrame:
    """Lit un CSV en devinant le séparateur (``,`` ``;`` tabulation…)."""
    last_error: Optional[Exception] = None
    attempts = (
        dict(sep=None, engine="python"),
        dict(sep=";"),
        dict(sep=","),
        dict(sep="\t"),
    )
    for options in attempts:
        try:
            frame = pd.read_csv(path, **options)
        except Exception as exc:  # séparateur inadapté, encodage, etc.
            last_error = exc
            continue
        if frame.shape[1] >= 2 and frame.shape[0] >= 2:
            return frame
    if last_error is not None:
        raise DataError(
            "Lecture impossible de {} :\n{}".format(os.path.basename(path), last_error)
        )
    raise DataError(
        "Le fichier {} ne contient pas au moins deux colonnes et deux lignes "
        "exploitables.".format(os.path.basename(path))
    )


def _column_to_float(series: pd.Series) -> np.ndarray:
    """Convertit une colonne en nombres flottants.

    Gère le séparateur décimal français (« 12,5 »), les espaces de milliers et
    les lignes d'unités insérées sous l'en-tête (converties en NaN).
    """
    if series.dtype.kind in "fiub":
        return series.to_numpy(dtype=float)
    text = series.astype(str)
    # Espaces de milliers, y compris insécables et fines (U+00A0, U+202F).
    text = text.str.replace(r"[\s\u00a0\u202f\u2007]", "", regex=True)
    text = text.str.strip()
    has_dot = text.str.contains(r"\.", regex=True, na=False)
    has_comma = text.str.contains(",", regex=False, na=False)
    # « 1,234.56 » : la virgule sépare les milliers.
    both = has_dot & has_comma
    text = text.where(~both, text.str.replace(",", "", regex=False))
    # « 12,5 » : la virgule est le séparateur décimal.
    only_comma = has_comma & ~has_dot
    text = text.where(~only_comma, text.str.replace(",", ".", regex=False))
    return pd.to_numeric(text, errors="coerce").to_numpy(dtype=float)


def list_csv_channels(path: str) -> List[str]:
    """Renvoie la liste des colonnes d'un fichier CSV."""
    frame = _read_csv_frame(path)
    return [str(column) for column in frame.columns]


def _find_time_column(columns: Sequence[str]) -> Optional[str]:
    """Repère la colonne de temps parmi les colonnes du CSV."""
    normalised = {str(c): re.sub(r"[\s\[\]\(\)_\-]", "", str(c).strip().lower()) for c in columns}
    for column, key in normalised.items():
        if key in TIME_COLUMN_CANDIDATES:
            return column
    for column, key in normalised.items():
        if key.startswith("time") or key.startswith("temps") or key.startswith("timestamp"):
            return column
    return None


def read_csv_signals(path: str, wanted: Dict[str, str], log, fallback_dt: float) -> Dict[str, RawSignal]:
    """Extrait les signaux demandés d'un fichier CSV."""
    source = os.path.basename(path)
    frame = _read_csv_frame(path)
    columns = [str(c) for c in frame.columns]
    frame.columns = columns

    time_column = _find_time_column(columns)
    if time_column is None:
        time = np.arange(len(frame), dtype=float) * fallback_dt
        log(
            "{} : aucune colonne de temps identifiée ; une base de temps "
            "régulière à {:.4g} s est reconstituée.".format(source, fallback_dt)
        )
    else:
        time = _column_to_float(frame[time_column])
        key = str(time_column).lower()
        if re.search(r"\bms\b|\[ms\]|\(ms\)|_ms$", key):
            time = time / 1000.0
            log("{} : temps converti de millisecondes en secondes.".format(source))
        if not np.isfinite(time).any():
            raise DataError(
                "La colonne de temps « {} » de {} ne contient aucune valeur "
                "numérique.".format(time_column, source)
            )

    signals: Dict[str, RawSignal] = {}
    for role, name in wanted.items():
        real_name = _resolve_name(name, columns, source)
        values = _column_to_float(frame[real_name])
        valid = np.isfinite(values)
        if not valid.any():
            raise DataError(
                "La colonne « {} » de {} ne contient aucune valeur numérique "
                "exploitable.".format(real_name, source)
            )
        clean_time, clean_values = _clean_time_series(time, values, real_name)
        signals[role] = RawSignal(real_name, clean_time, clean_values, unit="", source=source)

    return signals


def read_file(path: str, wanted: Dict[str, str], log, fallback_dt: float) -> Dict[str, RawSignal]:
    """Aiguille vers le lecteur adapté à l'extension du fichier."""
    if not os.path.isfile(path):
        raise DataError("Fichier introuvable : {}".format(path))
    extension = os.path.splitext(path)[1].lower()
    if extension in MDF_EXTENSIONS:
        return read_mdf(path, wanted, log)
    if extension in CSV_EXTENSIONS:
        return read_csv_signals(path, wanted, log, fallback_dt)
    raise DataError(
        "Extension non prise en charge : « {} » ({}).\n"
        "Formats acceptés : {} et {}.".format(
            extension, os.path.basename(path),
            ", ".join(MDF_EXTENSIONS), ", ".join(CSV_EXTENSIONS),
        )
    )


def list_channels(path: str) -> List[str]:
    """Liste les signaux d'un fichier, quel que soit son format."""
    extension = os.path.splitext(path)[1].lower()
    if extension in MDF_EXTENSIONS:
        return list_mdf_channels(path)
    if extension in CSV_EXTENSIONS:
        return list_csv_channels(path)
    return []


# --------------------------------------------------------------------------- #
#  Rééchantillonnage sur une base de temps commune                             #
# --------------------------------------------------------------------------- #
def resample_signals(
    signals: Dict[str, RawSignal],
    raster: float,
    log,
    source: str = "",
) -> Tuple[pd.DataFrame, float]:
    """Projette tous les signaux d'un fichier sur une base de temps commune.

    La grille couvre l'intersection temporelle des signaux ; l'interpolation est
    linéaire. Les trous d'acquisition (plus de ``GAP_FACTOR`` fois le pas médian
    du signal) ne sont pas comblés : ils deviennent des NaN, éliminés ensuite.

    Renvoie le tableau synchronisé et le pas de temps réellement utilisé.
    """
    if not signals:
        raise DataError("Aucun signal à synchroniser.")

    starts = [signal.time[0] for signal in signals.values()]
    ends = [signal.time[-1] for signal in signals.values()]
    t_start, t_end = max(starts), min(ends)

    if not np.isfinite(t_start) or not np.isfinite(t_end) or t_end <= t_start:
        details = "\n".join(
            "  - {} : {:.3f} s -> {:.3f} s".format(s.name, s.time[0], s.time[-1])
            for s in signals.values()
        )
        raise DataError(
            "Les signaux de {} n'ont aucun recouvrement temporel :\n{}".format(
                source or "ce fichier", details
            )
        )

    if raster <= 0:  # mode automatique : pas médian le plus fin des signaux
        candidates = [s.median_dt for s in signals.values() if np.isfinite(s.median_dt) and s.median_dt > 0]
        raster = float(np.min(candidates)) if candidates else DEFAULT_RASTER
        raster = float(np.clip(raster, MIN_RASTER, MAX_RASTER))

    count = int(np.floor((t_end - t_start) / raster)) + 1
    if count < 2:
        raise DataError(
            "La plage commune de {} ({:.3f} s) est trop courte pour le pas de "
            "rééchantillonnage demandé ({:.4g} s).".format(
                source or "ce fichier", t_end - t_start, raster
            )
        )
    if count > MAX_SAMPLES:
        new_raster = float((t_end - t_start) / (MAX_SAMPLES - 1))
        log(
            "{} : {:.3g} points demandés ; le pas est ramené à {:.4g} s pour "
            "limiter la mémoire.".format(source or "fichier", count, new_raster)
        )
        raster = new_raster
        count = MAX_SAMPLES

    grid = t_start + np.arange(count, dtype=float) * raster

    data: Dict[str, np.ndarray] = {}
    for role, signal in signals.items():
        values = np.interp(grid, signal.time, signal.values)

        # Neutralisation des trous d'acquisition.
        step = signal.median_dt
        if signal.time.size > 2 and np.isfinite(step) and step > 0:
            gaps = np.diff(signal.time)
            if np.any(gaps > GAP_FACTOR * step):
                left = np.clip(
                    np.searchsorted(signal.time, grid, side="right") - 1,
                    0, signal.time.size - 2,
                )
                inside_gap = (
                    (gaps[left] > GAP_FACTOR * step)
                    & (grid > signal.time[left])
                    & (grid < signal.time[left + 1])
                )
                if inside_gap.any():
                    values = values.copy()
                    values[inside_gap] = np.nan
                    log(
                        "{} : {} points ignorés dans les trous d'acquisition du "
                        "signal « {} ».".format(source or "fichier", int(inside_gap.sum()), signal.name)
                    )
        data[role] = values

    frame = pd.DataFrame(data)
    frame.insert(0, "temps", grid)
    return frame, raster


@dataclass
class Dataset:
    """Ensemble des points synchronisés, prêts pour le calcul statistique."""

    frame: pd.DataFrame
    raster: float
    unit: str
    files: List[str]
    signal_names: Dict[str, str]
    duration: float
    dropped: int


def _normalise_unit(units: Dict[str, str], mode: AnalysisMode) -> str:
    """Retient l'unité déclarée dans le fichier, si elle est exploitable."""
    for role in mode.ref_roles + mode.mes_roles:
        unit = (units.get(role) or "").strip()
        if not unit:
            continue
        compact = unit.replace(" ", "").lower()
        if compact in ("nm", "n.m", "n*m", "n·m"):
            return DEFAULT_UNIT
        return unit
    return DEFAULT_UNIT


def load_dataset(
    paths: Sequence[str],
    mapping: Dict[str, str],
    mode: AnalysisMode,
    raster: float,
    log,
) -> Dataset:
    """Charge, synchronise, nettoie et concatène tous les fichiers sélectionnés."""
    if not paths:
        raise DataError("Aucun fichier d'acquisition sélectionné.")

    wanted: Dict[str, str] = {}
    for role in mode.roles:
        name = (mapping.get(role) or "").strip()
        if not name:
            raise DataError(
                "Le champ « {} » doit être renseigné pour l'analyse "
                "« {} ».".format(ROLE_LABELS[role], mode.label)
            )
        wanted[role] = name

    fallback_dt = raster if raster > 0 else DEFAULT_RASTER
    frames: List[pd.DataFrame] = []
    used_names: Dict[str, str] = {}
    used_units: Dict[str, str] = {}
    files: List[str] = []
    rasters: List[float] = []
    total_raw = 0
    total_kept = 0
    time_offset = 0.0

    for path in paths:
        source = os.path.basename(path)
        log("Lecture de {}…".format(source))
        signals = read_file(path, wanted, log, fallback_dt)
        for role, signal in signals.items():
            used_names.setdefault(role, signal.name)
            if signal.unit and role not in used_units:
                used_units[role] = signal.unit

        frame, used_raster = resample_signals(signals, raster, log, source=source)
        rasters.append(used_raster)

        raw_count = len(frame)
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        kept_count = len(frame)
        total_raw += raw_count
        total_kept += kept_count
        if kept_count == 0:
            log("{} : aucun point exploitable après nettoyage — fichier ignoré.".format(source))
            continue
        if kept_count < raw_count:
            log(
                "{} : {} points sur {} écartés (NaN / trous d'acquisition).".format(
                    source, raw_count - kept_count, raw_count
                )
            )

        frame = frame.reset_index(drop=True)
        frame["temps_cumule"] = frame["temps"] - frame["temps"].iloc[0] + time_offset
        frame["fichier"] = source
        time_offset = float(frame["temps_cumule"].iloc[-1]) + used_raster
        frames.append(frame)
        files.append(source)
        log("{} : {} points synchronisés à {:.4g} s.".format(source, kept_count, used_raster))

    if not frames:
        raise DataError(
            "Aucun point exploitable après synchronisation et nettoyage.\n"
            "Vérifiez le recouvrement temporel des signaux et le nom des voies."
        )

    data = pd.concat(frames, ignore_index=True)

    # Colonnes « référence » et « mesure » du mode retenu (somme si essieu).
    data["reference"] = data[list(mode.ref_roles)].sum(axis=1)
    data["mesure"] = data[list(mode.mes_roles)].sum(axis=1)
    data["difference"] = data["mesure"] - data["reference"]
    data["moyenne"] = (data["mesure"] + data["reference"]) / 2.0

    if len(mode.ref_roles) > 1:
        log("Essieu complet : somme G + D effectuée après synchronisation temporelle.")

    duration = float(data["temps_cumule"].iloc[-1] - data["temps_cumule"].iloc[0]) if len(data) > 1 else 0.0
    unit = _normalise_unit(used_units, mode)

    return Dataset(
        frame=data,
        raster=float(np.median(rasters)) if rasters else fallback_dt,
        unit=unit,
        files=files,
        signal_names=used_names,
        duration=duration,
        dropped=total_raw - total_kept,
    )


# =========================================================================== #
#                                                                             #
#   2.  CALCULS STATISTIQUES                                                  #
#                                                                             #
# =========================================================================== #
@dataclass
class AgreementStats:
    """Métriques de concordance au sens de Bland & Altman."""

    n: int
    bias: float                        # biais moyen (Mesure - Référence)
    sd: float                          # sigma_d : écart-type des différences
    loa_low: float                     # limite d'accord inférieure
    loa_high: float                    # limite d'accord supérieure
    bias_ci: Tuple[float, float]
    loa_low_ci: Tuple[float, float]
    loa_high_ci: Tuple[float, float]
    within_loa_pct: float
    rmse: float
    mae: float
    max_abs_error: float
    ref_min: float
    ref_max: float
    rel_bias_pct: float                # biais rapporté à l'étendue de référence


@dataclass
class RegressionStats:
    """Résultat d'un ajustement ``Mesure = a * Référence + b``."""

    method: str
    slope: float                       # pente a
    intercept: float                   # ordonnée à l'origine b
    slope_ci: Optional[Tuple[float, float]] = None
    intercept_ci: Optional[Tuple[float, float]] = None
    n_used: int = 0
    note: str = ""


def _student_t(confidence: float, dof: int) -> float:
    """Quantile de Student ; repli sur la loi normale si l'échantillon est grand."""
    if dof <= 0:
        return float("nan")
    try:
        return float(scipy_stats.t.ppf(0.5 + confidence / 2.0, dof))
    except Exception:  # pragma: no cover - sécurité
        return Z95


def compute_agreement(reference: np.ndarray, measure: np.ndarray) -> AgreementStats:
    """Calcule biais, sigma_d, limites d'accord et leurs IC à 95 %.

    Les intervalles de confiance suivent la méthode classique de Bland & Altman :

    * biais : ``d ± t * sd / sqrt(n)`` ;
    * limites d'accord : ``LoA ± t * sd * sqrt(1/n + 1.96² / (2 (n-1)))``.
    """
    reference = np.asarray(reference, dtype=float)
    measure = np.asarray(measure, dtype=float)
    difference = measure - reference
    n = int(difference.size)
    if n < 3:
        raise DataError(
            "Échantillon insuffisant : {} point(s) exploitable(s). "
            "Au moins 3 points sont nécessaires.".format(n)
        )

    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1))
    loa_low = bias - Z95 * sd
    loa_high = bias + Z95 * sd

    t_crit = _student_t(0.95, n - 1)
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(1.0 / n + (Z95 ** 2) / (2.0 * (n - 1)))

    within = float(np.mean((difference >= loa_low) & (difference <= loa_high)) * 100.0)
    ref_min, ref_max = float(np.min(reference)), float(np.max(reference))
    span = ref_max - ref_min
    rel_bias = float(bias / span * 100.0) if span > 0 else float("nan")

    return AgreementStats(
        n=n,
        bias=bias,
        sd=sd,
        loa_low=float(loa_low),
        loa_high=float(loa_high),
        bias_ci=(float(bias - t_crit * se_bias), float(bias + t_crit * se_bias)),
        loa_low_ci=(float(loa_low - t_crit * se_loa), float(loa_low + t_crit * se_loa)),
        loa_high_ci=(float(loa_high - t_crit * se_loa), float(loa_high + t_crit * se_loa)),
        within_loa_pct=within,
        rmse=float(np.sqrt(np.mean(difference ** 2))),
        mae=float(np.mean(np.abs(difference))),
        max_abs_error=float(np.max(np.abs(difference))),
        ref_min=ref_min,
        ref_max=ref_max,
        rel_bias_pct=rel_bias,
    )


def ols_regression(x: np.ndarray, y: np.ndarray) -> RegressionStats:
    """Régression des moindres carrés ordinaires (``scipy.stats.linregress``)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(x.size)
    if n < 3:
        raise DataError("Régression impossible : {} point(s).".format(n))
    if np.ptp(x) <= 0:
        raise DataError(
            "La référence est constante : la pente de régression n'est pas définie."
        )

    result = scipy_stats.linregress(x, y)
    t_crit = _student_t(0.95, n - 2)
    slope_se = float(getattr(result, "stderr", float("nan")))
    intercept_se = float(getattr(result, "intercept_stderr", float("nan")))

    slope_ci = (
        (result.slope - t_crit * slope_se, result.slope + t_crit * slope_se)
        if np.isfinite(slope_se) else None
    )
    intercept_ci = (
        (result.intercept - t_crit * intercept_se, result.intercept + t_crit * intercept_se)
        if np.isfinite(intercept_se) else None
    )

    return RegressionStats(
        method="OLS (moindres carrés)",
        slope=float(result.slope),
        intercept=float(result.intercept),
        slope_ci=slope_ci,
        intercept_ci=intercept_ci,
        n_used=n,
        note="Hypothèse : référence exempte d'erreur.",
    )


def _deming_from_moments(
    n: float, sx: float, sy: float, sxx: float, syy: float, sxy: float, lam: float
) -> Tuple[float, float]:
    """Pente et ordonnée de Deming à partir des moments (permet le jackknife)."""
    mean_x = sx / n
    mean_y = sy / n
    s_xx = sxx - n * mean_x * mean_x
    s_yy = syy - n * mean_y * mean_y
    s_xy = sxy - n * mean_x * mean_y
    if s_xy == 0.0:
        return float("nan"), float("nan")
    delta = s_yy - lam * s_xx
    slope = (delta + np.sqrt(delta * delta + 4.0 * lam * s_xy * s_xy)) / (2.0 * s_xy)
    return float(slope), float(mean_y - slope * mean_x)


def deming_regression(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> RegressionStats:
    """Régression de Deming : erreurs de mesure sur X **et** sur Y.

    ``lam`` est le rapport des variances d'erreur ``var(err_y) / var(err_x)``.
    La valeur 1 (par défaut) suppose des incertitudes comparables sur le banc de
    référence et sur la mesure embarquée — hypothèse usuelle en corrélation
    d'instrumentation. Les intervalles de confiance sont obtenus par jackknife
    (méthode de Linnet), calculé en O(n) grâce aux moments.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(x.size)
    if n < 3:
        raise DataError("Régression de Deming impossible : {} point(s).".format(n))
    if not np.isfinite(lam) or lam <= 0:
        lam = 1.0

    sx, sy = float(np.sum(x)), float(np.sum(y))
    sxx, syy, sxy = float(np.sum(x * x)), float(np.sum(y * y)), float(np.sum(x * y))
    slope, intercept = _deming_from_moments(n, sx, sy, sxx, syy, sxy, lam)
    if not np.isfinite(slope):
        raise DataError(
            "Régression de Deming impossible : la covariance entre la référence "
            "et la mesure est nulle."
        )

    slope_ci: Optional[Tuple[float, float]] = None
    intercept_ci: Optional[Tuple[float, float]] = None
    if n > 3:
        # Jackknife vectorisé : on retire chaque point via les moments.
        m = float(n - 1)
        jx, jy = sx - x, sy - y
        jxx, jyy, jxy = sxx - x * x, syy - y * y, sxy - x * y
        mean_x, mean_y = jx / m, jy / m
        s_xx = jxx - m * mean_x * mean_x
        s_yy = jyy - m * mean_y * mean_y
        s_xy = jxy - m * mean_x * mean_y
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = s_yy - lam * s_xx
            slopes = (delta + np.sqrt(delta * delta + 4.0 * lam * s_xy * s_xy)) / (2.0 * s_xy)
            intercepts = mean_y - slopes * mean_x
        valid = np.isfinite(slopes) & np.isfinite(intercepts)
        if valid.sum() > 2:
            t_crit = _student_t(0.95, int(valid.sum()) - 1)
            for values, current, target in (
                (slopes[valid], slope, "slope"),
                (intercepts[valid], intercept, "intercept"),
            ):
                pseudo = n * current - (n - 1) * values
                se = float(np.std(pseudo, ddof=1) / np.sqrt(pseudo.size))
                interval = (current - t_crit * se, current + t_crit * se)
                if target == "slope":
                    slope_ci = interval
                else:
                    intercept_ci = interval

    return RegressionStats(
        method="Deming",
        slope=slope,
        intercept=intercept,
        slope_ci=slope_ci,
        intercept_ci=intercept_ci,
        n_used=n,
        note="lambda = {:.2f} (rapport des variances d'erreur Y/X) ; "
             "IC 95 % par jackknife.".format(lam),
    )


def passing_bablok(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = PB_MAX_POINTS,
    seed: int = 0,
) -> RegressionStats:
    """Régression non paramétrique de Passing-Bablok (médiane des pentes).

    L'algorithme est en O(n²) : au-delà de ``max_points`` points, un
    sous-échantillon aléatoire reproductible (graine fixe) est utilisé.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n_total = int(x.size)
    if n_total < 3:
        raise DataError("Régression de Passing-Bablok impossible : {} point(s).".format(n_total))

    note = "Méthode non paramétrique, insensible aux points aberrants."
    if n_total > max_points:
        rng = np.random.default_rng(seed)
        selection = np.sort(rng.choice(n_total, size=max_points, replace=False))
        x, y = x[selection], y[selection]
        note += " Calcul sur {} points tirés aléatoirement sur {} " \
                "(graine fixe, résultat reproductible).".format(max_points, n_total)

    n = int(x.size)
    i, j = np.triu_indices(n, k=1)
    dx = x[j] - x[i]
    dy = y[j] - y[i]

    usable = dx != 0
    slopes = np.divide(dy[usable], dx[usable])
    slopes = slopes[np.isfinite(slopes)]
    slopes = slopes[slopes != -1.0]          # paires exclues par la méthode
    if slopes.size < 2:
        raise DataError(
            "Régression de Passing-Bablok impossible : trop peu de paires de "
            "points distinctes."
        )

    slopes.sort()
    n_slopes = slopes.size
    shift = int(np.sum(slopes < -1.0))       # décalage K de la médiane

    def shifted(position: int) -> float:
        """Élément ``position`` (1-indexé) de la série décalée de ``shift``."""
        index = int(np.clip(position + shift - 1, 0, n_slopes - 1))
        return float(slopes[index])

    if n_slopes % 2 == 1:
        slope = shifted((n_slopes + 1) // 2)
    else:
        low, high = shifted(n_slopes // 2), shifted(n_slopes // 2 + 1)
        product = low * high
        slope = float(np.sign(low) * np.sqrt(product)) if product > 0 else (low + high) / 2.0

    intercept = float(np.median(y - slope * x))

    # Intervalle de confiance à 95 % (rangs, d'après Passing & Bablok, 1983).
    c_gamma = Z95 * np.sqrt(n * (n - 1.0) * (2.0 * n + 5.0) / 18.0)
    m1 = int(round((n_slopes - c_gamma) / 2.0))
    m2 = n_slopes - m1 + 1
    slope_ci: Optional[Tuple[float, float]] = None
    intercept_ci: Optional[Tuple[float, float]] = None
    if 1 <= m1 < m2 <= n_slopes:
        lower, upper = shifted(m1), shifted(m2)
        slope_ci = (lower, upper)
        intercept_ci = (
            float(np.median(y - upper * x)),
            float(np.median(y - lower * x)),
        )

    return RegressionStats(
        method="Passing-Bablok",
        slope=float(slope),
        intercept=intercept,
        slope_ci=slope_ci,
        intercept_ci=intercept_ci,
        n_used=n,
        note=note,
    )


def run_regression(method: str, x: np.ndarray, y: np.ndarray, log) -> RegressionStats:
    """Applique la méthode demandée, avec repli sur l'OLS en cas d'échec."""
    method = (method or "").strip()
    try:
        if method.lower().startswith("deming"):
            return deming_regression(x, y)
        if method.lower().startswith("passing"):
            return passing_bablok(x, y)
        return ols_regression(x, y)
    except DataError:
        raise
    except Exception as exc:
        log(
            "La régression « {} » a échoué ({}) ; repli sur la régression OLS.".format(
                method, exc
            )
        )
        result = ols_regression(x, y)
        result.note = (result.note + " Repli automatique depuis « {} ».".format(method)).strip()
        return result


# =========================================================================== #
#                                                                             #
#   3.  ORCHESTRATION ET RAPPORT TEXTE                                        #
#                                                                             #
# =========================================================================== #
@dataclass
class AnalysisResult:
    """Tout ce qui est nécessaire pour tracer la figure et rédiger le rapport."""

    mode: AnalysisMode
    dataset: Dataset
    reference: np.ndarray
    measure: np.ndarray
    agreement: AgreementStats
    regression: RegressionStats
    ols: RegressionStats
    pearson_r: float
    r_squared: float
    unit: str
    threshold: float
    excluded_by_threshold: int
    warnings: List[str] = field(default_factory=list)
    report: str = ""
    timestamp: str = ""


def analyse(
    paths: Sequence[str],
    mapping: Dict[str, str],
    mode_key: str,
    raster: float = DEFAULT_RASTER,
    regression_method: str = "Deming",
    threshold: float = 0.0,
    log=None,
) -> AnalysisResult:
    """Chaîne complète : lecture, synchronisation, statistiques, rapport."""
    warnings: List[str] = []

    def record(message: str) -> None:
        warnings.append(str(message))
        if log is not None:
            log(str(message))

    mode = MODES_BY_KEY.get(mode_key)
    if mode is None:
        raise DataError("Type d'analyse inconnu : {}".format(mode_key))

    dataset = load_dataset(paths, mapping, mode, raster, record)
    frame = dataset.frame

    excluded = 0
    if threshold > 0:
        keep = frame["reference"].abs() >= threshold
        excluded = int((~keep).sum())
        frame = frame[keep]
        if len(frame) < 3:
            raise DataError(
                "Le seuil de {:.3g} {} exclut la quasi-totalité des points "
                "({} restants).".format(threshold, dataset.unit, len(frame))
            )
        record(
            "Seuil |référence| >= {:.3g} {} : {} points exclus.".format(
                threshold, dataset.unit, excluded
            )
        )
        dataset.frame = frame

    reference = frame["reference"].to_numpy(dtype=float)
    measure = frame["mesure"].to_numpy(dtype=float)

    agreement = compute_agreement(reference, measure)
    regression = run_regression(regression_method, reference, measure, record)
    ols = ols_regression(reference, measure)

    if np.ptp(reference) <= 0 or np.ptp(measure) <= 0:
        pearson_r = float("nan")
    else:
        pearson_r = float(np.corrcoef(reference, measure)[0, 1])

    result = AnalysisResult(
        mode=mode,
        dataset=dataset,
        reference=reference,
        measure=measure,
        agreement=agreement,
        regression=regression,
        ols=ols,
        pearson_r=pearson_r,
        r_squared=float(pearson_r ** 2) if np.isfinite(pearson_r) else float("nan"),
        unit=dataset.unit,
        threshold=threshold,
        excluded_by_threshold=excluded,
        warnings=warnings,
        timestamp=dt.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
    )
    result.report = build_report(result)
    return result


def _fmt(value: float, digits: int = 3) -> str:
    """Formatage compact et lisible d'un nombre (— si non défini)."""
    if value is None or not np.isfinite(value):
        return "—"
    return "{:,.{d}f}".format(value, d=digits).replace(",", " ")


def _fmt_ci(interval: Optional[Tuple[float, float]], digits: int = 3) -> str:
    """Formatage d'un intervalle de confiance."""
    if not interval or not all(np.isfinite(v) for v in interval):
        return ""
    return "IC 95 % [{} ; {}]".format(_fmt(interval[0], digits), _fmt(interval[1], digits))


def build_report(result: AnalysisResult) -> str:
    """Compose le rapport texte affiché dans l'interface (copiable dans Word)."""
    unit = result.unit
    stats = result.agreement
    regression = result.regression
    dataset = result.dataset
    names = dataset.signal_names

    def signal_expression(roles: Tuple[str, ...]) -> str:
        return " + ".join(names.get(role, ROLE_LABELS[role]) for role in roles)

    width = 78
    lines: List[str] = []
    lines.append("=" * width)
    lines.append("  ANALYSE DE CORRÉLATION — COUPLE ARBRES DE TRANSMISSION")
    lines.append("=" * width)
    lines.append("Date d'analyse       : {}".format(result.timestamp))
    lines.append("Type d'analyse       : {}".format(result.mode.label))
    lines.append("Référence      (X)   : {}".format(signal_expression(result.mode.ref_roles)))
    lines.append("Mesure         (Y)   : {}".format(signal_expression(result.mode.mes_roles)))
    lines.append("Fichiers ({:>2})        : {}".format(len(dataset.files), ", ".join(dataset.files)))
    lines.append(
        "Points exploitables  : {}   (pas {:.4g} s, soit {:.4g} Hz — durée cumulée {:.1f} s)".format(
            _fmt(stats.n, 0), dataset.raster, 1.0 / dataset.raster if dataset.raster else float("nan"),
            dataset.duration,
        )
    )
    lines.append(
        "Plage de référence   : {} à {} {}".format(
            _fmt(stats.ref_min, 1), _fmt(stats.ref_max, 1), unit
        )
    )
    if dataset.dropped:
        lines.append("Points écartés       : {} (NaN / trous d'acquisition)".format(_fmt(dataset.dropped, 0)))
    if result.excluded_by_threshold:
        lines.append(
            "Seuil bas appliqué   : |référence| < {} {} → {} points exclus".format(
                _fmt(result.threshold, 1), unit, _fmt(result.excluded_by_threshold, 0)
            )
        )
    lines.append("")

    lines.append("-" * width)
    lines.append("  1. CONCORDANCE — BLAND-ALTMAN   (différence = Mesure − Référence)")
    lines.append("-" * width)
    lines.append("Biais ({:s})            : {:>12}   {}".format(unit, _fmt(stats.bias, 3), _fmt_ci(stats.bias_ci)))
    lines.append("σd — écart-type ({:s})  : {:>12}".format(unit, _fmt(stats.sd, 3)))
    lines.append(
        "LoA supérieure ({:s})   : {:>12}   {}".format(
            unit, _fmt(stats.loa_high, 3), _fmt_ci(stats.loa_high_ci)
        )
    )
    lines.append(
        "LoA inférieure ({:s})   : {:>12}   {}".format(
            unit, _fmt(stats.loa_low, 3), _fmt_ci(stats.loa_low_ci)
        )
    )
    lines.append("   (LoA = Biais ± 1,96 × σd — étendue {} {})".format(_fmt(stats.loa_high - stats.loa_low, 3), unit))
    lines.append("Points dans les LoA    : {:>12} %".format(_fmt(stats.within_loa_pct, 2)))
    lines.append("Biais / étendue réf.   : {:>12} %".format(_fmt(stats.rel_bias_pct, 3)))
    lines.append(
        "RMSE / MAE / |ε| max   : {} / {} / {} {}".format(
            _fmt(stats.rmse, 3), _fmt(stats.mae, 3), _fmt(stats.max_abs_error, 3), unit
        )
    )
    lines.append("")

    lines.append("-" * width)
    lines.append("  2. CARACTÉRISTIQUE STATIQUE — RÉGRESSION  (Mesure = a × Référence + b)")
    lines.append("-" * width)
    lines.append("Méthode                : {}".format(regression.method))
    lines.append(
        "Pente a                : {:>12}   {}".format(
            _fmt(regression.slope, 5), _fmt_ci(regression.slope_ci, 5)
        )
    )
    lines.append(
        "Ordonnée b ({:s})       : {:>12}   {}".format(
            unit, _fmt(regression.intercept, 4), _fmt_ci(regression.intercept_ci, 4)
        )
    )
    lines.append("Corrélation r          : {:>12}".format(_fmt(result.pearson_r, 5)))
    lines.append("Détermination R²       : {:>12}".format(_fmt(result.r_squared, 5)))
    if regression.method != result.ols.method:
        lines.append(
            "Référence OLS          : a = {} ; b = {} {}".format(
                _fmt(result.ols.slope, 5), _fmt(result.ols.intercept, 4), unit
            )
        )
    if regression.note:
        lines.append("Note                   : {}".format(regression.note))
    lines.append("")

    lines.append("-" * width)
    lines.append("  3. TABLEAU DE SYNTHÈSE  (colonnes séparées par une tabulation :")
    lines.append("     coller dans Word puis « Convertir le texte en tableau »)")
    lines.append("-" * width)
    header = ("Configuration", "n", "Biais ({})".format(unit), "σd ({})".format(unit),
              "LoA inf. ({})".format(unit), "LoA sup. ({})".format(unit),
              "Pente a", "Ordonnée b ({})".format(unit), "R²")
    values = (
        result.mode.label,
        "{:d}".format(stats.n),
        "{:.2f}".format(stats.bias),
        "{:.2f}".format(stats.sd),
        "{:.2f}".format(stats.loa_low),
        "{:.2f}".format(stats.loa_high),
        "{:.4f}".format(regression.slope),
        "{:.2f}".format(regression.intercept),
        "{:.4f}".format(result.r_squared) if np.isfinite(result.r_squared) else "—",
    )
    lines.append("\t".join(header))
    lines.append("\t".join(values))
    lines.append("")

    if result.warnings:
        lines.append("-" * width)
        lines.append("  4. JOURNAL DE TRAITEMENT")
        lines.append("-" * width)
        for message in result.warnings:
            lines.append("  • {}".format(message))
        lines.append("")

    return "\n".join(lines)


# =========================================================================== #
#                                                                             #
#   4.  FIGURE : RÉGRESSION + BLAND-ALTMAN                                    #
#                                                                             #
# =========================================================================== #
def _decimate(*arrays: np.ndarray) -> Tuple[Tuple[np.ndarray, ...], int]:
    """Sous-échantillonne les nuages de points trop denses (affichage seulement).

    Les statistiques restent calculées sur la totalité des points ; seule la
    lisibilité (et la réactivité) du tracé est concernée.
    """
    size = arrays[0].size
    if size <= PLOT_MAX_POINTS:
        return arrays, size
    step = int(np.ceil(size / PLOT_MAX_POINTS))
    return tuple(a[::step] for a in arrays), int(np.ceil(size / step))


def _style_axes(axes) -> None:
    """Grille et cadre discrets, texte en encre neutre."""
    axes.set_facecolor(C_SURFACE)
    axes.grid(True, color=C_GRID, linewidth=0.6, alpha=0.9)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(C_GRID)
    axes.tick_params(colors=C_INK_SOFT, labelsize=8.5)
    axes.xaxis.label.set_color(C_INK_SOFT)
    axes.yaxis.label.set_color(C_INK_SOFT)


def draw_analysis(figure: Figure, result: AnalysisResult) -> Figure:
    """Trace les deux sous-graphiques exigés par le rapport.

    Gauche  : caractéristique statique (nuage, bissectrice y = x, régression).
    Droite  : Bland-Altman (nuage, biais, LoA, IC 95 % ombrés).
    """
    figure.clear()
    figure.set_facecolor(C_SURFACE)

    stats = result.agreement
    regression = result.regression
    unit = result.unit

    axes_regression, axes_ba = figure.subplots(
        1, 2, gridspec_kw={"width_ratios": [1.0, 1.12]}
    )

    # ------------------------------------------------------------------ #
    # Graphique 1 — Régression (caractéristique statique)
    # ------------------------------------------------------------------ #
    (reference, measure), shown = _decimate(result.reference, result.measure)

    axes_regression.scatter(
        reference, measure, s=7, alpha=0.30, color=C_POINTS, linewidths=0,
        rasterized=True, label="Points de mesure (n = {})".format(_fmt(stats.n, 0)),
    )

    low = float(min(np.min(result.reference), np.min(result.measure)))
    high = float(max(np.max(result.reference), np.max(result.measure)))
    margin = 0.05 * (high - low) if high > low else 1.0
    limits = (low - margin, high + margin)
    line = np.array(limits)

    axes_regression.plot(
        line, line, linestyle="--", linewidth=1.6, color=C_REFERENCE,
        label="Accord parfait (y = x)", zorder=3,
    )
    axes_regression.plot(
        line, regression.slope * line + regression.intercept,
        linestyle="-", linewidth=2.0, color=C_MODEL, zorder=4,
        label="{} : y = {:.4f}·x {} {:.2f}".format(
            regression.method, regression.slope,
            "+" if regression.intercept >= 0 else "−", abs(regression.intercept),
        ),
    )

    axes_regression.set_xlim(limits)
    axes_regression.set_ylim(limits)
    axes_regression.set_aspect("equal", adjustable="box")
    axes_regression.set_xlabel("{} [{}]".format(result.mode.ref_title, unit))
    axes_regression.set_ylabel("{} [{}]".format(result.mode.mes_title, unit))
    axes_regression.set_title(
        "Caractéristique statique — régression", color=C_INK, fontsize=11, fontweight="bold", pad=7
    )
    _style_axes(axes_regression)

    summary = "a = {:.4f}\nb = {:.2f} {}\nR² = {:.5f}".format(
        regression.slope, regression.intercept, unit, result.r_squared
    )
    axes_regression.text(
        0.03, 0.97, summary, transform=axes_regression.transAxes,
        va="top", ha="left", fontsize=9, color=C_INK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=C_GRID, alpha=0.92),
    )
    legend = axes_regression.legend(loc="lower right", fontsize=8, framealpha=0.92)
    legend.get_frame().set_edgecolor(C_GRID)

    # ------------------------------------------------------------------ #
    # Graphique 2 — Bland-Altman
    # ------------------------------------------------------------------ #
    (means, differences), _ = _decimate(
        (result.measure + result.reference) / 2.0, result.measure - result.reference
    )

    axes_ba.scatter(
        means, differences, s=7, alpha=0.30, color=C_POINTS, linewidths=0,
        rasterized=True, label="Différences (n = {})".format(_fmt(stats.n, 0)),
    )

    x_low = float(np.min((result.measure + result.reference) / 2.0))
    x_high = float(np.max((result.measure + result.reference) / 2.0))
    x_margin = 0.05 * (x_high - x_low) if x_high > x_low else 1.0
    x_limits = (x_low - x_margin, x_high + x_margin)
    band = np.array(x_limits)

    # Intervalles de confiance à 95 % (zones ombrées).
    axes_ba.fill_between(
        band, stats.bias_ci[0], stats.bias_ci[1], color=C_MODEL, alpha=0.18,
        linewidth=0, zorder=2, label="IC 95 % du biais",
    )
    axes_ba.fill_between(
        band, stats.loa_high_ci[0], stats.loa_high_ci[1], color=C_LIMITS, alpha=0.18,
        linewidth=0, zorder=2, label="IC 95 % des LoA",
    )
    axes_ba.fill_between(
        band, stats.loa_low_ci[0], stats.loa_low_ci[1], color=C_LIMITS, alpha=0.18,
        linewidth=0, zorder=2,
    )

    axes_ba.axhline(0.0, color=C_REFERENCE, linewidth=1.0, linestyle=":", alpha=0.8, zorder=3)
    axes_ba.axhline(
        stats.bias, color=C_MODEL, linewidth=2.0, zorder=4,
        label="Biais = {:.2f} {}".format(stats.bias, unit),
    )
    axes_ba.axhline(
        stats.loa_high, color=C_LIMITS, linewidth=1.8, linestyle="--", zorder=4,
        label="LoA = Biais ± 1,96·σd",
    )
    axes_ba.axhline(stats.loa_low, color=C_LIMITS, linewidth=1.8, linestyle="--", zorder=4)

    # Étiquettes directes : la valeur est lisible sans revenir à la légende.
    for level, text, colour in (
        (stats.loa_high, "LoA sup. {:+.2f}".format(stats.loa_high), C_LIMITS),
        (stats.bias, "Biais {:+.2f}".format(stats.bias), C_MODEL),
        (stats.loa_low, "LoA inf. {:+.2f}".format(stats.loa_low), C_LIMITS),
    ):
        axes_ba.annotate(
            text, xy=(x_limits[1], level), xytext=(-7, 5), textcoords="offset points",
            ha="right", va="bottom", fontsize=8.5, color=C_INK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=colour,
                      linewidth=0.8, alpha=0.92),
            zorder=5,
        )

    axes_ba.set_xlim(x_limits)
    all_differences = result.measure - result.reference
    y_low = min(float(np.min(all_differences)), stats.loa_low_ci[0])
    y_high = max(float(np.max(all_differences)), stats.loa_high_ci[1])
    y_span = (y_high - y_low) or 1.0
    # La marge basse, plus généreuse, réserve la place de la légende.
    axes_ba.set_ylim(y_low - 0.30 * y_span, y_high + 0.08 * y_span)
    axes_ba.set_xlabel("Moyenne des deux mesures  (Mesure + Référence)/2  [{}]".format(unit))
    axes_ba.set_ylabel("Différence  Mesure − Référence  [{}]".format(unit))
    axes_ba.set_title(
        "Concordance — Bland-Altman", color=C_INK, fontsize=11, fontweight="bold", pad=7
    )
    _style_axes(axes_ba)
    legend = axes_ba.legend(loc="lower right", fontsize=8, framealpha=0.92)
    legend.get_frame().set_edgecolor(C_GRID)

    subtitle = "{} — {} · {} points · σd = {:.2f} {} · {:.1f} % dans les LoA".format(
        result.mode.label,
        ", ".join(result.dataset.files) if len(result.dataset.files) <= 3
        else "{} fichiers".format(len(result.dataset.files)),
        _fmt(stats.n, 0), stats.sd, unit, stats.within_loa_pct,
    )
    figure.suptitle(
        "Corrélation couple embarqué / référence banc",
        fontsize=13, fontweight="bold", color=C_INK, y=0.985,
    )
    figure.text(0.5, 0.925, subtitle, ha="center", fontsize=9, color=C_INK_SOFT)
    if shown < stats.n:
        figure.text(
            0.995, 0.012,
            "Nuages décimés à {} points pour l'affichage ; statistiques sur {} points.".format(
                _fmt(shown, 0), _fmt(stats.n, 0)
            ),
            ha="right", fontsize=7.5, color=C_INK_SOFT,
        )

    figure.subplots_adjust(left=0.075, right=0.985, top=0.845, bottom=0.115, wspace=0.24)
    return figure


# =========================================================================== #
#                                                                             #
#   5.  INTERFACE GRAPHIQUE (PyQt5)                                           #
#                                                                             #
# =========================================================================== #
try:  # matplotlib >= 3.5
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
except ImportError:  # pragma: no cover - anciennes versions de matplotlib
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar


STYLESHEET = """
QWidget            { font-size: 12px; }
QGroupBox          { font-weight: bold; border: 1px solid #d8d7d2; border-radius: 6px;
                     margin-top: 14px; padding: 10px 8px 8px 8px; background: #ffffff; }
QGroupBox::title   { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #2a78d6; }
QPushButton        { padding: 6px 12px; border: 1px solid #c9c8c3; border-radius: 5px;
                     background: #f4f4f2; }
QPushButton:hover  { background: #e9e9e6; }
QPushButton:disabled { color: #9a9994; background: #f0f0ee; }
QPushButton#run    { background: #2a78d6; color: #ffffff; border: 1px solid #2a78d6;
                     font-weight: bold; padding: 9px 12px; }
QPushButton#run:hover    { background: #1f66bb; }
QPushButton#run:disabled { background: #a9c6ea; border-color: #a9c6ea; color: #ffffff; }
QLineEdit, QComboBox, QDoubleSpinBox, QListWidget, QPlainTextEdit {
                     border: 1px solid #d8d7d2; border-radius: 4px; padding: 4px;
                     background: #ffffff; }
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus { border: 1px solid #2a78d6; }
QLabel#hint        { color: #52514e; font-size: 11px; }
"""


def guess_mapping(channels: Sequence[str]) -> Dict[str, str]:
    """Propose un mapping à partir des noms de signaux présents dans les fichiers.

    Heuristique volontairement simple : un signal de **référence** contient
    « gene », « ref » ou « banc » ; une **mesure embarquée** contient « trans »,
    « emb » ou « mes ». Le côté est donné par un suffixe ``_G`` / ``_D`` (ou
    « gauche » / « droite », « left » / « right »).
    """
    reference_words = ("gene", "ref", "banc", "bench")
    measure_words = ("trans", "emb", "mes", "onboard")
    left_words = ("gauche", "left", "_fl", "_g")
    right_words = ("droite", "right", "_fr", "_d")

    def side(name: str) -> Optional[str]:
        lowered = name.lower()
        for word in left_words:
            if lowered.endswith(word) or word.strip("_") in lowered.split("_"):
                return "g"
        for word in right_words:
            if lowered.endswith(word) or word.strip("_") in lowered.split("_"):
                return "d"
        return None

    proposal: Dict[str, str] = {}
    for name in channels:
        lowered = str(name).lower()
        if "couple" not in lowered and "torque" not in lowered and not lowered.startswith("c"):
            continue
        which = side(str(name))
        if which is None:
            continue
        is_reference = any(word in lowered for word in reference_words)
        is_measure = any(word in lowered for word in measure_words)
        if is_reference == is_measure:      # ni l'un ni l'autre, ou les deux
            continue
        role = ("ref_" if is_reference else "mes_") + which
        proposal.setdefault(role, str(name))
    return proposal


class ChannelScanner(QtCore.QThread):
    """Inventaire des signaux des fichiers sélectionnés (hors thread graphique)."""

    found = QtCore.pyqtSignal(list)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, paths: Sequence[str], parent=None):
        super().__init__(parent)
        self._paths = list(paths)

    def run(self) -> None:  # pragma: no cover - exécuté dans un thread Qt
        names: set = set()
        errors: List[str] = []
        for path in self._paths:
            try:
                names.update(list_channels(path))
            except Exception as exc:
                errors.append("{} : {}".format(os.path.basename(path), exc))
        if errors and not names:
            self.failed.emit("\n".join(errors))
        else:
            self.found.emit(sorted(names))


class AnalysisRunner(QtCore.QThread):
    """Exécute la chaîne d'analyse sans figer l'interface."""

    message = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str, str)

    def __init__(self, paths, mapping, mode_key, raster, method, threshold, parent=None):
        super().__init__(parent)
        self._arguments = (list(paths), dict(mapping), mode_key, raster, method, threshold)

    def run(self) -> None:  # pragma: no cover - exécuté dans un thread Qt
        paths, mapping, mode_key, raster, method, threshold = self._arguments
        try:
            result = analyse(
                paths, mapping, mode_key,
                raster=raster, regression_method=method, threshold=threshold,
                log=self.message.emit,
            )
        except DataError as exc:
            self.failed.emit(str(exc), "")
        except MemoryError:
            self.failed.emit(
                "Mémoire insuffisante pour traiter ces fichiers.\n"
                "Augmentez le pas de rééchantillonnage ou traitez moins de "
                "fichiers à la fois.", traceback.format_exc(),
            )
        except Exception as exc:
            self.failed.emit(
                "Erreur inattendue pendant l'analyse :\n{}".format(exc),
                traceback.format_exc(),
            )
        else:
            self.done.emit(result)


class MainWindow(QtWidgets.QMainWindow):
    """Fenêtre principale de l'application."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("{} — v{}".format(APP_TITLE, APP_VERSION))
        self.resize(1480, 900)
        self.setMinimumSize(1100, 700)

        self.files: List[str] = []
        self.channels: List[str] = []
        self.result: Optional[AnalysisResult] = None
        self.scanner: Optional[ChannelScanner] = None
        self.runner: Optional[AnalysisRunner] = None
        self.settings = QtCore.QSettings(ORG_NAME, APP_NAME)

        self._build_ui()
        self._build_menu()
        self._restore_settings()
        self._show_placeholder()

    # ------------------------------------------------------------------ #
    #  Construction de l'interface
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        self.setStyleSheet(STYLESHEET)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(self._build_control_panel())
        splitter.addWidget(self._build_output_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([470, 1010])
        self.setCentralWidget(splitter)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)                 # défilement indéterminé
        self.progress.setMaximumWidth(180)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Prêt — sélectionnez vos fichiers d'acquisition.")

    def _build_control_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(10, 6, 10, 10)
        layout.setSpacing(10)

        # --- 1. Fichiers ------------------------------------------------
        files_box = QtWidgets.QGroupBox("1 · Fichiers d'acquisition")
        files_layout = QtWidgets.QVBoxLayout(files_box)

        self.button_select = QtWidgets.QPushButton("Sélectionner les fichiers d'acquisition…")
        self.button_select.setToolTip("Formats acceptés : .mf4 / .mdf / .dat et .csv / .txt")
        self.button_select.clicked.connect(self.select_files)
        files_layout.addWidget(self.button_select)

        self.list_files = QtWidgets.QListWidget()
        self.list_files.setMaximumHeight(110)
        self.list_files.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list_files.setToolTip("Les fichiers sont concaténés après synchronisation.")
        files_layout.addWidget(self.list_files)

        buttons = QtWidgets.QHBoxLayout()
        self.button_remove = QtWidgets.QPushButton("Retirer")
        self.button_remove.clicked.connect(self.remove_selected_files)
        self.button_clear = QtWidgets.QPushButton("Tout effacer")
        self.button_clear.clicked.connect(self.clear_files)
        buttons.addWidget(self.button_remove)
        buttons.addWidget(self.button_clear)
        buttons.addStretch(1)
        files_layout.addLayout(buttons)

        self.label_channels = QtWidgets.QLabel("Aucun fichier sélectionné.")
        self.label_channels.setObjectName("hint")
        self.label_channels.setWordWrap(True)
        files_layout.addWidget(self.label_channels)
        layout.addWidget(files_box)

        # --- 2. Mapping des signaux -------------------------------------
        mapping_box = QtWidgets.QGroupBox("2 · Mapping des signaux")
        form = QtWidgets.QFormLayout(mapping_box)
        form.setLabelAlignment(QtCore.Qt.AlignLeft)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

        self.fields: Dict[str, QtWidgets.QLineEdit] = {}
        for role in (ROLE_REF_G, ROLE_REF_D, ROLE_MES_G, ROLE_MES_D):
            field_widget = QtWidgets.QLineEdit()
            field_widget.setPlaceholderText("ex. {}".format(ROLE_PLACEHOLDERS[role]))
            field_widget.setClearButtonEnabled(True)
            field_widget.returnPressed.connect(self.run_analysis)
            self.fields[role] = field_widget
            form.addRow(ROLE_LABELS[role] + " :", field_widget)

        hint = QtWidgets.QLabel(
            "Les noms sont recherchés tels quels dans les fichiers "
            "(complétion automatique après sélection)."
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        form.addRow(hint)
        layout.addWidget(mapping_box)

        # --- 3. Paramètres ----------------------------------------------
        parameters_box = QtWidgets.QGroupBox("3 · Paramètres d'analyse")
        parameters = QtWidgets.QFormLayout(parameters_box)
        parameters.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)

        self.combo_mode = QtWidgets.QComboBox()
        for mode in MODES:
            self.combo_mode.addItem(mode.label, mode.key)
        self.combo_mode.setToolTip(
            "Essieu complet : somme des voies G et D après synchronisation.\n"
            "Symétrie : compare la mesure embarquée gauche à la droite."
        )
        parameters.addRow("Type d'analyse :", self.combo_mode)

        self.combo_regression = QtWidgets.QComboBox()
        self.combo_regression.addItems(REGRESSION_METHODS)
        self.combo_regression.setToolTip(
            "Deming : erreurs sur les deux axes (recommandé banc / embarqué).\n"
            "Passing-Bablok : non paramétrique, robuste aux points aberrants.\n"
            "OLS : moindres carrés classiques (scipy.stats.linregress)."
        )
        parameters.addRow("Régression :", self.combo_regression)

        self.spin_raster = QtWidgets.QDoubleSpinBox()
        self.spin_raster.setRange(0.0, 1000.0)
        self.spin_raster.setDecimals(2)
        self.spin_raster.setSingleStep(1.0)
        self.spin_raster.setSuffix(" ms")
        self.spin_raster.setSpecialValueText("Automatique")
        self.spin_raster.setValue(DEFAULT_RASTER * 1000.0)
        self.spin_raster.setToolTip(
            "Pas de la base de temps commune.\n"
            "« Automatique » reprend le pas le plus fin des signaux."
        )
        parameters.addRow("Rééchantillonnage :", self.spin_raster)

        threshold_row = QtWidgets.QHBoxLayout()
        self.check_threshold = QtWidgets.QCheckBox("Exclure |référence| <")
        self.spin_threshold = QtWidgets.QDoubleSpinBox()
        self.spin_threshold.setRange(0.0, 100000.0)
        self.spin_threshold.setDecimals(1)
        self.spin_threshold.setValue(10.0)
        self.spin_threshold.setSuffix(" " + DEFAULT_UNIT)
        self.spin_threshold.setEnabled(False)
        self.check_threshold.toggled.connect(self.spin_threshold.setEnabled)
        threshold_row.addWidget(self.check_threshold)
        threshold_row.addWidget(self.spin_threshold, 1)
        threshold_container = QtWidgets.QWidget()
        threshold_container.setLayout(threshold_row)
        threshold_row.setContentsMargins(0, 0, 0, 0)
        threshold_container.setToolTip(
            "Écarte les points à couple quasi nul (roue non chargée), "
            "qui gonflent artificiellement la dispersion relative."
        )
        parameters.addRow("Filtre :", threshold_container)
        layout.addWidget(parameters_box)

        # --- 4. Lancement -----------------------------------------------
        self.button_run = QtWidgets.QPushButton("Générer l'Analyse")
        self.button_run.setObjectName("run")
        self.button_run.setShortcut("Ctrl+Return")
        self.button_run.clicked.connect(self.run_analysis)
        layout.addWidget(self.button_run)
        layout.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMinimumWidth(430)
        return scroll

    def _build_output_panel(self) -> QtWidgets.QWidget:
        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)

        figure_widget = QtWidgets.QWidget()
        figure_layout = QtWidgets.QVBoxLayout(figure_widget)
        figure_layout.setContentsMargins(4, 4, 4, 4)
        self.figure = Figure(figsize=(13.0, 5.8), dpi=100, facecolor=C_SURFACE)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(320)
        toolbar = NavigationToolbar(self.canvas, figure_widget)
        figure_layout.addWidget(toolbar)
        figure_layout.addWidget(self.canvas, 1)
        splitter.addWidget(figure_widget)

        results_box = QtWidgets.QGroupBox("Résultats numériques — à reporter dans le tableau du rapport")
        results_layout = QtWidgets.QVBoxLayout(results_box)

        self.text_results = QtWidgets.QPlainTextEdit()
        self.text_results.setReadOnly(True)
        self.text_results.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        font = QtGui.QFont("Consolas")
        font.setStyleHint(QtGui.QFont.TypeWriter)
        font.setPointSize(9)
        self.text_results.setFont(font)
        self.text_results.setPlaceholderText(
            "Les métriques (biais, σd, LoA, pente a, ordonnée b) s'afficheront ici."
        )
        results_layout.addWidget(self.text_results, 1)

        actions = QtWidgets.QHBoxLayout()
        self.button_copy = QtWidgets.QPushButton("Copier les résultats")
        self.button_copy.clicked.connect(self.copy_report)
        self.button_export_report = QtWidgets.QPushButton("Exporter le rapport…")
        self.button_export_report.clicked.connect(self.export_report)
        self.button_export_figure = QtWidgets.QPushButton("Exporter la figure…")
        self.button_export_figure.clicked.connect(self.export_figure)
        self.button_export_data = QtWidgets.QPushButton("Exporter les points (CSV)…")
        self.button_export_data.clicked.connect(self.export_data)
        for button in (self.button_copy, self.button_export_report,
                       self.button_export_figure, self.button_export_data):
            button.setEnabled(False)
            actions.addWidget(button)
        actions.addStretch(1)
        results_layout.addLayout(actions)

        splitter.addWidget(results_box)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([540, 360])
        return splitter

    def _build_menu(self) -> None:
        menu_file = self.menuBar().addMenu("&Fichier")
        action_open = menu_file.addAction("&Ouvrir des acquisitions…")
        action_open.setShortcut(QtGui.QKeySequence.Open)
        action_open.triggered.connect(self.select_files)
        menu_file.addSeparator()
        menu_file.addAction("Exporter la &figure…", self.export_figure)
        menu_file.addAction("Exporter le &rapport…", self.export_report)
        menu_file.addAction("Exporter les &points (CSV)…", self.export_data)
        menu_file.addSeparator()
        action_quit = menu_file.addAction("&Quitter")
        action_quit.setShortcut(QtGui.QKeySequence.Quit)
        action_quit.triggered.connect(self.close)

        menu_help = self.menuBar().addMenu("&Aide")
        menu_help.addAction("&À propos", self.show_about)

    def _show_placeholder(self) -> None:
        """Message d'accueil affiché à la place de la figure."""
        self.figure.clear()
        self.figure.set_facecolor(C_SURFACE)
        self.figure.text(
            0.5, 0.55, "Régression linéaire  ·  Bland-Altman",
            ha="center", va="center", fontsize=16, color=C_INK_SOFT,
        )
        self.figure.text(
            0.5, 0.44,
            "Sélectionnez vos fichiers, renseignez le mapping des signaux,\n"
            "puis cliquez sur « Générer l'Analyse ».",
            ha="center", va="center", fontsize=10.5, color=C_INK_SOFT,
        )
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ #
    #  Gestion des fichiers
    # ------------------------------------------------------------------ #
    def select_files(self) -> None:
        last_directory = self.settings.value("last_directory", "", type=str)
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Sélectionner les fichiers d'acquisition", last_directory,
            "Acquisitions (*.mf4 *.mdf *.mdf4 *.dat *.csv *.txt *.tsv);;"
            "Fichiers MDF/MF4 (*.mf4 *.mdf *.mdf4 *.dat);;"
            "Fichiers CSV (*.csv *.txt *.tsv);;Tous les fichiers (*)",
        )
        if paths:
            self.add_files(paths)

    def add_files(self, paths: Sequence[str]) -> None:
        added = 0
        for path in paths:
            absolute = os.path.abspath(path)
            if absolute not in self.files:
                self.files.append(absolute)
                added += 1
        if not added:
            return
        self.settings.setValue("last_directory", os.path.dirname(self.files[-1]))
        self._refresh_file_list()
        self.scan_channels()

    def remove_selected_files(self) -> None:
        for item in self.list_files.selectedItems():
            path = item.data(QtCore.Qt.UserRole)
            if path in self.files:
                self.files.remove(path)
        self._refresh_file_list()

    def clear_files(self) -> None:
        self.files.clear()
        self.channels = []
        self._refresh_file_list()
        self.label_channels.setText("Aucun fichier sélectionné.")

    def _refresh_file_list(self) -> None:
        self.list_files.clear()
        for path in self.files:
            item = QtWidgets.QListWidgetItem(os.path.basename(path))
            item.setData(QtCore.Qt.UserRole, path)
            item.setToolTip(path)
            self.list_files.addItem(item)
        self.statusBar().showMessage(
            "{} fichier(s) sélectionné(s).".format(len(self.files))
            if self.files else "Prêt — sélectionnez vos fichiers d'acquisition."
        )

    def scan_channels(self) -> None:
        """Inventorie les signaux disponibles pour alimenter la complétion."""
        if not self.files:
            return
        self.label_channels.setText("Lecture de la liste des signaux…")
        self.scanner = ChannelScanner(self.files, self)
        self.scanner.found.connect(self._on_channels_found)
        self.scanner.failed.connect(self._on_channels_failed)
        self.scanner.start()

    def _on_channels_found(self, names: list) -> None:
        self.channels = [str(name) for name in names]
        for line_edit in self.fields.values():
            completer = QtWidgets.QCompleter(self.channels, line_edit)
            completer.setCaseSensitivity(QtCore.Qt.CaseInsensitive)
            completer.setFilterMode(QtCore.Qt.MatchContains)
            completer.setCompletionMode(QtWidgets.QCompleter.PopupCompletion)
            completer.setMaxVisibleItems(15)
            line_edit.setCompleter(completer)

        filled = 0
        for role, name in guess_mapping(self.channels).items():
            widget = self.fields.get(role)
            if widget is not None and not widget.text().strip():
                widget.setText(name)
                filled += 1

        message = "{} signaux disponibles (complétion active).".format(len(self.channels))
        if filled:
            message += " {} champ(s) pré-rempli(s) automatiquement.".format(filled)
        self.label_channels.setText(message)

    def _on_channels_failed(self, message: str) -> None:
        self.channels = []
        self.label_channels.setText("Liste des signaux indisponible :\n{}".format(message))

    # ------------------------------------------------------------------ #
    #  Analyse
    # ------------------------------------------------------------------ #
    def run_analysis(self) -> None:
        if self.runner is not None and self.runner.isRunning():
            return
        if not self.files:
            QtWidgets.QMessageBox.warning(
                self, APP_NAME,
                "Sélectionnez au moins un fichier d'acquisition avant de lancer "
                "l'analyse.",
            )
            return

        mode = MODES_BY_KEY[self.combo_mode.currentData()]
        mapping = {role: widget.text().strip() for role, widget in self.fields.items()}
        missing = [ROLE_LABELS[role] for role in mode.roles if not mapping.get(role)]
        if missing:
            QtWidgets.QMessageBox.warning(
                self, APP_NAME,
                "L'analyse « {} » nécessite les champs suivants :\n  • {}".format(
                    mode.label, "\n  • ".join(missing)
                ),
            )
            return

        raster = self.spin_raster.value() / 1000.0
        threshold = self.spin_threshold.value() if self.check_threshold.isChecked() else 0.0

        self._set_busy(True)
        self.text_results.setPlainText("Analyse en cours…\n")
        self.runner = AnalysisRunner(
            self.files, mapping, mode.key, raster,
            self.combo_regression.currentText(), threshold, self,
        )
        self.runner.message.connect(self._on_progress)
        self.runner.done.connect(self._on_analysis_done)
        self.runner.failed.connect(self._on_analysis_failed)
        self.runner.finished.connect(lambda: self._set_busy(False))
        self.runner.start()

    def _set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.button_run.setEnabled(not busy)
        self.button_run.setText("Analyse en cours…" if busy else "Générer l'Analyse")
        if busy:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _on_progress(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    def _on_analysis_done(self, result: AnalysisResult) -> None:
        self.result = result
        self.text_results.setPlainText(result.report)
        self.text_results.moveCursor(QtGui.QTextCursor.Start)
        try:
            draw_analysis(self.figure, result)
            self.canvas.draw_idle()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, APP_NAME,
                "Les statistiques ont été calculées mais le tracé a échoué :\n{}".format(exc),
            )
        for button in (self.button_copy, self.button_export_report,
                       self.button_export_figure, self.button_export_data):
            button.setEnabled(True)
        self.statusBar().showMessage(
            "Analyse terminée — {} points · biais {:.2f} {} · σd {:.2f} {} · "
            "pente {:.4f}".format(
                result.agreement.n, result.agreement.bias, result.unit,
                result.agreement.sd, result.unit, result.regression.slope,
            ),
            15000,
        )

    def _on_analysis_failed(self, message: str, details: str) -> None:
        self.text_results.setPlainText("Analyse interrompue.\n\n{}".format(message))
        self.statusBar().showMessage("Analyse interrompue.", 10000)
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Critical)
        box.setWindowTitle(APP_NAME)
        box.setText("L'analyse n'a pas abouti.")
        box.setInformativeText(message)
        if details:
            box.setDetailedText(details)
        box.exec_()

    # ------------------------------------------------------------------ #
    #  Exports
    # ------------------------------------------------------------------ #
    def copy_report(self) -> None:
        if self.result is None:
            return
        QtWidgets.QApplication.clipboard().setText(self.result.report)
        self.statusBar().showMessage("Résultats copiés dans le presse-papiers.", 5000)

    def _default_name(self, extension: str) -> str:
        base = "correlation_couple"
        if self.result is not None:
            base = "correlation_{}_{}".format(
                self.result.mode.key, dt.datetime.now().strftime("%Y%m%d_%H%M"),
            )
        directory = self.settings.value("last_directory", "", type=str)
        return os.path.join(directory, base + extension)

    def export_figure(self) -> None:
        if self.result is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Aucune figure à exporter.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Enregistrer la figure", self._default_name(".png"),
            "Image PNG (*.png);;Document PDF (*.pdf);;Image SVG (*.svg)",
        )
        if not path:
            return
        try:
            self.figure.savefig(path, dpi=300, facecolor=C_SURFACE, bbox_inches="tight")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, APP_NAME, "Enregistrement impossible :\n{}".format(exc)
            )
            return
        self.statusBar().showMessage("Figure enregistrée : {}".format(path), 8000)

    def export_report(self) -> None:
        if self.result is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Aucun résultat à exporter.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Enregistrer le rapport", self._default_name(".txt"),
            "Fichier texte (*.txt);;Tous les fichiers (*)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(self.result.report)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, APP_NAME, "Enregistrement impossible :\n{}".format(exc)
            )
            return
        self.statusBar().showMessage("Rapport enregistré : {}".format(path), 8000)

    def export_data(self) -> None:
        if self.result is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, "Aucune donnée à exporter.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Enregistrer les points synchronisés", self._default_name("_points.csv"),
            "Fichier CSV (*.csv);;Tous les fichiers (*)",
        )
        if not path:
            return
        try:
            self.result.dataset.frame.to_csv(path, index=False, sep=";", decimal=",")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(
                self, APP_NAME, "Enregistrement impossible :\n{}".format(exc)
            )
            return
        self.statusBar().showMessage("Points enregistrés : {}".format(path), 8000)

    def show_about(self) -> None:
        QtWidgets.QMessageBox.about(
            self, "À propos",
            "<b>{}</b> — version {}<br><br>"
            "Comparaison d'une mesure de couple embarquée à une référence banc "
            "sur arbres de transmission.<br><br>"
            "Concordance : Bland &amp; Altman (biais, σd, limites d'accord et "
            "leurs intervalles de confiance à 95 %).<br>"
            "Caractéristique statique : régression de Deming, de Passing-Bablok "
            "ou OLS.<br><br>"
            "Python {} · matplotlib {} · asammdf {}<br>"
            "Application locale — aucune donnée ne quitte le poste.".format(
                APP_TITLE, APP_VERSION,
                "{}.{}.{}".format(*sys.version_info[:3]), matplotlib.__version__,
                "non installé (fichiers CSV uniquement)" if not HAVE_ASAMMDF
                else getattr(sys.modules.get("asammdf"), "__version__", "installé"),
            ),
        )

    # ------------------------------------------------------------------ #
    #  Persistance des réglages
    # ------------------------------------------------------------------ #
    def _restore_settings(self) -> None:
        for role, widget in self.fields.items():
            widget.setText(self.settings.value("mapping/" + role, ROLE_PLACEHOLDERS[role], type=str))
        mode_key = self.settings.value("mode", MODES[0].key, type=str)
        index = self.combo_mode.findData(mode_key)
        if index >= 0:
            self.combo_mode.setCurrentIndex(index)
        method = self.settings.value("regression", REGRESSION_METHODS[0], type=str)
        if method in REGRESSION_METHODS:
            self.combo_regression.setCurrentText(method)
        self.spin_raster.setValue(
            self.settings.value("raster_ms", DEFAULT_RASTER * 1000.0, type=float)
        )

    def _save_settings(self) -> None:
        for role, widget in self.fields.items():
            self.settings.setValue("mapping/" + role, widget.text())
        self.settings.setValue("mode", self.combo_mode.currentData())
        self.settings.setValue("regression", self.combo_regression.currentText())
        self.settings.setValue("raster_ms", self.spin_raster.value())

    def closeEvent(self, event) -> None:  # noqa: N802 (API Qt)
        self._save_settings()
        for worker in (self.scanner, self.runner):
            if worker is not None and worker.isRunning():
                worker.quit()
                worker.wait(2000)
        super().closeEvent(event)


# =========================================================================== #
#                                                                             #
#   6.  JEU DE DÉMONSTRATION, AUTOTEST ET POINT D'ENTRÉE                      #
#                                                                             #
# =========================================================================== #
def generate_demo_files(directory: str, seed: int = 12345) -> List[str]:
    """Crée deux fichiers CSV de démonstration (aucun banc requis pour essayer).

    Les signaux simulent un roulage : couple de référence banc bruité et mesure
    embarquée affectée d'un gain, d'un offset et d'un bruit plus important.
    Le second fichier utilise le format français (« ; » et virgule décimale)
    afin d'exercer la lecture des exports européens.
    """
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: List[str] = []

    for index, (name, rate, duration, separator, decimal) in enumerate(
        (("essai_demo_01.csv", 100.0, 120.0, ",", "."),
         ("essai_demo_02.csv", 50.0, 90.0, ";", ",")),
    ):
        samples = int(rate * duration)
        time = np.arange(samples) / rate

        # Couple « vrai » : sollicitations lentes + relances + montée en charge.
        true_left = (
            420.0 * np.sin(2.0 * np.pi * 0.045 * time + 0.4 * index)
            + 260.0 * np.sin(2.0 * np.pi * 0.011 * time + 1.1)
            + 90.0 * np.sin(2.0 * np.pi * 0.31 * time)
            + 3.0 * time
        )
        true_right = 0.94 * true_left + 35.0 * np.sin(2.0 * np.pi * 0.02 * time + 0.7)

        # Banc de référence : très peu bruité.
        reference_left = true_left + rng.normal(0.0, 2.0, samples)
        reference_right = true_right + rng.normal(0.0, 2.0, samples)

        # Mesure embarquée : gain, offset, bruit et légère dérive thermique.
        drift = 0.02 * time
        measure_left = 1.018 * true_left - 3.5 + drift + rng.normal(0.0, 6.5, samples)
        measure_right = 0.995 * true_right + 2.2 + drift + rng.normal(0.0, 6.5, samples)

        frame = pd.DataFrame(
            {
                "Time": time,
                ROLE_PLACEHOLDERS[ROLE_REF_G]: reference_left,
                ROLE_PLACEHOLDERS[ROLE_REF_D]: reference_right,
                ROLE_PLACEHOLDERS[ROLE_MES_G]: measure_left,
                ROLE_PLACEHOLDERS[ROLE_MES_D]: measure_right,
            }
        ).round(4)

        path = os.path.join(directory, name)
        frame.to_csv(path, index=False, sep=separator, decimal=decimal)
        paths.append(path)

    return paths


def _safe_print(text: str) -> None:
    """Affiche du texte accentué même sur une console Windows en cp1252."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    sys.stdout.write(text.encode(encoding, errors="replace").decode(encoding) + "\n")


def run_selftest(directory: Optional[str] = None) -> int:
    """Vérifie toute la chaîne sans interface : lecture, stats, tracé.

    Utile pour valider l'installation des dépendances sur un poste.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    directory = directory or os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_data")
    _safe_print("Génération du jeu de démonstration dans {}…".format(directory))
    paths = generate_demo_files(directory)
    for path in paths:
        _safe_print("  - {} ({:.1f} ko)".format(path, os.path.getsize(path) / 1024.0))

    mapping = {role: ROLE_PLACEHOLDERS[role] for role in ROLE_PLACEHOLDERS}
    failures = 0

    for mode in MODES:
        for method in REGRESSION_METHODS:
            try:
                result = analyse(
                    paths, mapping, mode.key,
                    raster=DEFAULT_RASTER, regression_method=method,
                )
            except Exception as exc:
                failures += 1
                _safe_print("[ÉCHEC] {} / {} : {}".format(mode.label, method, exc))
                continue
            _safe_print(
                "[OK] {:<32} {:<22} n={:<7} biais={:+8.3f}  sd={:7.3f}  "
                "a={:.5f}  b={:+8.3f}".format(
                    mode.label, method, result.agreement.n, result.agreement.bias,
                    result.agreement.sd, result.regression.slope, result.regression.intercept,
                )
            )

    # Rapport complet et figure pour le mode « essieu complet ».
    result = analyse(paths, mapping, "essieu", regression_method="Deming")
    _safe_print("\n" + result.report)

    figure = Figure(figsize=(13.0, 5.8), dpi=110, facecolor=C_SURFACE)
    FigureCanvasAgg(figure)
    draw_analysis(figure, result)
    figure_path = os.path.join(directory, "apercu_analyse.png")
    figure.savefig(figure_path, dpi=140, facecolor=C_SURFACE)
    _safe_print("Figure de contrôle enregistrée : {}".format(figure_path))

    if failures:
        _safe_print("\n{} configuration(s) en échec.".format(failures))
        return 1
    _safe_print("\nAutotest terminé avec succès.")
    return 0


def _install_excepthook(window: "MainWindow") -> None:
    """Affiche les erreurs non rattrapées dans une boîte de dialogue."""
    def handler(kind, value, tb):  # pragma: no cover - filet de sécurité
        details = "".join(traceback.format_exception(kind, value, tb))
        sys.stderr.write(details)
        try:
            box = QtWidgets.QMessageBox(window)
            box.setIcon(QtWidgets.QMessageBox.Critical)
            box.setWindowTitle(APP_NAME)
            box.setText("Une erreur inattendue s'est produite.")
            box.setInformativeText(str(value))
            box.setDetailedText(details)
            box.exec_()
        except Exception:
            pass

    sys.excepthook = handler


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Point d'entrée : analyse les arguments puis lance l'interface."""
    parser = argparse.ArgumentParser(
        description="Analyse de corrélation des mesures de couple sur arbres de "
                    "transmission (Bland-Altman + régression).",
    )
    parser.add_argument(
        "files", nargs="*",
        help="Fichiers d'acquisition à pré-charger (.mf4, .mdf, .dat, .csv, .txt).",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Génère un jeu de données de démonstration et le pré-charge.",
    )
    parser.add_argument(
        "--selftest", action="store_true",
        help="Vérifie l'installation et la chaîne de calcul sans ouvrir l'interface.",
    )
    parser.add_argument(
        "--demo-dir", default=None,
        help="Dossier où écrire le jeu de démonstration (par défaut ./demo_data).",
    )
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    if arguments.selftest:
        return run_selftest(arguments.demo_dir)

    application = QtWidgets.QApplication(sys.argv)
    application.setApplicationName(APP_NAME)
    application.setApplicationDisplayName(APP_TITLE)
    application.setOrganizationName(ORG_NAME)

    window = MainWindow()
    _install_excepthook(window)
    window.show()

    paths = list(arguments.files)
    if arguments.demo:
        directory = arguments.demo_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "demo_data"
        )
        try:
            paths.extend(generate_demo_files(directory))
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                window, APP_NAME,
                "Le jeu de démonstration n'a pas pu être créé :\n{}".format(exc),
            )
    if paths:
        window.add_files(paths)

    return application.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
