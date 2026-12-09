#!/usr/bin/env bash
# Rebuild every table, figure and the report from the archived data (no new simulation).
set -euo pipefail
PY=${PY:-.venv/bin/python}
echo "== unit tests ==";              $PY -m pytest tests -q
echo "== validation ==";              $PY -m src.validation
echo "== errors (recalibrated) ==";   $PY -m src.recalibrate_errors --n-boot 250
echo "== Landau refit ==";            $PY -m src.recompute_landau --order 2 --n-boot 60
echo "== thermodynamical tables ==";  $PY -m src.analyze_thermo --n-boot 60 --wham-max-L 16
echo "== Landau tables ==";           $PY -m src.analyze_landau --window 0.10
echo "== critical temperatures ==";   $PY -m src.critical_temperatures
echo "== bias / estimator checks =="; $PY -m src.bias_checks
echo "== figures ==";                 $PY -m src.make_figures
echo "== manifest + cost ==";         $PY -m src.campaign_info
echo "== report ==";                  $PY -m src.report_builder
