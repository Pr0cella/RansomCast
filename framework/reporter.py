from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .base import Artifacts, ReporterInterface

import forecast as fc


class SplitReporter(ReporterInterface):
    """Writes predictions.(md|json) and calibration.(md|json) using the forecast.py report generators."""

    def __init__(self, output_dir: Optional[str] = None):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self._output_dir = output_dir or os.path.normpath(os.path.join(script_dir, '..', 'output'))
        os.makedirs(self._output_dir, exist_ok=True)

    def render_predictions(self, artifacts: Artifacts, **kwargs) -> None:
        forecast_results: List[Dict[str, Any]] = kwargs.get('forecast_results', [])
        base = kwargs.get('predictions_base', 'predictions')
        if kwargs.get('export_json', True):
            path = os.path.join(self._output_dir, f"{base}.json")
            fc.generate_risk_report(forecast_results, output_format='json', output_file=path)
            artifacts.predictions_json = path
        if kwargs.get('export_md', True):
            path = os.path.join(self._output_dir, f"{base}.md")
            fc.generate_risk_report(forecast_results, output_format='markdown', output_file=path)
            artifacts.predictions_md = path

    def render_calibration(self, artifacts: Artifacts, **kwargs) -> None:
        assets = os.path.join(self._output_dir, 'calibration_assets')
        if kwargs.get('export_json', True):
            path = os.path.join(self._output_dir, 'calibration.json')
            fc.generate_calibration_report('json', path, assets)
            artifacts.calibration_json = path
        if kwargs.get('export_md', True):
            path = os.path.join(self._output_dir, 'calibration.md')
            fc.generate_calibration_report('markdown', path, assets)
            artifacts.calibration_md = path
        artifacts.calibration_assets_dir = assets
