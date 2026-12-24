"""Read-only operational checks. Exit 0=pass, 1=attention, 2=error."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone

from src.common import load_config, project_path
from src.artifact_lineage import dataset_identity, verify_receipt


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _summarize_ml_drift(diagnostics_path):
    """Read post-scoring model_diagnostics.json and return a non-blocking (status, detail, action)."""
    try:
        payload = json.loads(diagnostics_path.read_text(encoding='utf-8'))
        drift = payload.get('feature_drift') or {}
        max_psi = None
        max_feature = None
        max_transition = None
        high_features = set()

        transitions = drift.get('transitions')
        if isinstance(transitions, dict):
            for trans_name, trans_block in transitions.items():
                feats = trans_block.get('features') if isinstance(trans_block, dict) else None
                if not isinstance(feats, dict):
                    continue
                for feat_name, stats in feats.items():
                    psi = stats.get('psi') if isinstance(stats, dict) else None
                    if _is_finite_number(psi):
                        if max_psi is None or psi > max_psi:
                            max_psi = float(psi)
                            max_feature = str(feat_name)
                            max_transition = str(trans_name)
                        if psi >= 0.25:
                            high_features.add(str(feat_name))

        summary = drift.get('summary')
        if max_psi is None and isinstance(summary, dict):
            psi = summary.get('max_psi')
            if _is_finite_number(psi):
                max_psi = float(psi)
                max_feature = summary.get('max_psi_feature')
                max_transition = summary.get('max_psi_transition')
            for feat in summary.get('high_psi_features') or []:
                high_features.add(str(feat))

        if max_psi is None and isinstance(drift, dict):
            for feat_name, stats in drift.items():
                if isinstance(stats, dict) and _is_finite_number(stats.get('psi')):
                    psi = float(stats['psi'])
                    if max_psi is None or psi > max_psi:
                        max_psi = psi
                        max_feature = str(feat_name)
                    if psi >= 0.25:
                        high_features.add(str(feat_name))

        if max_psi is None:
            return ('info', 'model_diagnostics.json present with no numeric feature drift PSI metrics.', '')
        location = f"{max_feature} ({max_transition})" if max_transition else str(max_feature)
        if max_psi >= 0.25:
            elevated = ', '.join(sorted(high_features))
            return (
                'info',
                f"Informational ML drift: max PSI={max_psi:.3f} on {location}; elevated PSI (>=0.25) on [{elevated}].",
                'Review outputs/models/model_diagnostics.json; expected tracking shifts (e.g. 2026_ABS_ALIGNMENT on plate_z) are non-blocking.',
            )
        return (
            'pass',
            f"ML feature drift within nominal bounds: max PSI={max_psi:.3f} on {location}.",
            '',
        )
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return ('info', f"Unable to parse model_diagnostics.json (non-blocking): {error}", '')


def inspect_health(config, now=None, max_age_days=2):
    now = now or datetime.now(timezone.utc)
    checks = []
    def add(name, status, detail, action=''):
        checks.append(dict(check=name, status=status, detail=detail, action=action))
    output = project_path(config['paths']['outputs_dir'])
    try:
        identity = dataset_identity(config)
        age = (now.date() - datetime.fromisoformat(identity['data_through']).date()).days
        state = 'error' if age < 0 else 'attention' if age > max_age_days else 'pass'
        add('data_age', state, f"{identity['mode']} data through {identity['data_through']}; {age} calendar days old (UTC).",
            'Check the configured date range and game calendar before refreshing; age alone does not prove missing games.' if state != 'pass' else '')
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        try:
            verify_receipt(output / 'lineage/build_dashboard_snapshot.json', identity, config_hash)
            add('snapshot_lineage', 'pass', 'Snapshot and recursive artifact dependencies match the current dataset.')
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            add('snapshot_lineage', 'error', str(error), 'Rerun the appropriate pipeline workflow; do not reuse stale derived outputs.')
    except Exception as error:
        add('database', 'error', str(error), 'Check the database path and rebuild a versioned dataset.')
    try:
        status = json.loads((output / 'pipeline_status.json').read_text(encoding='utf-8'))
        state = status.get('status', 'unknown')
        severity = 'pass' if state == 'success' else 'error' if state in ('failed', 'interrupted') else 'attention'
        add('last_pipeline', severity, f"{state}; step={status.get('current_step')}; started={status.get('started_at_utc')}; finished={status.get('finished_at_utc')}",
            'Inspect logs and confirm no runner is active before rerunning. A running marker alone does not prove a process is alive.' if severity != 'pass' else '')
    except (OSError, ValueError, AttributeError) as error:
        add('last_pipeline', 'attention', str(error), 'No readable run status; inspect runner logs. Standalone stage runs do not update this record.')
    diagnostics_path = output / 'models' / 'model_diagnostics.json'
    if diagnostics_path.is_file():
        drift_status, drift_detail, drift_action = _summarize_ml_drift(diagnostics_path)
        add('ml_drift', drift_status, drift_detail, drift_action)
    return dict(checked_at_utc=now.isoformat(), max_age_days=max_age_days, checks=checks,
                exit_code=2 if any(c['status']=='error' for c in checks) else 1 if any(c['status']=='attention' for c in checks) else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/pipeline_config.json')
    parser.add_argument('--max-age-days', type=int, default=2)
    args = parser.parse_args()
    if args.max_age_days < 0:
        parser.error('--max-age-days must be nonnegative')
    result = inspect_health(load_config(args.config), max_age_days=args.max_age_days)
    print(json.dumps(result, indent=2))
    return result['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
