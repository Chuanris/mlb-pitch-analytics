import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.health_check import inspect_health


class HealthCheckTests(unittest.TestCase):
    def check(self, state='success', age_date='2026-09-04', receipt_error=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'pipeline_status.json'
            path.write_text(json.dumps({'status':state}))
            before = path.read_bytes()
            with patch('src.health_check.dataset_identity', return_value={'mode':'full','data_through':age_date}), patch('src.health_check.verify_receipt', side_effect=receipt_error):
                result = inspect_health({'paths':{'outputs_dir':str(root)}}, datetime(2026,9,5,tzinfo=timezone.utc))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(list(root.iterdir())), 1)
            return result

    def test_current_verified_success(self):
        self.assertEqual(self.check()['exit_code'], 0)

    def test_old_and_running_require_attention(self):
        self.assertEqual(self.check(age_date='2026-09-01')['exit_code'], 1)
        self.assertEqual(self.check(state='running')['exit_code'], 1)

    def test_failed_or_tampered_is_error(self):
        self.assertEqual(self.check(state='failed')['exit_code'], 2)
        self.assertEqual(self.check(receipt_error=RuntimeError('Artifact changed'))['exit_code'], 2)

    def test_future_data_is_error(self):
        self.assertEqual(self.check(age_date='2026-09-06')['exit_code'], 2)

    def test_health_check_surfaces_ml_drift_as_non_blocking_info(self):
        # Absence of model_diagnostics.json keeps existing check set unchanged.
        baseline = self.check()
        self.assertNotIn('ml_drift', [c['check'] for c in baseline['checks']])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status_path = root / 'pipeline_status.json'
            status_path.write_text(json.dumps({'status': 'success'}), encoding='utf-8')
            models_dir = root / 'models'
            models_dir.mkdir(parents=True, exist_ok=True)
            diag_path = models_dir / 'model_diagnostics.json'

            # High PSI on plate_z (e.g. 2026_ABS_ALIGNMENT regime shift) must be info and exit_code 0.
            high_drift_payload = {
                'generated_at_utc': '2026-09-05T00:00:00+00:00',
                'feature_drift': {
                    'transitions': {
                        'train_to_test': {
                            'features': {
                                'release_speed': {'psi': 0.02, 'ks_statistic': 0.01},
                                'plate_z': {'psi': 0.42, 'ks_statistic': 0.28},
                            }
                        }
                    },
                    'summary': {
                        'max_psi': 0.42,
                        'max_psi_feature': 'plate_z',
                        'max_psi_transition': 'train_to_test',
                        'high_psi_features': ['plate_z'],
                    },
                },
            }
            diag_path.write_text(json.dumps(high_drift_payload), encoding='utf-8')
            before_diag = diag_path.read_bytes()
            with patch(
                'src.health_check.dataset_identity',
                return_value={'mode': 'full', 'data_through': '2026-09-04'},
            ), patch('src.health_check.verify_receipt', side_effect=None):
                result = inspect_health(
                    {'paths': {'outputs_dir': str(root)}},
                    datetime(2026, 9, 5, tzinfo=timezone.utc),
                )
            self.assertEqual(diag_path.read_bytes(), before_diag)
            self.assertEqual(result['exit_code'], 0)
            drift_checks = [c for c in result['checks'] if c['check'] == 'ml_drift']
            self.assertEqual(len(drift_checks), 1)
            self.assertEqual(drift_checks[0]['status'], 'info')
            self.assertIn('plate_z', drift_checks[0]['detail'])

            # Low PSI across all features reports pass/info and keeps exit_code 0.
            low_drift_payload = {
                'generated_at_utc': '2026-09-05T00:00:00+00:00',
                'feature_drift': {
                    'transitions': {
                        'train_to_test': {
                            'features': {
                                'release_speed': {'psi': 0.02, 'ks_statistic': 0.01},
                                'plate_z': {'psi': 0.03, 'ks_statistic': 0.02},
                            }
                        }
                    },
                    'summary': {
                        'max_psi': 0.03,
                        'max_psi_feature': 'plate_z',
                        'max_psi_transition': 'train_to_test',
                        'high_psi_features': [],
                    },
                },
            }
            diag_path.write_text(json.dumps(low_drift_payload), encoding='utf-8')
            with patch(
                'src.health_check.dataset_identity',
                return_value={'mode': 'full', 'data_through': '2026-09-04'},
            ), patch('src.health_check.verify_receipt', side_effect=None):
                low_result = inspect_health(
                    {'paths': {'outputs_dir': str(root)}},
                    datetime(2026, 9, 5, tzinfo=timezone.utc),
                )
            self.assertEqual(low_result['exit_code'], 0)
            low_drift_checks = [c for c in low_result['checks'] if c['check'] == 'ml_drift']
            self.assertEqual(len(low_drift_checks), 1)
            self.assertIn(low_drift_checks[0]['status'], ('pass', 'info'))

            # Malformed diagnostics JSON also stays strictly non-blocking.
            diag_path.write_text('{not valid json', encoding='utf-8')
            with patch(
                'src.health_check.dataset_identity',
                return_value={'mode': 'full', 'data_through': '2026-09-04'},
            ), patch('src.health_check.verify_receipt', side_effect=None):
                bad_result = inspect_health(
                    {'paths': {'outputs_dir': str(root)}},
                    datetime(2026, 9, 5, tzinfo=timezone.utc),
                )
            self.assertEqual(bad_result['exit_code'], 0)
            bad_drift_checks = [c for c in bad_result['checks'] if c['check'] == 'ml_drift']
            self.assertEqual(len(bad_drift_checks), 1)
            self.assertEqual(bad_drift_checks[0]['status'], 'info')


