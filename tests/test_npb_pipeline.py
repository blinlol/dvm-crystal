import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

from src.feature_extractor import DVMHFeatureSpaceCreator
from src.npb_collector import NpbCoverageCollector
from src.stats_aggregator import DVMHStatsAggregator


def stat_interval(level, time, threads):
    return (
        f"INTERVAL ( NLINE=10 SOURCE=benchmark.f ) LEVEL={level}\n"
        "--- The main characteristics ---\n"
        f"Execution time {time}\nProcessors 1\nThreads amount {threads}\n"
        f"Total time {time}\n--- The comparative characteristics ---\n"
    )


class NpbPipelineTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / 'config.yaml'
        self.config.write_text(yaml.safe_dump({
            'data_aggregation': {
                'cover_directory': str(self.root / 'raw'),
                'results_directory': str(self.root / 'results'),
            },
        }))
        self.aggregator = DVMHStatsAggregator(str(self.config))
        self.features = DVMHFeatureSpaceCreator(config_path=str(self.config))

    def write_run(self, program, params, threads, whole, nested):
        path = self.root / 'results' / program / params / f'p2_t{threads}_1' / 'stat.txt'
        path.parent.mkdir(parents=True)
        path.write_text(
            'Processor system=1\n'
            + stat_interval(0, whole, threads)
            + stat_interval(1, nested, threads)
        )

    def test_times_and_coverage_are_matched_per_case(self):
        program = 'npb_bt_block_precomputed_forcing'
        for case, baseline, parallel in (
            ('param_BL1_CLASSS', 10, 5),
            ('param_BL5_CLASSS', 21, 7),
            ('param_BL1_CLASSW', 48, 12),
        ):
            self.write_run(program, case, 1, baseline, 2)
            self.write_run(program, case, 2, parallel, 2)
        self.write_run('legacy', 'param_N100', 1, 10, 6)
        self.write_run('legacy', 'param_N100', 2, 5, 2)

        for case, sapfor, executed in (
            ('param_BL1_CLASSS', 'ok', 6), ('param_BL5_CLASSS', 'failed', 8),
        ):
            raw = self.root / 'raw' / 'npb' / program / case
            raw.mkdir(parents=True)
            (raw / 'coverage.json').write_text(json.dumps({
                'gcov': 'ok', 'sapfor': sapfor, 'executed_lines': executed, 'executable_lines': 10,
            }))
            (raw / 'info.json').write_text(json.dumps([
                {}, {'program_info': {'parallel_execution_fraction': 0.41}},
            ]))

        data = self.aggregator.aggregate_all_statistics()
        self.assertIn(
            {'BL': 1, 'CLASS': 'S'},
            [launch['params'] for launch in data[program]['program_info']['launches']],
        )
        dataset = self.features.create_dataset_for_training(data)
        parallel = dataset[dataset['launch_threads'] == 2].set_index('parallel_execution_time')
        self.assertEqual(parallel.loc[5, 'target_speedup'], 2)
        self.assertEqual(parallel.loc[7, 'target_speedup'], 3)
        self.assertEqual(parallel.loc[12, 'target_speedup'], 4)
        self.assertEqual(parallel.loc[2, 'target_speedup'], 3)
        self.assertEqual(parallel.loc[5, 'gcov_line_coverage'], 0.6)
        self.assertEqual(parallel.loc[5, 'parallel_execution_fraction'], 0.41)
        self.assertEqual(parallel.loc[7, 'gcov_line_coverage'], 0.8)
        self.assertEqual(parallel.loc[7, 'parallel_execution_fraction'], 0)
        self.assertEqual(parallel.loc[7, 'sapfor_available'], 0)
        self.assertTrue(pd.isna(parallel.loc[12, 'gcov_line_coverage']))
        self.assertEqual(parallel.loc[12, 'param_CLASSW'], 1)

    def test_features_reads_old_class_flags(self):
        program = 'npb_ep'
        launches = [
            {'params': {'CLASSS': True}, 'grid': [1], 'threads': 1, 'execution_time': 4},
            {'params': {'CLASS': 'S'}, 'grid': [1], 'threads': 2, 'execution_time': 2},
        ]
        dataset = self.features.create_feature_space(
            {program: {'program_info': {'launches': launches}}}, program
        )
        self.assertEqual(dataset['target_speedup'].tolist(), [1, 2])
        self.assertEqual(dataset['param_CLASSS'].tolist(), [1, 1])

    def test_missing_outer_interval_has_no_npb_time(self):
        self.assertIsNone(self.aggregator._select_main_block(stat_interval(1, 2, 1), True))

    def test_features_use_only_known_sizes_of_storage_arrays(self):
        static = self.features.extract_static_program_features({'arrays_info': [
            {'dimensions': [2, 3], 'element_size_bytes': 8},
            {'kind': 'template', 'dimensions': [20], 'element_size_bytes': 0},
            {'kind': 'dvm_pointer', 'dimensions': [None, None, None], 'element_size_bytes': 8},
        ]})

        self.assertEqual(static['arrays_count'], 2)
        self.assertEqual(static['total_array_elements'], 6)
        self.assertEqual(static['total_array_size_bytes'], 48)
        self.assertEqual(static['avg_array_size_bytes'], 48)

    def test_failed_retry_replaces_stale_coverage(self):
        destination = self.root / 'raw' / 'npb' / 'npb_ep' / 'param_CLASSS'
        destination.mkdir(parents=True)
        (destination / 'info.json').write_text('[]')
        (destination / 'ep.f.gcov').write_text('old profile')
        collector = NpbCoverageCollector('Sapfor_F', '--coverage')

        with patch.object(collector, '_profile_case'):
            status = collector._collect_case(self.root, destination, {}, {}, 1)

        self.assertEqual(status['gcov'], 'build_failed')
        self.assertFalse((destination / 'info.json').exists())
        self.assertFalse((destination / 'ep.f.gcov').exists())
        self.assertEqual(json.loads((destination / 'coverage.json').read_text()), status)
