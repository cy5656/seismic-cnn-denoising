"""Run the documented experiments using the Python interpreter of the active environment."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WINDOW_COMMANDS = [
    ['src/evaluate_cnn_validation.py'],
    ['src/evaluate_cnn_test.py'],
    ['src/compare_test_bandpass_fulltrace.py'],
]
FULL_COMMANDS = [
    ['src/compare_full_gather_suite.py', '--split', 'test'],
    ['src/compare_bandpass_sensitivity.py'],
    ['src/export_noise_diagnostics.py'],
]
TRAIN_COMMANDS = [
    ['src/train_formal.py'],
    ['src/train_learning_rate.py', '--learning-rate', '0.01'],
    ['src/train_learning_rate.py', '--learning-rate', '0.0001'],
    ['src/summarize_learning_rate.py'],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['windows', 'full', 'retrain'])
    parser.add_argument('--work-dir', type=Path, help='New output workspace for retrain; must not already exist.')
    args = parser.parse_args()
    env = os.environ.copy()
    env['OMP_NUM_THREADS'] = '2'
    env['MKL_NUM_THREADS'] = '2'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    cwd = ROOT
    if args.mode == 'retrain':
        cwd = (args.work_dir or ROOT / 'retraining').expanduser().resolve()
        if cwd.exists():
            parser.error('Retraining workspace already exists; choose a new --work-dir to preserve existing results.')
        cwd.mkdir(parents=True)
        shutil.copytree(ROOT / 'src', cwd / 'src', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        env['SEISMIC_DATA_ROOT'] = str(Path(env.get('SEISMIC_DATA_ROOT', ROOT / 'data/Forward_RTM')).expanduser().resolve())
        commands = TRAIN_COMMANDS
    else:
        if args.work_dir:
            parser.error('--work-dir is only used for retrain.')
        commands = {'windows': WINDOW_COMMANDS,
                    'full': FULL_COMMANDS}[args.mode]
    (cwd / 'results/tables').mkdir(parents=True, exist_ok=True)
    for command in commands:
        print('RUN:', ' '.join([Path(sys.executable).name, *command]), flush=True)
        subprocess.run([sys.executable, '-B', *command], cwd=cwd, env=env, check=True)
    print('Completed:', args.mode, '| output workspace:', cwd, flush=True)


if __name__ == '__main__':
    main()
