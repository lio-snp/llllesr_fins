"""
Main Entry Point for Portfolio Optimization with LESR

Usage:
    python main.py --config configs/config.yaml --experiment_name my_experiment

LESR 投资组合优化主入口。

用法：
    python main.py --config configs/config.yaml --experiment_name my_experiment

流程：
    1. 加载 YAML 配置文件
    2. 创建 LESRController 实例
    3. 运行完整的迭代优化循环
    4. 输出最终测试结果和基线对比
"""

import argparse
import json
import random
import sys
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent / 'core'))

from lesr_controller import LESRController


def make_results_root() -> Path:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return Path(f"results_{run_id}_{suffix}")


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description='LESR Portfolio Optimization')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config YAML file')
    parser.add_argument('--experiment_name', type=str, default='lesr_portfolio',
                        help='Experiment name for results directory')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--results_root', type=str, default=None,
                        help='Root results directory. Defaults to results_<timestamp>_<random>.')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    repro_cfg = config.get('reproducibility', {})
    seed = args.seed if args.seed is not None else int(repro_cfg.get('seed', 42))
    set_global_seed(seed)
    print(f"Global seed: {seed}")

    # Create controller and run
    results_root = Path(args.results_root) if args.results_root else make_results_root()
    experiment_dir = results_root / args.experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    with open(experiment_dir / 'run_metadata.json', 'w') as f:
        json.dump({
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'config': str(Path(args.config)),
            'experiment_name': args.experiment_name,
            'results_root': str(results_root),
            'experiment_dir': str(experiment_dir),
            'seed': seed,
            'tickers': config.get('data', {}).get('tickers', []),
        }, f, indent=2)
    print(f"Results directory: {experiment_dir}")

    controller = LESRController(config, experiment_dir, seed=seed)
    controller.run()


if __name__ == '__main__':
    main()
