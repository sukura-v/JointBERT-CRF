# -*- coding: utf-8 -*-
"""一键复现全流程：数据预处理检查 -> 训练 -> 验证/测试评估 -> 推理示例。

用法：
    python run_all.py                  # 完整流程（含训练）
    python run_all.py --skip_train     # 跳过训练，直接评估已有最佳模型并跑推理
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str], env: dict) -> None:
    print(f"\n{'=' * 60}\n>>> {title}\n>>> {' '.join(cmd)}\n{'=' * 60}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="JointBERT-CRF 全流程一键复现")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--with_ablation", action="store_true", help="额外训练并测试无 CRF 的 Softmax 消融模型")
    args = parser.parse_args()

    env = os.environ.copy()
    # 隔离用户级 site-packages 中可能残缺的其他库
    env["PYTHONNOUSERSITE"] = "1"
    py = sys.executable

    run_step("1/4 生成与验收 S01–S03 预处理数据", [py, "-m", "preprocessing.ontology"], env)
    run_step("1/4 生成 BIO 标注数据", [py, "-m", "preprocessing.annotation"], env)

    if not args.skip_train:
        cmd = [py, "train.py"]
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs)]
        if args.batch_size is not None:
            cmd += ["--batch_size", str(args.batch_size)]
        run_step("2/4 训练最佳 JointBERT-CRF 模型", cmd, env)
    else:
        print("[跳过训练] 使用已有 checkpoints/best_model.pt")

    run_step("3/4 在测试集评估并生成报告", [py, "evaluate.py", "--split", "test"], env)
    # 同步在验证集评估一次（不覆盖 best_val_summary.json），供完整对比报告使用
    run_step("验证集独立评估", [py, "evaluate.py", "--checkpoint", "checkpoints/best_model.pt", "--split", "val"], env)

    run_step(
        "4/4 运行内置推理示例与 OOD 测试并保存结果",
        [py, "predict.py", "--save", "results/predict_demo.json"],
        env,
    )
    run_step("生成 OOD 新句式测试文件", [py, "scripts/eval_ood.py"], env)

    if args.with_ablation:
        run_step(
            "消融实验：训练 Softmax（无 CRF）槽位头模型",
            [py, "train.py", "--no_crf", "--output_dir", "checkpoints_softmax", "--results_dir", "results_softmax"],
            env,
        )
        run_step(
            "消融实验：测试集评估",
            [py, "evaluate.py", "--checkpoint", "checkpoints_softmax/best_model.pt", "--split", "test", "--results_dir", "results_softmax"],
            env,
        )

    run_step("生成完整实验报告（实验报告.md）", [py, "scripts/generate_report.py"], env)


if __name__ == "__main__":
    main()
