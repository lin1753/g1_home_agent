"""eval — Phase 4 2×2 消融评测基准、自动化运行器与论文报告分析套件。"""

from eval.tasks import (
    ABLATION_COMBOS,
    BENCHMARK_TASKS,
    CATEGORY_ORDER,
    eval_task_map,
    evaluate_task_outcome,
)

__all__ = [
    "ABLATION_COMBOS",
    "BENCHMARK_TASKS",
    "CATEGORY_ORDER",
    "eval_task_map",
    "evaluate_task_outcome",
]
