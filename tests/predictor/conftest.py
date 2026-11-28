# -*- coding: utf-8 -*-
"""tests/predictor 的目录级配置。

这个目录是从旧版单机测试脚本演化来的：`modules/` 下放着一批应用源码副本
（config_manager、lottery_judge、lottery_data、predictor_caller、
result_recorder、test_controller），而测试脚本用裸模块名 import 它们
（`from lottery_judge import LotteryJudge`）。

这里显式把 `modules/` 放进 sys.path，让"整目录运行"和"单文件运行"走同一条
导入路径，不再依赖 pytest prepend 导入模式的副作用（此前单跑
`pytest tests/predictor/test_improvements_validation.py` 会因为找不到模块
直接 SystemExit）。
"""

import sys
from pathlib import Path

_MODULES_DIR = str(Path(__file__).resolve().parent / "modules")
if _MODULES_DIR not in sys.path:
    sys.path.insert(0, _MODULES_DIR)
