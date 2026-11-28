# -*- coding: utf-8 -*-
"""
conftest —— tests/predictor/modules 目录的 pytest 采集配置

本目录存放的是历史应用模块的源码副本（config_manager、lottery_judge、
lottery_data、predictor_caller、result_recorder、test_controller），它们属于
被测程序本身，不是测试用例。

其中 test_controller.py 的文件名以 test_ 开头，pytest 会按文件名误把它当成
测试模块收集；而该文件里的 `from config_manager import ...` 导入的是同目录的
源码副本（而非仓库中真正的被测代码），能否导入取决于运行时 sys.path，收集
阶段会直接报错（历史上还与 _old_backup 下的同名文件发生模块名冲突）。

因此这里只做排除、不删除也不修改任何文件。
"""

import sys
from pathlib import Path

# 显式把本目录放进 sys.path：这里的模块互相用裸模块名 import
# （`from lottery_judge import LotteryJudge` 这样的历史写法），
# 不依赖 pytest 的 prepend 导入模式副作用，单文件运行时也能导入。
_MODULES_DIR = str(Path(__file__).resolve().parent)
if _MODULES_DIR not in sys.path:
    sys.path.insert(0, _MODULES_DIR)

# 排除被误收集的源码副本；本目录其余模块文件名不以 test_ 开头，正常不会被收集
collect_ignore = ["test_controller.py"]