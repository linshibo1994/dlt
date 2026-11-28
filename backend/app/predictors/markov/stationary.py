# -*- coding: utf-8 -*-
"""随机系统稳态判定公式实现（马尔可夫链平稳分布）。

对历史开奖构建的号码转移概率矩阵 P，通过幂迭代求解平稳分布
pi = pi @ P（行随机矩阵的左特征向量，对应特征值 1），
并给出判稳诊断：次大特征值模长（谱隙）、收敛所需迭代数、
当前期分布与稳态的偏差（总变差距离）。

稳态分布回答的是"若转移结构长期保持，各号码的长期出现占比"，
是转移结构收敛性质的描述，不是对下一期开奖的预测。
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


def transitions_to_matrix(transitions: Dict[int, Dict[int, float]],
                          min_num: int, max_num: int,
                          smoothing_alpha: float = 0.0) -> np.ndarray:
    """将稀疏转移概率字典构建为稠密行随机矩阵。

    行号/列号即号码（min_num..max_num）。缺失行按均匀分布填充；
    smoothing_alpha > 0 时对每行做加性平滑，避免吸收态导致的退化。
    """
    size = max_num - min_num + 1
    matrix = np.zeros((size, size), dtype=float)
    uniform = 1.0 / size

    for state, row in transitions.items():
        try:
            i = int(state) - min_num
        except (TypeError, ValueError):
            continue
        if not (0 <= i < size) or not isinstance(row, dict):
            continue

        for next_state, prob in row.items():
            try:
                j = int(next_state) - min_num
            except (TypeError, ValueError):
                continue
            if 0 <= j < size:
                matrix[i, j] = float(prob)

    for i in range(size):
        row_sum = matrix[i].sum()
        if smoothing_alpha > 0:
            matrix[i] = (matrix[i] + smoothing_alpha) / (row_sum + smoothing_alpha * size)
        elif row_sum > 0:
            matrix[i] /= row_sum
        else:
            matrix[i] = uniform

    return matrix


def compute_stationary_distribution(matrix: np.ndarray,
                                    max_iterations: int = 1000,
                                    tolerance: float = 1e-10
                                    ) -> Tuple[np.ndarray, int, bool]:
    """幂迭代求解平稳分布 pi = pi @ P。

    返回 (pi, 迭代次数, 是否收敛)。
    初始分布取均匀分布；对行随机矩阵，若链不可约且非周期，
    幂迭代收敛到唯一平稳分布。不可约性不足时会停在混合极限环上，
    converged=False 提示结果仅为近似。
    """
    size = matrix.shape[0]
    if size == 0:
        return np.array([]), 0, True

    pi = np.full(size, 1.0 / size, dtype=float)
    if size == 1:
        return pi, 0, True

    for iteration in range(1, max_iterations + 1):
        new_pi = pi @ matrix
        # 防止浮点漂移破坏归一化
        new_pi /= new_pi.sum()
        if np.abs(new_pi - pi).max() < tolerance:
            return new_pi, iteration, True
        pi = new_pi

    return pi, max_iterations, False


def second_largest_eigenvalue_modulus(matrix: np.ndarray) -> float:
    """计算次大特征值模长 |lambda_2|（SLEM，谱参数）。

    只剔除 Perron 根（模长接近 1 的正实特征值，即主特征值 1），
    保留模长为 1 的负实/复特征值——它们对应周期链（如两周期链
    [[0,1],[1,0]] 的特征值 -1），此时 |lambda_2| = 1 表示链不混合。

    |lambda_2| 越接近 1 收敛越慢（谱隙越小），
    接近 0 表示任意初始分布一步混合到位。
    """
    eigenvalues = np.linalg.eigvals(matrix)
    # Perron 根判据：模长接近 1 且虚部接近 0 的正实特征值
    is_perron = (
        (np.abs(eigenvalues.real) > 1.0 - 1e-8)
        & (np.abs(eigenvalues.imag) < 1e-8)
        & (eigenvalues.real > 0)
    )
    remaining = np.sort(np.abs(eigenvalues[~is_perron]))
    if remaining.size == 0:
        return 0.0
    return float(min(remaining[-1], 1.0))


def total_variation_distance(p: np.ndarray, q: np.ndarray) -> float:
    """总变差距离 TV(p, q) = 0.5 * sum |p_i - q_i|。"""
    return float(0.5 * np.abs(p - q).sum())


def stationary_analysis(transitions: Dict[int, Dict[int, float]],
                        min_num: int, max_num: int,
                        current_states: Optional[List[int]] = None,
                        smoothing_alpha: float = 0.05,
                        max_iterations: int = 1000,
                        tolerance: float = 1e-10) -> Dict:
    """完整稳态分析：构建矩阵、求平稳分布、判稳诊断。

    Args:
        transitions: markov_analysis() 产出的转移概率字典
        min_num / max_num: 号码范围（前区 1-35，后区 1-12）
        current_states: 最新一期号码（用于计算当前分布与稳态的偏差）
        smoothing_alpha: 加性平滑系数（吸收态防护）

    Returns:
        包含稳态分布、判稳指标与排名的字典；输入为空时返回空字典。
    """
    if not transitions:
        return {}

    matrix = transitions_to_matrix(transitions, min_num, max_num, smoothing_alpha)
    pi, iterations, converged = compute_stationary_distribution(
        matrix, max_iterations, tolerance
    )
    slem = second_largest_eigenvalue_modulus(matrix)
    spectral_gap = 1.0 - slem

    size = max_num - min_num + 1
    stationary = {min_num + i: float(pi[i]) for i in range(size)}
    ranked = sorted(stationary.items(), key=lambda item: item[1], reverse=True)

    result = {
        'stationary_distribution': stationary,
        'ranked_numbers': ranked,
        'matrix_order': size,
        'iterations': iterations,
        'converged': converged,
        'second_eigenvalue_modulus': slem,
        'spectral_gap': spectral_gap,
        'smoothing_alpha': smoothing_alpha,
        'relaxation_time': 1.0 / max(spectral_gap, 1e-12),
    }

    if current_states:
        current = np.zeros(size, dtype=float)
        valid = []
        for s in current_states:
            try:
                s_int = int(s)
            except (TypeError, ValueError):
                continue
            if min_num <= s_int <= max_num:
                valid.append(s_int)
        if valid:
            current[[s - min_num for s in valid]] = 1.0 / len(valid)
            result['current_distribution'] = {
                min_num + i: float(current[i]) for i in range(size)
            }
            result['tv_distance_current_vs_stationary'] = total_variation_distance(
                current, pi
            )

    return result
