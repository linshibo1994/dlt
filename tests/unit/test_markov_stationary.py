#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""马尔可夫稳态分布（随机系统稳态判定公式）的单元测试。"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../backend/app'))

from predictors.markov.stationary import (
    transitions_to_matrix,
    compute_stationary_distribution,
    second_largest_eigenvalue_modulus,
    total_variation_distance,
    stationary_analysis,
)


class TestTransitionsToMatrix:
    """稀疏转移字典转稠密行随机矩阵"""

    def test_full_transition_dict_is_row_stochastic(self):
        transitions = {
            1: {2: 0.5, 3: 0.5},
            2: {1: 1.0},
            3: {3: 1.0},
        }
        matrix = transitions_to_matrix(transitions, 1, 3)
        assert matrix.shape == (3, 3)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0)

    def test_missing_rows_filled_with_uniform(self):
        # 只有号码 1 的转移行，其余行应回退为均匀分布
        transitions = {1: {1: 1.0}}
        matrix = transitions_to_matrix(transitions, 1, 3)
        np.testing.assert_allclose(matrix[0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(matrix[1], [1 / 3] * 3)
        np.testing.assert_allclose(matrix[2], [1 / 3] * 3)

    def test_smoothing_breaks_absorbing_state(self):
        # 吸收态矩阵的平稳分布退化集中在吸收态；平滑后应扩散
        transitions = {1: {1: 1.0}, 2: {1: 1.0}}
        matrix = transitions_to_matrix(transitions, 1, 2, smoothing_alpha=0.1)
        assert matrix[0, 1] > 0
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0)

    def test_out_of_range_entries_ignored(self):
        transitions = {1: {2: 0.5, 99: 0.5}}
        matrix = transitions_to_matrix(transitions, 1, 2)
        # 超出范围的 99 被丢弃后，行重新归一化到 1
        np.testing.assert_allclose(matrix[0], [0.0, 1.0])


class TestComputeStationaryDistribution:
    """幂迭代求解平稳分布"""

    def test_identity_matrix_keeps_uniform(self):
        matrix = np.eye(4)
        pi, iterations, converged = compute_stationary_distribution(matrix)
        assert converged
        np.testing.assert_allclose(pi, np.full(4, 0.25))

    def test_known_stationary_distribution(self):
        # 两状态链 {A, B}: A->B=1, B->A=B=0.5
        # 平稳分布: pi_A = 1/3, pi_B = 2/3
        matrix = np.array([[0.0, 1.0], [0.5, 0.5]])
        pi, iterations, converged = compute_stationary_distribution(matrix)
        assert converged
        np.testing.assert_allclose(pi, [1 / 3, 2 / 3], atol=1e-8)

    def test_result_satisfies_fixed_point(self):
        # 随机行随机矩阵的解应满足 pi = pi @ P
        rng = np.random.default_rng(42)
        raw = rng.random((8, 8)) + 0.05
        matrix = raw / raw.sum(axis=1, keepdims=True)
        pi, _, converged = compute_stationary_distribution(matrix)
        assert converged
        np.testing.assert_allclose(pi @ matrix, pi, atol=1e-8)
        np.testing.assert_allclose(pi.sum(), 1.0, atol=1e-10)

    def test_empty_matrix_returns_empty(self):
        pi, iterations, converged = compute_stationary_distribution(np.zeros((0, 0)))
        assert pi.size == 0
        assert converged


class TestSpectralDiagnostics:
    """判稳诊断：次大特征值模长与总变差距离"""

    def test_second_eigenvalue_of_identity(self):
        # 单位矩阵所有特征值都是 1，剔除 Perron 根后应为 0
        value = second_largest_eigenvalue_modulus(np.eye(5))
        assert value == 0.0

    def test_second_eigenvalue_of_two_state_chain(self):
        # 两状态链 P=[[0,1],[.5,.5]] 特征值为 1 和 -0.5
        matrix = np.array([[0.0, 1.0], [0.5, 0.5]])
        value = second_largest_eigenvalue_modulus(matrix)
        assert abs(value - 0.5) < 1e-8

    def test_periodic_chain_reports_full_slem(self):
        # 两周期链 P=[[0,1],[1,0]] 特征值为 1 和 -1：
        # 只剔 Perron 根，保留 -1，|λ2| 应为 1（链不混合）
        matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
        value = second_largest_eigenvalue_modulus(matrix)
        assert abs(value - 1.0) < 1e-8

    def test_three_cycle_chain_reports_full_slem(self):
        # 三周期链特征值为 1, e^{±2πi/3}（模长全为 1）
        matrix = np.array([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
        ])
        value = second_largest_eigenvalue_modulus(matrix)
        assert abs(value - 1.0) < 1e-8

    def test_total_variation_bounds(self):
        assert total_variation_distance(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0.0
        assert total_variation_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 1.0


class TestStationaryAnalysis:
    """完整稳态分析流程"""

    def test_result_structure(self):
        transitions = {
            1: {1: 0.2, 2: 0.8},
            2: {1: 0.4, 2: 0.6},
        }
        result = stationary_analysis(transitions, 1, 2, current_states=[1])
        assert set(result.keys()) >= {
            'stationary_distribution', 'ranked_numbers', 'matrix_order',
            'iterations', 'converged', 'second_eigenvalue_modulus',
            'spectral_gap', 'tv_distance_current_vs_stationary',
        }
        assert result['matrix_order'] == 2
        assert result['converged']
        # 两状态链 pi = (1/3, 2/3)，最大号码 2 排第一
        assert result['ranked_numbers'][0][0] == 2

    def test_stationary_probability_sum(self):
        transitions = {1: {2: 1.0}, 2: {1: 1.0}}
        result = stationary_analysis(transitions, 1, 2)
        total = sum(result['stationary_distribution'].values())
        assert abs(total - 1.0) < 1e-8

    def test_absorbing_chain_concentrates_without_smoothing(self):
        # alpha=0 时吸收态 1 收编全部概率质量
        transitions = {1: {1: 1.0}, 2: {1: 1.0}}
        result = stationary_analysis(transitions, 1, 2, smoothing_alpha=0.0)
        assert result['stationary_distribution'][1] > 0.99

    def test_invalid_current_states_ignored(self):
        # 不可转换值与越界值被丢弃，不影响其余状态
        transitions = {1: {2: 1.0}, 2: {1: 1.0}}
        result = stationary_analysis(
            transitions, 1, 2, current_states=['x', 99, 1]
        )
        assert 'tv_distance_current_vs_stationary' in result
        current = result['current_distribution']
        assert current[1] == 1.0
        assert current[2] == 0.0

    def test_empty_valid_current_states_skip_tv(self):
        # 全部无效时不输出 TV 字段
        transitions = {1: {2: 1.0}, 2: {1: 1.0}}
        result = stationary_analysis(
            transitions, 1, 2, current_states=['x', 99]
        )
        assert 'tv_distance_current_vs_stationary' not in result

    def test_slem_field_no_float_roundtrip_loss(self):
        # second_eigenvalue_modulus 应为原始值而非 1-spectral_gap 的往返值
        transitions = {1: {1: 0.2, 2: 0.8}, 2: {1: 0.4, 2: 0.6}}
        result = stationary_analysis(transitions, 1, 2)
        slem = result['second_eigenvalue_modulus']
        assert abs(result['spectral_gap'] + slem - 1.0) < 1e-12

    def test_empty_transitions_returns_empty_dict(self):
        assert stationary_analysis({}, 1, 35) == {}


class TestMethodRegistration:
    """CLI 方法注册与路由"""

    def test_markov_stationary_in_category(self):
        from core.method_categories import MARKOV_METHODS, get_method_category
        assert 'markov_stationary' in MARKOV_METHODS
        assert get_method_category('markov_stationary') == '马尔可夫链'

    def test_not_intercepted_by_advanced_methods(self):
        from core.method_categories import ADVANCED_METHODS
        assert 'markov_stationary' not in ADVANCED_METHODS


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
