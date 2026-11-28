# -*- coding: utf-8 -*-
"""批量预测 / 运行存证 / 超几何基线 / 历史查询过滤的最小单元测试。

不依赖 TensorFlow：批量预测使用假的 PredictorService，历史查询使用假的
DataManager；超几何基线是纯组合数学。
"""

from __future__ import annotations

import email.message
import json
import math

import anyio
import httpx
import pandas as pd
import pytest

from backend.api import run_store, schemas
from backend.api import server
from backend.evaluation.baselines import (
    back_baseline,
    front_baseline,
    hypergeometric_baseline,
    hypergeometric_expected_hits,
    hypergeometric_probability,
)
from backend.evaluation.rolling import clamp_issues, normalize_methods


class FakePredictorService:
    """模拟 PredictorService：frequency 抛错，compound 返回复式，其余返回单注。"""

    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.calls = []
        self.delay_seconds = delay_seconds

    def predict(self, payload):
        import time

        self.calls.append(dict(payload))
        if self.delay_seconds:
            time.sleep(self.delay_seconds)

        method = payload['method']
        if method == 'frequency':
            raise RuntimeError('模拟算法失败')
        if method == 'compound':
            return {
                'mode': 'compound',
                'predictions': [],
                'compound': {
                    'front_balls': [1, 3, 6, 10, 33],
                    'back_balls': [1, 2, 4],
                    'front_count': 5,
                    'back_count': 3,
                    'total_combinations': 3,
                    'total_cost': 9,
                    'confidence': 0.8,
                    'method': '基础分析器复式预测',
                    'analysis_periods': 100,
                    'timestamp': '2026-11-10T12:00:00+08:00',
                    'details': None,
                    'raw': None,
                },
            }
        return {
            'mode': 'traditional',
            'predictions': [
                {
                    'front_balls': [1 + offset, 2 + offset, 3 + offset, 4 + offset, 5 + offset],
                    'back_balls': [6, 7],
                    'method': method,
                    'confidence': 0.5,
                    'details': {'note': 'fake'},
                }
                for offset in range(max(1, int(payload.get('count', 1) or 1)))
            ],
        }


class FakeDataManager:
    """只提供 /api/data/history 需要的 get_data / parse_balls。"""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def get_data(self):
        return self._frame

    def parse_balls(self, row):
        front = [int(item) for item in str(row['front_balls']).split()]
        back = [int(item) for item in str(row['back_balls']).split()]
        return front, back


def _asgi_request(method: str, path: str, json_body=None):
    """绕过 TestClient 直接走 ASGI 路由。

    starlette 0.35 的 TestClient 与本机 httpx 0.28 不兼容（__init__ 不接受 app=），
    因此用 ASGITransport 发真实请求，同时不触发 app 的 startup 后台调度。
    """

    async def _run():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url='http://test') as client:
            return await client.request(method, path, json=json_body)

    return anyio.run(_run)


@pytest.fixture()
def run_records_dir(tmp_path, monkeypatch):
    """把运行存证目录重定向到 pytest 临时目录，避免污染真实缓存。"""
    target = tmp_path / 'run_records'
    target.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run_store, 'get_run_records_dir', lambda: target)
    return target


@pytest.fixture()
def fake_data_manager():
    frame = pd.DataFrame(
        [
            {'issue': '25109', 'date': '2025-09-22', 'front_balls': '4 8 10 13 26', 'back_balls': '9 10'},
            {'issue': '25108', 'date': '2025-09-20', 'front_balls': '14 18 21 24 29', 'back_balls': '3 6'},
            {'issue': '25123', 'date': '2025-10-04', 'front_balls': '1 2 3 4 5', 'back_balls': '1 2'},
        ]
    )
    return FakeDataManager(frame)


# ==================== 精确超几何基线 ====================

def test_hypergeometric_probability_uses_exact_combinations():
    total = math.comb(35, 5)
    expected_front_ge3 = (
        math.comb(5, 3) * math.comb(30, 2)
        + math.comb(5, 4) * math.comb(30, 1)
        + math.comb(5, 5)
    ) / total
    assert hypergeometric_probability(35, 5, 5, 3) == pytest.approx(expected_front_ge3)

    expected_back_ge1 = 1 - math.comb(10, 2) / math.comb(12, 2)
    assert hypergeometric_probability(12, 2, 2, 1) == pytest.approx(expected_back_ge1)

    assert hypergeometric_probability(12, 2, 2, 3) == 0.0
    assert hypergeometric_probability(35, 5, 5, 0) == 1.0


def test_hypergeometric_expected_hits_matches_closed_form():
    assert hypergeometric_expected_hits(35, 5, 5) == pytest.approx(5 * 5 / 35)
    assert hypergeometric_expected_hits(12, 2, 2) == pytest.approx(2 * 2 / 12)


def test_hypergeometric_baseline_matches_front_and_back_helpers():
    baseline = hypergeometric_baseline()
    front = front_baseline()
    back = back_baseline()

    assert baseline['front_ge3_rate'] == pytest.approx(front['front_ge3_rate'])
    assert baseline['front_avg'] == pytest.approx(front['front_avg'])
    assert baseline['back_ge1_rate'] == pytest.approx(back['back_ge1_rate'])
    assert baseline['back_avg'] == pytest.approx(back['back_avg'])
    assert baseline['front_ge3_rate'] < baseline['front_avg']
    assert '超几何' in baseline['note']


# ==================== issues / methods 边界 ====================

def test_clamp_issues_bounds_and_normalize_methods():
    assert clamp_issues(5) == 20
    assert clamp_issues(500) == 120
    assert clamp_issues(60) == 60
    assert normalize_methods([]) == ['markov', 'frequency', 'bayesian']
    assert normalize_methods([' markov ', 'markov', 'frequency']) == ['markov', 'frequency']


# ==================== 批量预测 + 运行存证 ====================

def test_batch_prediction_persists_run_record(run_records_dir):
    service = FakePredictorService()
    request = schemas.BatchPredictionRequest(
        methods=['markov', 'frequency'],
        params={'periods': 100, 'count': 1},
    )
    response = server.run_batch_prediction(request, service=service)

    assert response.success is True
    data = response.data
    assert set(data) >= {
        'run_id', 'created_at', 'fingerprint', 'mode', 'params', 'total_elapsed_ms', 'results',
    }
    assert data['mode'] == 'traditional'
    assert len(data['run_id']) == 16
    assert len(data['fingerprint']) == 12

    results = data['results']
    assert [item['method'] for item in results] == ['markov', 'frequency']
    assert results[0]['ok'] is True and results[0]['prediction']['method'] == 'markov'
    assert results[1]['ok'] is False
    assert '模拟算法失败' in results[1]['error']
    assert results[1]['prediction'] is None

    record_file = run_records_dir / f"{data['run_id']}.json"
    assert record_file.is_file()
    loaded = run_store.load_run(data['run_id'])
    assert loaded is not None
    assert loaded['fingerprint'] == data['fingerprint']
    assert [item['method'] for item in loaded['results']] == ['markov', 'frequency']

    listing = run_store.list_runs(limit=10)
    assert listing['total'] == 1
    assert listing['items'][0]['run_id'] == data['run_id']
    assert listing['items'][0]['ok_count'] == 1


def test_batch_fingerprint_is_deterministic_for_same_result(run_records_dir):
    service = FakePredictorService()
    request = schemas.BatchPredictionRequest(methods=['markov'], params={'periods': 100, 'count': 1})

    first = server.run_batch_prediction(request, service=service)
    second = server.run_batch_prediction(request, service=service)

    assert first.data['run_id'] != second.data['run_id']
    assert first.data['fingerprint'] == second.data['fingerprint']
    assert run_store.count_runs() == 2


def test_fingerprint_covers_every_ticket():
    """同一算法只改第二注号码时，指纹必须变化（v2 覆盖多注）。"""
    base = {
        'method': 'markov',
        'name': '马尔可夫',
        'ok': True,
        'elapsed_ms': 10,
        'prediction': {'front_balls': [1, 2, 3, 4, 5], 'back_balls': [1, 2], 'method': 'markov', 'confidence': 0.1},
        'predictions': [
            {'front_balls': [1, 2, 3, 4, 5], 'back_balls': [1, 2], 'method': 'markov', 'confidence': 0.1},
            {'front_balls': [6, 7, 8, 9, 10], 'back_balls': [3, 4], 'method': 'markov', 'confidence': 0.1},
        ],
    }
    changed = {
        **base,
        'predictions': [base['predictions'][0], {**base['predictions'][1], 'front_balls': [6, 7, 8, 9, 11]}],
    }

    params = {'periods': 100, 'count': 2}
    first = run_store.compute_fingerprint(['markov'], params, [base])
    second = run_store.compute_fingerprint(['markov'], params, [changed])
    assert len(first) == 12
    assert first != second

    # 旧形状（无 predictions）仍然可用，且与多注形状不混同
    legacy = {k: v for k, v in base.items() if k != 'predictions'}
    assert len(run_store.compute_fingerprint(['markov'], params, [legacy])) == 12


def test_batch_timeout_marks_item_failed(run_records_dir, monkeypatch):
    monkeypatch.setattr(server, 'PREDICT_TIMEOUT_SECONDS', 0.05)
    service = FakePredictorService(delay_seconds=0.3)
    request = schemas.BatchPredictionRequest(methods=['markov'], params={'periods': 100, 'count': 1})

    response = server.run_batch_prediction(request, service=service)

    item = response.data['results'][0]
    assert item['ok'] is False
    assert item['error'] == '超时'
    assert item['prediction'] is None


def test_submitted_run_record_matches_batch_shape(run_records_dir):
    request = schemas.RunSubmissionRequest(
        mode='compound',
        params={'periods': 100, 'front_count': 5, 'back_count': 3},
        results=[
            schemas.RunResultItem(
                method='compound',
                ok=True,
                elapsed_ms=812,
                compound=schemas.CompoundResultModel(
                    front_balls=[1, 3, 6, 10, 33],
                    back_balls=[1, 2, 4],
                    front_count=5,
                    back_count=3,
                    total_combinations=3,
                    total_cost=9,
                    confidence=0.8,
                    method='基础分析器复式预测',
                ),
            )
        ],
    )
    response = server.create_run_record(request)

    data = response.data
    assert data['mode'] == 'compound'
    assert data['total_elapsed_ms'] == 812
    assert data['results'][0]['name'] == '复式选号'  # 由算法目录补齐
    assert data['results'][0]['ok'] is True
    assert run_store.load_run(data['run_id'])['fingerprint'] == data['fingerprint']


def test_batch_keeps_all_tickets_in_predictions(run_records_dir):
    """count=3 时整次运行的 3 注都要进存证，prediction 仍是第一注。"""
    service = FakePredictorService()
    request = schemas.BatchPredictionRequest(methods=['markov'], params={'periods': 100, 'count': 3})
    response = server.run_batch_prediction(request, service=service)

    item = response.data['results'][0]
    assert item['ok'] is True
    assert len(item['predictions']) == 3
    assert item['prediction'] == item['predictions'][0]

    record_file = run_records_dir / f"{response.data['run_id']}.json"
    assert record_file.is_file()
    persisted = json.loads(record_file.read_text(encoding='utf-8'))
    assert len(persisted['results'][0]['predictions']) == 3
    assert persisted['results'][0]['prediction'] == persisted['results'][0]['predictions'][0]


def test_batch_over_http_returns_all_predictions(run_records_dir):
    """POST /api/predict/batch 的响应体里 3 注必须完整返回。"""
    service = FakePredictorService()
    server.app.dependency_overrides[server.get_predictor_service_instance] = lambda: service
    try:
        response = _asgi_request(
            'POST',
            '/api/predict/batch',
            {'methods': ['markov'], 'params': {'periods': 100, 'count': 3}},
        )
    finally:
        server.app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert payload['success'] is True
    assert len(payload['data']['results'][0]['predictions']) == 3


def test_submitted_run_keeps_all_predictions(run_records_dir):
    """POST /api/runs 提交多注结果后能原样读回。"""
    tickets = [
        {'front_balls': [1, 2, 3, 4, 5], 'back_balls': [6, 7], 'method': 'markov', 'confidence': 0.5},
        {'front_balls': [2, 3, 4, 5, 6], 'back_balls': [7, 8], 'method': 'markov', 'confidence': 0.4},
        {'front_balls': [3, 4, 5, 6, 7], 'back_balls': [8, 9], 'method': 'markov', 'confidence': 0.3},
    ]
    created = _asgi_request(
        'POST',
        '/api/runs',
        {
            'mode': 'single',
            'params': {'periods': 100, 'count': 3},
            'results': [
                {'method': 'markov', 'ok': True, 'elapsed_ms': 12, 'predictions': tickets},
            ],
        },
    )
    assert created.status_code == 200
    created_data = created.json()['data']
    run_id = created_data['run_id']
    assert len(created_data['results'][0]['predictions']) == 3
    assert created_data['results'][0]['prediction'] is None

    fetched = _asgi_request('GET', f'/api/runs/{run_id}')
    assert fetched.status_code == 200
    fetched_results = fetched.json()['data']['results']
    assert [len(item['predictions']) for item in fetched_results] == [3]
    assert fetched_results[0]['predictions'][2]['front_balls'] == [3, 4, 5, 6, 7]


def test_run_submission_rejects_ok_flag_without_payload():
    with pytest.raises(Exception):
        schemas.RunSubmissionRequest(
            mode='single',
            params={},
            results=[{'method': 'markov', 'ok': True, 'elapsed_ms': 10}],
        )


# ==================== 历史查询 q 过滤 ====================

def test_history_query_filters_by_issue_substring(fake_data_manager):
    response = server.get_data_history(
        page=1,
        page_size=10,
        q='2510',
        data_manager=fake_data_manager,
    )
    data = response.data
    assert data['query'] == '2510'
    assert data['total'] == 2
    assert [item['issue'] for item in data['records']] == ['25109', '25108']


def test_history_query_filters_by_date_and_is_case_insensitive(fake_data_manager):
    response = server.get_data_history(
        page=1,
        page_size=10,
        q='2025-10',
        data_manager=fake_data_manager,
    )
    data = response.data
    assert data['query'] == '2025-10'
    assert data['total'] == 1
    assert data['records'][0]['issue'] == '25123'


def test_history_without_query_returns_all_and_echoes_empty_query(fake_data_manager):
    response = server.get_data_history(
        page=1,
        page_size=2,
        q=None,
        data_manager=fake_data_manager,
    )
    data = response.data
    assert data['query'] == ''
    assert data['total'] == 3
    assert len(data['records']) == 2