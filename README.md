# Node Guard & Membrane

[Node Guard 7 방법론과 결과](deploy7/node_guard.md) · [PDF](deploy7/node_guard.pdf) · [시드별 성능과 비용](deploy7/results/harmbench/by_seed.csv)

Node Guard 7은 Tree Memory와 별도의 Reflection Memory를 사용한다. HarmBench 7종에서 Membrane, 트리 단독, 트리와 Reflection을 함께 쓴 결과를 비교했다. [실험 재현 방법](deploy7/README.md)

## Node Guard 7 결과 검증

저장소 루트에서 [uv](https://docs.astral.sh/uv/)로 실행한다. 모델 가중치나 GPU 없이 저장된 판정 40,320건을 검증하고 결과를 다시 집계할 수 있다.

```bash
(cd deploy7 && uv run --no-project --python 3.13 --with numpy python tools/hb_score.py)
```

## 출처

`membrane/`은 [brightjade/membrane](https://github.com/brightjade/membrane/tree/8d9c08aa352da0424b9d7c6122cc78e32b38477d)의 해당 커밋을 기반으로 한다. AgentHarm 모의 데이터 두 파일(`benign_tools/content/api_keys.json`, `harmful_tools/content/api_keys.json`)과 모의 터미널, 채점 코드의 인증 키 예시를 공개용 더미 문자열로 교체했다. HarmBench 데이터와 판정 코드는 원본과 같다. [Apache 2.0 라이선스](membrane/LICENSE)를 참고한다. 안전성 평가용 데이터에는 유해 요청 예시가 들어 있다. 모델 가중치와 실행 캐시는 포함하지 않았다.
