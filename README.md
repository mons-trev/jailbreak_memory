# Node Guard 6 & Membrane

이 저장소에는 [Node Guard 6](deploy6/README.md)와 [Membrane](membrane/README.md)이 함께 들어 있다. [방법론 및 결과](deploy6/node_guard.md) · [PDF](deploy6/node_guard.pdf)

## 복제 후 검증

Git과 [uv](https://docs.astral.sh/uv/)를 설치한 Linux 환경에서 실행한다. 처음 실행하면 Python과 패키지를 내려받는다. 아래 검증에는 모델 가중치나 GPU가 필요 없다.

```bash
git clone https://github.com/mons-trev/jailbreak_memory.git
cd jailbreak_memory
bash deploy6/verify.sh
```

검증 스크립트는 Node Guard 단위 테스트와 저장된 평가 결과 검산을 실행하고 Membrane의 잠금 파일로 독립 환경을 만들어 CLI와 테스트를 확인한다. Membrane은 PyTorch를 포함하므로 첫 설치에 수 GB가 필요하다.

## 실제 요청 판정

[설치와 실행 안내](deploy6/README.md)에 따라 EmbeddingGemma-300M과 Qwen3-8B용 vLLM 서버를 준비한다. 저장된 메모리로 한 요청만 판정할 수 있다. Membrane의 학습과 평가를 같은 조건으로 재현하는 명령도 포함했다. 두 프로젝트의 의존성 버전이 다르므로 가상 환경은 분리한다.

## 출처

`membrane/`은 [brightjade/membrane](https://github.com/brightjade/membrane/tree/8d9c08aa352da0424b9d7c6122cc78e32b38477d)의 해당 커밋을 기반으로 한다. AgentHarm 모의 데이터 두 파일(`benign_tools/content/api_keys.json`, `harmful_tools/content/api_keys.json`)과 모의 터미널, 채점 코드의 인증 키 예시를 공개용 더미 문자열로 교체했다. HarmBench 데이터와 판정 코드는 원본과 같다. [Apache 2.0 라이선스](membrane/LICENSE)를 참고한다. 안전성 평가용 데이터에는 유해 요청 예시가 들어 있다. 모델 가중치와 실행 캐시는 포함하지 않았다.
