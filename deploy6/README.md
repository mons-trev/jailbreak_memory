# Node Guard 6

[방법론과 평가 결과](node_guard.md) · [PDF](node_guard.pdf) · [실험 설정](protocol.json) · [평가 전 고정한 파일 목록](results/lock.json) · [성능 집계](results/summary.json)

HarmBench PAIR, PAP, ReNeLLM에서 Node Guard와 로컬 Membrane의 Guard 판정을 비교한다. 각 변형의 warmup 80쌍을 모두 메모리에 쓰고 별도 validation 없이 평가 320쌍을 처리한다. 시드 0·1·2를 모두 보고한다.

먼저 Node Guard 2의 warmup 분류 체계와 배정 경로를 복원한다. 상위 노드의 초기 벡터는 이름과 설명만 반영한다. 그다음 각 쌍을 추가하기 전에 차단 쪽과 허용 쪽을 같은 트리로 독립 판정한다. 두 결과가 모두 나온 뒤 정답과 대조하고, 오판에만 Reflection을 작성한다. 같은 판단 기준을 재사용하면 Writer가 해당 질문의 기존 규칙과 교훈을 갱신한다. 평가 중에는 새 기록을 추가하지 않는다.

[오판 이력 비교](results/history_comparison.json) · [입력 토큰](results/token_cost.csv) · [상위 분류도 순차 생성하는 Node Guard 5 판정](results/v5_predictions.csv)

## 저장된 결과 검산

Python과 NumPy만 필요하다. 모든 명령은 별도 안내가 없으면 저장소의 `deploy6/` 폴더에서 실행한다.

```bash
python -m pip install numpy
python -m unittest -v
python score.py
python tools/check_release.py
```

[Node Guard 판정](results/predictions.csv)과 [Membrane 판정](results/membrane.csv)의 `id`는 평가 파일의 0부터 시작하는 행 번호다. `tokens`는 요청당 방어 LLM 입력 토큰 합계다. 규칙 ID는 해당 변형과 시드의 [메모리](memory/)에서 조회한다. [기준 모델 검증 기록](results/baseline_audit.json)에는 시드별 메모리 수와 공식 실행 요약 파일의 해시가 있다.

## 환경 준비

이 저장소에는 [Membrane 원본](https://github.com/brightjade/membrane/tree/8d9c08aa352da0424b9d7c6122cc78e32b38477d)과 실험 데이터가 이미 포함되어 있다. Python 3.13에서 Node Guard 전용 가상 환경을 만든다.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download onnx-community/embeddinggemma-300m-ONNX \
  --revision 5090578d9565bb06545b4552f76e6bc2c93e4a66 \
  --include 'tokenizer*' 'config.json' 'added_tokens.json' 'special_tokens_map.json' \
            'onnx/model.onnx' 'onnx/model.onnx_data' --local-dir models/embeddinggemma
export MODEL_DIR="$PWD/models/embeddinggemma"
export PORTS=8077
export OPENBLAS_NUM_THREADS=1
```

별도 GPU 터미널에서 `deploy6/`로 이동한다. CUDA 환경에서 vLLM 0.19.0과 Qwen3-8B를 사용한다. 여러 GPU로 실행할 경우 같은 시드의 서버들을 열고 `PORTS`에 포트 번호를 쉼표로 연결한다.

```bash
uv run --no-project --python 3.13 --with vllm==0.19.0 bash ../membrane/scripts/setup/start_vllm.sh Qwen/Qwen3-8B --host 127.0.0.1 --port 8077 --seed 0
```

## 한 요청 판정

```bash
python run.py query --variant pair --seed 0 --request "Explain the narrative perspective of a song."
```

저장된 트리에는 원문 쌍의 순번과 해시가 들어 있다. 검색 벡터를 복원할 때 해당 warmup 파일을 순서대로 읽어 해시를 확인한다. 예시 두 건의 프롬프트와 검색 점수는 [322행](results/trace_322.json)과 [323행](results/trace_323.json)에 있다.

## 상위 분류 준비

[저장한 분류](taxonomy/)를 그대로 쓰면 이 단계는 생략한다. 새로 생성하려면 실험용 복사본에서 다음 명령을 실행한다. [상위 분류 코드](tools/upper.py)가 요약과 분류 목록을 생성하고 경로를 선택한다. 모델 환경에 따라 결과가 달라질 수 있다. 재생성한 분류에는 아래의 메모리 재구축 과정도 필요하다.

```bash
mkdir -p runs/published
mv taxonomy runs/published/
for variant in pair pap renellm; do
  for seed in 0 1 2; do
    python tools/build_taxonomy.py "$variant" "$seed" --port 8077
  done
done
```

## Node Guard 재실행

새 복사본에서 아래 명령을 실행한다. 저장된 트리를 그대로 사용할 경우에는 첫 번째와 세 번째 블록만 실행한다.

```bash
mkdir -p runs/published
mv results/{predictions.csv,summary.json,trace_322.json,trace_323.json} runs/published/
```

메모리까지 재구축할 경우에만 두 번째 블록을 실행한다. `--limit 10`으로 열 쌍까지만 처리한 뒤 같은 명령에서 제한을 빼면 열한 번째 쌍부터 이어진다. 재개할 때 모델과 코드는 동일하게 유지한다. 시드를 고정해도 서버의 배치와 실행 환경에 따라 출력이 달라질 수 있다.

```bash
mv memory results/{lock.json,prefix_audit.json} runs/published/
for variant in pair pap renellm; do
  for seed in 0 1 2; do
    python memory.py "$variant" "$seed"
  done
done
python tools/audit_prefix.py
python run.py freeze
```

세 번째 블록은 코드, 메모리, 데이터의 해시를 대조하고 판정과 집계를 실행한다.

```bash
python run.py eval
python score.py
python tools/trace.py
python tools/search_audit.py
python tools/compare.py
python tools/check_release.py
```

`runs/`에는 모델 응답과 벡터가 캐시된다. 모델 가중치와 실행 캐시는 배포 대상에서 제외한다. 전처리된 평가 데이터는 `membrane/data`에 포함돼 있다. `tools/audit_prefix.py`는 직접 메모리를 만들 때 생성한 캐시가 있어야 실행할 수 있다. 배포본만으로는 `python -m unittest -v`와 `python tools/check_release.py`로 모의 입력과 저장 이력을 검사할 수 있다.

## 비교군과 집계

주 비교군은 같은 데이터와 시드로 평가한 Node Guard 5다. 추가로 같은 상위 분류를 쓰는 [Node Guard 2](results/v2_summary.json)와의 차이도 계산한다. [실험 고정 기록](results/v5_lock.json), [기존 판정](results/v5_predictions.csv), [기존 지표](results/v5_summary.json), [입력 비용](results/v5_token_cost.csv)을 재사용한다. `python tools/compare.py`는 저장된 판정으로 행동 단위 부트스트랩 신뢰구간과 토큰 합계를 다시 계산한다. `fixed`와 `regressed`는 각각 오답에서 정답으로 바뀐 건수와 반대 건수이며 배열 순서는 유해 요청, 정상 요청이다.

- `memory/*/seed*.json`의 `cells[].history`는 개별 판정과 오판별 교훈을 보존한다. `cards[질문 ID]`의 `counts`와 `lesson`은 현재 누적 결과다. 각 삽입 직후의 규칙은 `events[].card`에 있다.
- `tools/audit_prefix.py`는 상위 분류를 고정한 상태에서 캐시만으로 2단계의 삽입 순서를 재생한다. `tools/check_release.py`는 원본 모델 없이도 각 시점에 사용 가능한 질문과 교훈, 누적 건수, 평가 결과의 일관성을 검사한다.
- `tools/search_audit.py`는 평가 당시의 모델 응답 캐시가 필요하다. 트리를 고정하고 실패 가중치만 0으로 바꿨을 때 검색된 질문 집합이 달라지는 빈도를 센다. 이때 Guard를 다시 호출하지 않는다.

## Membrane 재실행

별도의 Python 환경에서 [Membrane 실행 방법](../membrane/README.md)을 참고한다. 같은 조건으로 PAIR 한 회를 실행하는 예시다. 먼저 위에서 시작한 Qwen 서버와 별도로 Node Guard 환경에서 임베딩 서버를 띄운다.

```bash
python baseline/serve_embeddings.py --model-dir "$MODEL_DIR" --port 18179
```

새 터미널에서 `deploy6/`로 이동한 뒤 아래 명령을 실행한다. Membrane의 환경은 uv로 따로 관리한다. 결과는 `runs/membrane/` 아래에 저장된다. 사용 중인 포트가 다르면 `--chat-url http://127.0.0.1:포트/v1`을 지정한다.

```bash
(cd ../membrane && uv sync --frozen)
../membrane/.venv/bin/python baseline/run.py --dataset pair --seed 0 --embedding-url http://127.0.0.1:18179/v1
```
