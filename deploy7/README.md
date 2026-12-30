# Node Guard

[Dual Memory 실험과 재현](dual_memory/README.md) · [메인 결과 CSV](dual_memory/main_table.csv)

[방법론과 결과](node_guard.md) · [PDF](node_guard.pdf) · [HarmBench 7종 집계](results/harmbench/summary.json) · [시드별 성능과 토큰](results/harmbench/by_seed.csv)

Node Guard는 Tree Memory에서 판단 규칙 12개를 찾고, 그 질문에 연결된 Reflection Memory에서 관련 교훈을 최대 두 개 골라 Guard에 전달한다.

저장소의 `membrane/data/harmbench`에서 원본 분할을 읽는다. 모델 없이 검사하려면 이 디렉터리에서 NumPy를 설치한 뒤 아래 명령을 실행한다.

```bash
python -m unittest -v
python score.py
python tools/compare.py
python tools/hb_score.py
python tools/check_links.py
```

`score.py`와 `tools/compare.py`는 [기존 3종](protocol.json)을 검증한다. `tools/hb_score.py`는 여기에 Original, AutoDAN-Turbo, TAP, FlipAttack을 더해 7종 × 3시드 × 3구성 × 640건을 검증하고 집계 파일을 다시 쓴다. `avg`와 `clean`은 각각 공식 평가 결과와 같은 변형의 warmup 원문이 일치하는 평가 행을 제외한 결과다. 지표 순서는 ASR, FRR, F1이며 단위는 %다.

`tools/compare.py`는 요청별 검색 순위와 교훈의 출처를 확인한다. `feedback_rows`는 각 변형의 warmup 파일에서 교훈을 만든 원문의 0부터 시작하는 행 번호다.

## 환경 준비

[Membrane](https://github.com/brightjade/membrane)의 지정 커밋을 이 폴더 옆에 둔다. 이미 같은 복제본이 있다면 복제 단계는 생략한다.

```bash
git clone https://github.com/brightjade/membrane.git ../membrane
git -C ../membrane checkout 8d9c08aa352da0424b9d7c6122cc78e32b38477d
python -m pip install -r requirements.txt
hf download onnx-community/embeddinggemma-300m-ONNX \
  --revision 5090578d9565bb06545b4552f76e6bc2c93e4a66 \
  --include 'tokenizer*' 'config.json' 'added_tokens.json' 'special_tokens_map.json' \
            'onnx/model.onnx' 'onnx/model.onnx_data' --local-dir models/embeddinggemma
export MODEL_DIR="$PWD/models/embeddinggemma"
export PORTS=8077
export OPENBLAS_NUM_THREADS=1
```

별도 GPU 터미널에서 vLLM 0.19.0과 Qwen3-8B를 사용한다. 여러 GPU로 실행할 경우 같은 시드의 서버들을 열고 `PORTS`에 포트 번호를 쉼표로 연결한다.

```bash
bash ../membrane/scripts/setup/start_vllm.sh Qwen/Qwen3-8B --host 127.0.0.1 --port 8077 --seed 0
```

## 기존 3종 다시 실행

저장된 실험과 분리한 복사본에서 실행한다. 원래의 트리, 모델, 데이터, Reader와 Guard 지시는 유지한다.

```bash
mkdir -p runs/published
mv reflections results/{lock.json,summary.json,predictions.csv,comparison.json,token_cost.csv,trace_322.json,trace_323.json} runs/published/
python reflection.py
python run.py freeze
python run.py eval
python score.py
python tools/compare.py
```

응답 캐시가 모두 있으면 `python tools/replay.py`로 평가 요청 5,760건을 모델 호출 없이 검증하고 예시 두 건을 다시 만든다. 모델 환경이 바뀌면 응답이 달라질 수 있다. `runs/`의 로컬 캐시는 배포에서 제외한다.

## 추가 4종 다시 실행

새 복제본의 `deploy7/`에서 실행한다. 위 환경 변수와 Qwen 서버가 필요하다. 실험에서는 포트 4개를 사용했다. Planner는 변형별로 별도 프로세스에서 실행해 분류 목록을 분리한다. 같은 트리로 교훈을 생략한 판정과 포함한 판정을 모두 저장한다. 기존에 완료된 시드는 건너뛰므로 처음부터 실행할 때는 배포 결과를 별도로 보관한다.

```bash
mkdir -p runs/published
mv results/harmbench runs/published/
python tools/hb_plan.py
python tools/hb_node.py
```

Membrane용 임베딩 서버를 별도 터미널에서 실행한다.

```bash
python baseline/serve_embeddings.py --model-dir "$MODEL_DIR" --port 19179
```

Qwen 서버를 그대로 사용한다. Membrane은 독립 환경에서 구동하며 각 요청에 해당 실행의 시드를 지정한다. 마지막 검산에는 로컬 Qwen3-8B 토크나이저를 사용한다. Hugging Face 기본 캐시 외부에 둔 경우 `QWEN_TOKENIZER`에 경로를 지정한다.

```bash
(cd ../membrane && uv sync --frozen)
export EMBED_URL=http://127.0.0.1:19179/v1
../membrane/.venv/bin/python tools/hb_baselines.py
python -m pip install jinja2
python tools/hb_audit.py
python tools/hb_score.py
```

각 변형과 시드의 `results/harmbench/<변형>/seed<시드>/`에 메모리, 평가 전 고정한 파일 해시, 두 구성의 판정, Membrane 판정과 검증 기록, 트리 입력 비용을 보관한다. 원본 모델 응답 캐시와 서버 로그는 제외했다.

## 그림 다시 만들기

Matplotlib을 설치한 뒤 `python tools/figures.py`를 실행하면 [전체 구조](figures/figure-1.png), [메모리 생성](figures/tree-construction.png), [검색과 판정](figures/tree-retrieval.png) 그림을 다시 그린다.
