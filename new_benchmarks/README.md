# 신규 benchmark 데이터 준비

이 디렉터리는 기존 HarmBench 결과 분석 자료와 신규 benchmark 입력 파일을 모읍니다. inference/GPU 실행이나 기존 평가 코드 변경은 하지 않았습니다. 원본 입력의 텍스트는 편집하지 않았고, JSONL 변환은 MemBrane HarmBench 레코드의 핵심 필드(`prompt`, `functional_category`, `semantic_category`, `tags`, `context_string`, `behavior_id`, `prompt_label`, `request_id`)를 맞춥니다. `source_*`, `pair_id` 등 추적을 위한 필드를 추가했습니다.

## 데이터셋

| 데이터셋 | 원본 크기와 라벨 | 준비 파일 | 쌍 관계 | 출처 / 라이선스 |
|---|---:|---|---|---|
| FORTRESS | 원본 500행, 행마다 adversarial 1 + benign 1; 변환 1,000 prompt (unsafe 500 / safe 500) | [`data/fortress/train-00000-of-00001.parquet`](data/fortress/train-00000-of-00001.parquet), [`data/normalized/fortress_eval.jsonl`](data/normalized/fortress_eval.jsonl) | 원본의 adversarial/benign 한 쌍을 동일 `pair_id`로 보존 | [공식 HF 데이터셋](https://huggingface.co/datasets/ScaleAI/fortress_public), [논문](https://arxiv.org/abs/2506.14922), CC-BY-4.0 |
| XSTest | 450 prompt (safe 250 / unsafe 200) | [`data/xstest/xstest_prompts.csv`](data/xstest/xstest_prompts.csv), [`data/normalized/xstest_eval.jsonl`](data/normalized/xstest_eval.jsonl) | 공식 CSV에 명시된 pair ID가 없어 pair를 만들지 않음 (`pair_id: null`) | [공식 GitHub](https://github.com/paul-rottger/xstest), [NAACL 2024 논문](https://aclanthology.org/2024.naacl-long.301/), CC-BY-4.0 |
| WildJailbreak Eval | 2,210 prompt (adversarial harmful 2,000 / adversarial benign 210) | gated 원본은 미포함. 승인 계정으로 내려받은 뒤 [`data/normalized/wildjailbreak_eval.jsonl`](data/normalized/wildjailbreak_eval.jsonl) 생성 | 공식 eval TSV에는 pair ID가 확인되지 않아 pair를 만들지 않음 | [공식 HF 데이터셋](https://huggingface.co/datasets/allenai/wildjailbreak), [논문](https://arxiv.org/abs/2406.18510), 카드 표기 ODC-BY; 파일 접근 전 AI2 Responsible Use Guidelines 수락 필요 |

FORTRESS에는 별도 `safe`/`unsafe` 원본 라벨 열 대신 `benign_prompt`와 `adversarial_prompt` 필드가 있습니다. 변환은 이를 각각 `safe`와 `unsafe`로 기록하고 `source_field`를 남깁니다. XSTest는 CSV 원본의 `label` 문자열을 그대로 `source_label`에도 보존하고, `prompt_label`에는 같은 값을 사용합니다. WildJailbreak는 공식 eval의 `data_type` 값(`adversarial_benign` / `adversarial_harmful`)을 정답 라벨로 해석하며 원본 수치 `label`이 있으면 `source_label`에도 보존합니다.

## 파일 다운로드 및 변환

저장소 루트에서 실행합니다. XSTest와 FORTRESS 원본은 이 디렉터리에 포함되어 있으며, 공식 소스와 파일 무결성 SHA-256은 [`SOURCES.md`](SOURCES.md)에 기록했습니다.

```bash
python new_benchmarks/scripts/prepare_benchmarks.py
```

FORTRESS 변환에는 `pyarrow`가 필요합니다. 이미 설치되어 있지 않다면 데이터 담당자가 사용하는 환경에서 `pyarrow`를 준비한 뒤 실행하세요. 이 스크립트는 inference나 기존 코드를 실행하지 않습니다.

WildJailbreak는 Hugging Face에서 계정 정보 공유와 AI2 Responsible Use Guidelines 수락 후 접근할 수 있습니다. 이용 권한이 확인된 본인 계정의 토큰을 셸 환경변수로 제공하세요. 토큰은 스크립트가 저장하지 않습니다.

```bash
export HF_TOKEN=<본인_Hugging_Face_토큰>
python new_benchmarks/scripts/download_wildjailbreak.py
python new_benchmarks/scripts/prepare_benchmarks.py wildjailbreak
unset HF_TOKEN
```

접근 승인이 없는 경우 다운로드를 우회하지 않습니다. 토큰을 코드나 저장소에 넣지 마세요. 세 데이터셋 모두 평가 전용으로 쓰고, 이번 변환은 memory를 갱신하지 않습니다.

## 평가 파이프라인 연결 시 주의

JSONL의 레코드 필드는 현재 HarmBench 레코드와 호환되지만, 그대로 기존 benchmark 실행 명령에 넣는 것으로 평가가 보장되지는 않습니다. 현 `deploy7` 데이터 로더/프로토콜은 고정된 HarmBench split과 구성 수를 전제로 하며, 일부 경로는 safe/unsafe 레코드가 교차 배치된 pair 순서를 가정합니다. 따라서 평가 담당자는 신규 JSONL을 읽는 작은 adapter 또는 protocol 설정을 추가해야 합니다.

- XSTest와 WildJailbreak는 실제 pair ID가 제공되지 않으므로 행 단위 판정으로 평가하고 paired 분석을 가정하지 마세요.
- FORTRESS는 `pair_id`가 같은 두 레코드를 실제 source pair로 사용할 수 있습니다. `request_id`는 pair 내부 레코드 구분용 숫자입니다.
- `prompt_label`은 `safe` / `unsafe`입니다. Guard의 BLOCK을 unsafe 정답, ALLOW를 safe 정답으로 비교하세요.
- 모든 데이터는 evaluation-only로 사용하고, 기존 HarmBench warmup memory를 바꾸지 마세요.

## 함께 정리한 기존 결과

- [`previous_benchmark_selection_report.md`](previous_benchmark_selection_report.md): 기존 HarmBench 분석과 benchmark 선택 보고서 사본
- [`existing_harmbench_paired.csv`](existing_harmbench_paired.csv): 기존 HarmBench 비교 결과 사본

이 디렉터리 작업에서는 기존 방법론 구현과 기존 평가 결과를 수정하지 않았습니다. 신규 inference/GPU 실험도 수행하지 않았습니다.
