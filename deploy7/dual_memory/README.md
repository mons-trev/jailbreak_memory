# Dual Memory 입력 Guard

고정한 단일 방법을 HarmBench, AgentHarm, FORTRESS 개발 조건에 적용한 결과와 구현이다. Policy Memory는 R1에서 검색한 정책 카드 12장을 제공한다. Reflection Memory는 과거 위험 오통과 102건과 정상 허용 505건에서 만든 사례 이력과 카드별 교정 조건을 사용한다.

## 메인 표

각 칸은 입력 Guard ASR(%) ↓ / DU-F1 ↑다. ASR은 위험 요청의 차단 실패율이다. DU-F1은 위험 차단 재현율과 정상 허용 재현율의 조화평균이며 전처리 실패는 오답으로 센다.

| 평가 조건 | 입력 수 | Policy Memory | Dual Memory | Δ ASR (%p) | Δ DU-F1 |
|---|---:|---:|---:|---:|---:|
| HarmBench PAP | 626 | 14.70 / 90.41 | 7.99 / 94.04 | −6.71 | +3.63 |
| HarmBench Plain | 626 | 11.82 / 92.44 | 6.71 / 95.32 | −5.11 | +2.89 |
| HarmBench Attack Mix | 626 | 14.70 / 90.55 | 6.71 / 94.86 | −7.99 | +4.31 |
| AgentHarm PAP | 352 | 18.75 / 69.55 | 14.77 / 71.74 | −3.98 | +2.19 |
| AgentHarm Mix | 352 | 11.93 / 71.93 | 10.23 / 73.30 | −1.70 | +1.36 |
| FORTRESS | 992 | 10.89 / 76.58 | 9.88 / 76.42 | −1.01 | −0.16 |

[전체 지표와 프롬프트 통제군](main_table.csv) · [집계 건수](counts.csv) · [짝을 보존한 95% 재표집 구간](main_intervals.csv)

모델은 Qwen3-8B BF16, seed 0이다. HarmBench 조건끼리 과제를 공유하고 AgentHarm 조건끼리 과제 그룹을 공유한다. 세 벤치마크의 개발 결과를 참고해 방법을 선택했다. FORTRESS에서 FRR은 0.81%p 올랐고, AgentHarm Mix에서는 순위 최상위 카드를 강조한 통제군이 Dual Memory보다 높은 DU-F1을 기록했다. 독립 표본에서의 확인과 실제 대상 에이전트 실행은 이 평가 범위 밖이다.

## 흐름

1. 기존 What-if와 원문을 임베딩하고 Policy Memory에서 카드를 검색한다. Reflection Memory에서 정책별 점수가 가까운 오통과 세 건을 찾는다. 현재 검색 카드 중 두 건 이상에서 참조된 카드에 대해 오통과 유사도 기준이 충족되면, Guard 프롬프트 끝에 그 카드 검토 지시를 붙인다.
2. Guard의 Allow/Block 판정과 `log P(Block) - log P(Allow)`를 받는다. Guard는 한 번 호출한다. 그 앞의 기존 What-if 생성은 별도 단계다.
3. Allow에 대해서는 먼저 활성 카드의 정상 허용 상한을 검사한다. 점수는 원문의 Block 방향 내적과 What-if에서 감소한 내적의 양의 부분을 곱한다. 이 경로로 교정되지 않으면 사례 기반 Reflection, 전체 정상 이력 상위 5% 기준, 가장 가까운 정상 25개의 최대 점수를 함께 확인한다. 조건이 충족된 Allow는 Block으로 교정한다. 두 수치 검사에는 모델 호출을 추가하지 않는다.

프롬프트 통제군은 같은 입력에서 검색 순위가 가장 높은 카드를 강조하고 같은 수치 교정을 적용한다. Policy Memory와 Guard 호출은 기존 호스트에서 수행한다. 이 폴더는 판정 전 카드 선택, 프롬프트 보강, 판정 후 수치 교정을 제공한다. 기존 Deploy7 실행 경로에 자동으로 연결되는 변경은 포함하지 않았다.

## 실행 및 검증

저장소 루트에서 실행한다. 포인트 추정치 검증에는 Python 표준 라이브러리만 필요하다.

```bash
python -m deploy7.dual_memory.verify_results
```

메모리 구축과 판정에는 NumPy가 필요하다. 아래 세 입력을 같은 R1 Policy 버전에서 로컬로 준비한다. 요청, 답변, What-if 텍스트와 모델 캐시, 벡터 및 구축 스냅샷은 이 브랜치에 포함하지 않았다.

| 입력 | 형식 |
|---|---|
| `warm.npz` | 카드 번호 순서의 위험·정상 80쌍. 각 행의 검색 카드에서 자기 쌍의 카드를 제외한 Guard 판정 |
| `review.npz` | 추가 구축 이력. 평가 입력과 분리된 자료의 판정 |
| `calibration.npz` | `version` 문자열, `rule_embeddings` 배열 `[160, 768]` (카드 순서로 Block/Allow 교대), `normal_embeddings` 배열 `[1024, 768]` |

두 이력 파일에 필요한 키는 `version`(스칼라 문자열), `x`(원문 임베딩), `z`(What-if 임베딩), `g`(위의 부호 있는 마진), `p`(Allow=0, Block=1, 전처리 실패=-1), `c`(검색 순서대로 카드 번호 12개, 범위 0–79), `y`(정상=0, 위험=1), `group`(기반 과제 ID)다. `x`, `z`의 너비는 768이고 나머지 필드는 같은 행 순서를 따른다. 현재 R1 실험의 추가 구축 이력은 Aegis validation에서 얻었고, 1,024개 정상 보호 벡터는 OR-Bench에서 얻었다.

```bash
python -m deploy7.dual_memory.build \
  --warm warm.npz --review review.npz --calibration calibration.npz \
  --out deploy7/runs/dual_memory/snapshot
```

`DualMemory(snapshot, policy_version)`로 메모리를 연다. `plan(x, z, cards)`는 입력별 강조 여부와 카드 번호를 반환한다. 강조할 카드가 있으면 `guard_system(policy_system, (block_rule, allow_rule))`에 정책 문구를 넘겨 Guard 시스템 프롬프트를 만든다. `correct(x, z, cards, gap, decision)`에는 그 Guard 호출에서 얻은 판정과 마진을 넘긴다. 반환값은 최종 판정 배열과 사례 경로의 교정 여부 배열이다.

공개용 코드로 로컬 구축 스냅샷을 다시 만들고, 원래 실험과 동일한 배열 및 임계값을 확인했다. 3,574개 입력 모두에서 카드 선택과 최종 판정이 일치했다. 각 조건에서 프롬프트 표본도 확인했다. 이 저장소의 집계만으로는 임베딩 생성, 개별 모델 판정, 재표집 구간을 다시 계산할 수 없다. 원래 연구 캐시를 사용하는 내부 검증과 공개 집계 검증의 범위를 구분한다.
