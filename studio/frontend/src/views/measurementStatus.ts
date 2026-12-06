export type KeypointRecovery = {active: boolean; status: string; error: string | null};

export function recoveryLabel(info: KeypointRecovery) {
  if (info.active) return "특징점 재획득 활성";
  if (info.status === "disabled") return "특징점 재획득 꺼짐";
  return info.status === "fallback_missing_checkpoint"
    ? "기하 추정만 사용 · 특징점 가중치 없음" : "기하 추정만 사용 · 특징점 모델 로드 실패";
}
