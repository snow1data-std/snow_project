"""
사건 요약 기간 (기상 요약, 위성 요약이 같이 씀)

  - 사건 시작 ~ 사건 끝 (정각 기준, 시작이 정각이 아니면 다음 정각부터)
  - PRE_HOURS, POST_HOURS로 앞뒤를 늘릴 수 있음 (기본 0, 5조·조교님과 정한 뒤 바꿈)
"""
import pandas as pd

PRE_HOURS = 0
POST_HOURS = 0


def event_hours(ev):
    """사건마다 요약할 정각 목록 -> {YYYYMMDDHHMI: event_id}"""
    out = {}
    for r in ev.itertuples():
        s = pd.Timestamp(r.event_start).ceil("h") - pd.Timedelta(hours=PRE_HOURS)
        e = pd.Timestamp(r.event_end).floor("h") + pd.Timedelta(hours=POST_HOURS)
        for t in pd.date_range(s, e, freq="h"):
            k = t.strftime("%Y%m%d%H%M")
            assert k not in out, f"사건 기간이 겹침: {k}"
            out[k] = r.event_id
    return out
