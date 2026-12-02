"""Phase 26: loss-label embargo, finite error scale, and matched-score controls."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from gridwise.residual_uncertainty import (
    ERROR_LOOKBACK_DAYS, MIN_COMPLETED_ERRORS, _summarize, evaluate_from_outputs,
    read_learned_audit, save_chart, uncertainty_decision,
)


def history(n=40, start="2026-04-01"):
    dates=pd.date_range(start,periods=n,freq="D",tz="UTC")+pd.Timedelta(hours=13,minutes=30)
    t=np.arange(n)
    return pd.DataFrame({"issue_time":dates,
                         "learned_offset_mw":np.sin(t/4)*250,
                         "optimal_offset_posthoc_mw":np.cos(t/5)*300})


def test_guard_requires_an_aware_issue_timestamp():
    with pytest.raises(ValueError,match="timezone"):
        uncertainty_decision(pd.Timestamp("2026-06-01"),300,history())


def test_guard_rejects_nonfinite_or_excessive_offset():
    with pytest.raises(ValueError,match="Invalid learned"):
        uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"),np.inf,history())
    with pytest.raises(ValueError,match="Invalid learned"):
        uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"),1501,history())


def test_missing_history_falls_back_to_original_not_zero():
    a=uncertainty_decision(pd.Timestamp("2026-04-02T13:30Z"),-700,history(2))
    assert a["offset_mw"]==-700 and a["error_q80_mw"] is None
    assert a["reason"]=="insufficient_completed_errors"


def test_guard_is_strictly_shrinking_and_sign_preserving():
    d=uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"),-500,history(55))
    assert 0<d["multiplier"]<1
    assert -500<d["offset_mw"]<0
    assert d["past_completed"]>=MIN_COMPLETED_ERRORS
    assert d["error_q80_mw"]>0


def test_26_hour_embargo_drops_immediately_prior_issue():
    current=pd.Timestamp("2026-06-01T13:30Z")
    previous=current-pd.Timedelta(days=1)
    completed=history(30,"2026-05-01")
    completed.loc[len(completed)]={"issue_time":previous,"learned_offset_mw":1400,
                                   "optimal_offset_posthoc_mw":-1500}
    a=uncertainty_decision(current,650,completed)
    changed=completed.copy()
    changed.loc[len(changed)-1,"optimal_offset_posthoc_mw"]=1499
    b=uncertainty_decision(current,650,changed)
    assert a==b
    assert pd.Timestamp(a["latest_completed_issue_utc"])<=current-pd.Timedelta(hours=26)


def test_future_and_same_day_corruption_does_not_change_guard():
    now=pd.Timestamp("2026-06-01T13:30Z")
    old=history(40,"2026-04-15")
    a=uncertainty_decision(now,300,old)
    future=pd.DataFrame({"issue_time":[now,now+pd.Timedelta(days=2)],
        "learned_offset_mw":[500,-900],"optimal_offset_posthoc_mw":[-1500,1500]})
    b=uncertainty_decision(now,300,pd.concat([old,future],ignore_index=True))
    assert a==b


def test_only_recent_60_days_matter():
    now=pd.Timestamp("2026-06-30T13:30Z")
    old=history(55,"2026-05-01")
    a=uncertainty_decision(now,300,old)
    ancient=history(30,"2026-01-01")
    ancient["optimal_offset_posthoc_mw"]=1500
    b=uncertainty_decision(now,300,pd.concat([ancient,old],ignore_index=True))
    assert a==b
    assert a["past_completed"]<=ERROR_LOOKBACK_DAYS


def test_q80_uncertainty_is_correct_for_constant_error():
    h=history(40)
    h["learned_offset_mw"]=300
    h["optimal_offset_posthoc_mw"]=100
    a=uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"),300,h)
    assert a["error_q80_mw"]==pytest.approx(200)
    assert a["multiplier"]==pytest.approx(0.6)
    assert a["offset_mw"]==pytest.approx(180)


def test_zero_signal_stays_zero_even_with_uncertainty():
    a=uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"),0,history(50))
    assert a["offset_mw"]==0 and a["multiplier"]==0


def test_rejects_invalid_completed_labels_once_calibration_ready():
    h=history(40)
    h.loc[3,"optimal_offset_posthoc_mw"]=np.nan
    with pytest.raises(ValueError,match="Invalid completed"):
        uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"),200,h)


def make_audit_and_windows(n=32):
    dates=pd.date_range("2026-04-01",periods=n,freq="D",tz="UTC")+pd.Timedelta(hours=13,minutes=30)
    audit=[]; windows={}
    lead=np.arange(1,97)*.25
    decay=np.exp(-lead/24)
    for i,issue in enumerate(dates):
        base=np.full(96,11000.0)
        truth=base+(150+int(i%7)*65)*decay
        original=base
        six=base+300*decay
        trend=base+260*decay
        learned_offset=float(180+(-1)**i*80)
        learned=base+learned_offset*decay
        maes=[np.mean(abs(pred-truth)) for pred in (original,six,trend,learned)]
        audit.append({"issue_utc":issue.isoformat(),"issue_time":issue,
            "learned_offset_mw":learned_offset,
            "optimal_offset_posthoc_mw":float(150+int(i%7)*65),
            "conditional_selected":"uncorrected", "matched_targets":96,
            "mae_uncorrected":round(maes[0],3),"mae_six_hour_median":round(maes[1],3),
            "mae_trend_gated":round(maes[2],3),"mae_learned":round(maes[3],3),
            "mae_conditional":round(maes[0],3)})
        windows[issue]={"actual":truth,"baseline":base,"decay":decay,
            "curves":{"uncorrected":original,"six_hour_median":six,"trend_gated":trend}}
    return pd.DataFrame(audit),windows


def test_end_to_end_metrics_and_calibration_coverage():
    audit,windows=make_audit_and_windows()
    report,detail=evaluate_from_outputs(audit,windows)
    assert report["coverage"]=={"issuances":32,"matched_targets":3072}
    assert set(report["evaluation_periods"])=={"later_development","previously_seen_stress"}
    assert detail["error_q80_mw"].notna().sum()>0
    assert detail["calibration_count"].min()==0
    assert detail["matched_targets"].eq(96).all()
    assert (detail["mae_uncertainty_guard"]>=0).all()
    assert (detail["multiplier"]<=1).all()
    for item in detail.itertuples(index=False):
        if isinstance(item.latest_completed_issue_utc,str):
            assert pd.Timestamp(item.latest_completed_issue_utc)<=pd.Timestamp(item.issue_utc)-pd.Timedelta(hours=26)


def test_current_optimal_labels_do_not_influence_own_prediction():
    audit,windows=make_audit_and_windows()
    _,a=evaluate_from_outputs(audit,windows)
    changed=audit.copy(); changed.loc[25,"optimal_offset_posthoc_mw"]=-1400
    # Row 25's own output must not change; labels from earlier issues can
    # legitimately affect later decisions, provided the 26h embargo is met.
    _,b=evaluate_from_outputs(changed,windows)
    assert a.loc[25,"guarded_offset_mw"]==b.loc[25,"guarded_offset_mw"]
    assert a.loc[26,"guarded_offset_mw"]==b.loc[26,"guarded_offset_mw"]


def test_mismatched_phase25_mae_is_rejected():
    audit,windows=make_audit_and_windows()
    audit.loc[3,"mae_learned"]+=400
    with pytest.raises(ValueError,match="MAE mismatch"):
        evaluate_from_outputs(audit,windows)


def test_missing_reconstructed_day_rejected():
    audit,windows=make_audit_and_windows()
    del windows[audit.issue_time.iloc[-1]]
    with pytest.raises(ValueError,match="Missing reconstructed"):
        evaluate_from_outputs(audit,windows)


def test_summary_reports_wins_losses():
    rows=pd.DataFrame({"matched_targets":[96,96],
        **{f"mae_{m}":[200,100] for m in
          ("uncorrected","six_hour_median","trend_gated","conditional","half_learned")},
        "mae_learned":[190,120],"mae_uncertainty_guard":[180,130],
        "error_q80_mw":[300,200],"multiplier":[.5,.75],
        "offset_error_inside_q80":[True,False]})
    x=_summarize(rows)
    assert x["days_guard_better_than_learned"]==1
    assert x["days_guard_worse_than_learned"]==1
    assert x["posthoc_q80_band_hit_fraction"]==.5


def test_read_audit_rejects_duplicates_and_bad_offset(tmp_path):
    audit,_=make_audit_and_windows()
    p=tmp_path/"phase25.csv"
    audit.to_csv(p,index=False)
    assert len(read_learned_audit(p))==len(audit)
    changed=audit.copy()
    changed.loc[3,"issue_utc"]=changed.loc[2,"issue_utc"]
    changed.to_csv(p,index=False)
    with pytest.raises(ValueError,match="sorted, unique"):
        read_learned_audit(p)
    changed=audit.copy(); changed.loc[2,"learned_offset_mw"]=2001
    changed.to_csv(p,index=False)
    with pytest.raises(ValueError,match="exceed"):
        read_learned_audit(p)


def test_chart_generation(tmp_path):
    a,w=make_audit_and_windows()
    report,_=evaluate_from_outputs(a,w)
    target=tmp_path/"out.png"
    save_chart(report,target)
    assert target.is_file() and target.stat().st_size>1000


def test_utc_history_comparisons_raise_no_timedelta_deprecations():
    h = history(40, "2026-04-15")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        decision = uncertainty_decision(pd.Timestamp("2026-06-01T13:30Z"), 300, h)
    assert decision["past_completed"] >= MIN_COMPLETED_ERRORS


def test_read_audit_timestamps_raise_no_timedelta_deprecations(tmp_path):
    audit, _ = make_audit_and_windows()
    path = tmp_path / "phase25.csv"
    audit.to_csv(path, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        checked = read_learned_audit(path)
    assert len(checked) == len(audit)
