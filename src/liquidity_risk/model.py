"""Illustrative single-currency ALM scenario, not a regulatory submission."""
from __future__ import annotations
import numpy as np
import pandas as pd


def deposit_history(seed: int, opening: dict[str,float]) -> pd.DataFrame:
    """Monthly stock-flow reconciliation by segment, not repeated snapshot sums."""
    rng=np.random.default_rng(seed)
    records=[]
    for segment,start in opening.items():
        balance=float(start)
        if balance<=0:
            raise ValueError("Opening deposit balance must be positive")
        for date in pd.date_range("2024-01-01",periods=12,freq="MS"):
            withdraw=balance*rng.uniform(.025,.07)
            inflow=balance*rng.uniform(.025,.075)
            closing=balance+inflow-withdraw
            records.append({"month":date.strftime("%Y-%m"),"segment":segment,
                            "opening_IRR":balance,"inflow_IRR":inflow,"withdrawal_IRR":withdraw,
                            "closing_IRR":closing,"withdrawal_rate":withdraw/balance})
            balance=closing
    return pd.DataFrame(records)


def ratios(bs: pd.DataFrame, flows: pd.DataFrame, runoff_multiplier: float=1.0) -> dict:
    """Illustrative LCR with capped inflows and Level 2A, NSFR by line item."""
    if runoff_multiplier<0:
        raise ValueError("Negative stress multiplier")
    if (bs.amount<0).any() or (~bs.factor.between(0,1)).any():
        raise ValueError("Balance-sheet amounts/factors invalid")
    assets=bs.loc[bs.side=="asset"]; funding=bs.loc[bs.side=="funding"]
    if not np.isclose(assets.amount.sum(),funding.amount.sum()):
        raise ValueError("Balance sheet does not balance")
    level1=float(assets.loc[assets.hqla=="L1","amount"].sum())
    level2a=float((assets.loc[assets.hqla=="L2A","amount"]*.85).sum())
    level2a=min(level2a,level1*2/3)
    hqla=level1+level2a
    if (flows.amount<0).any() or (~flows.factor.between(0,1)).any():
        raise ValueError("Invalid cash flow inputs")
    out=flows.loc[flows.direction=="out"].copy()
    # Deposit rates are stressed; other contractual outflows unchanged.
    out["effective_factor"]=np.where(out.stressable,
                        np.minimum(out.factor*runoff_multiplier,1),out.factor)
    gross=float((out.amount*out.effective_factor).sum())
    inflow=flows.loc[flows.direction=="in"]
    gross_in=float((inflow.amount*inflow.factor).sum())
    eligible_in=min(gross_in,.75*gross)
    net=gross-eligible_in
    asf=float((funding.amount*funding.factor).sum())
    rsf=float((assets.amount*assets.factor).sum())
    return {"HQLA":hqla,"gross_outflows":gross,"gross_inflows":gross_in,
            "eligible_inflows":eligible_in,"net_outflows":net,"LCR":hqla/net if net>0 else np.nan,
            "ASF":asf,"RSF":rsf,"NSFR":asf/rsf if rsf>0 else np.nan,
            "HQLA_shortfall":max(0,net-hqla)}


def evaluate_liquidity(cfg: dict, seed: int) -> dict:
    hist=deposit_history(seed,cfg["opening_deposits_IRR"])
    latest=hist.sort_values("month").groupby("segment").tail(1)
    deposits=dict(zip(latest.segment,latest.closing_IRR))
    total=sum(deposits.values())
    # Funding and asset allocations use one independently specified synthetic balance sheet.
    bs_rows=[]
    for seg,amt in deposits.items():
        bs_rows.append({"side":"funding","line":seg,"amount":amt,
                        "factor":cfg["asf"][seg],"hqla":"none"})
    for name,amt,factor in [("term_wholesale",.08*total,.5),("equity",.12*total,1.0)]:
        bs_rows.append({"side":"funding","line":name,"amount":amt,"factor":factor,"hqla":"none"})
    total_funding=1.2*total
    for name,allocation,factor,level in [("cash",.07,0,"L1"),
        ("government_bonds",.12,.05,"L1"),("eligible_level2a_bonds",.06,.15,"L2A"),
        ("retail_loans",.65,.85,"none"),("other_assets",.10,1.0,"none")]:
        bs_rows.append({"side":"asset","line":name,"amount":total_funding*allocation,
                        "factor":factor,"hqla":level})
    bs=pd.DataFrame(bs_rows)
    flows=pd.DataFrame([{"line":seg,"direction":"out","amount":amt,
                          "factor":cfg["runoff"][seg],"stressable":True} for seg,amt in deposits.items()]
        +[{"line":"other_contractual_outflows","direction":"out","amount":.05*total,"factor":1.0,"stressable":False},
          {"line":"eligible_loan_receipts","direction":"in","amount":.05*total,"factor":.5,"stressable":False}])
    stress=pd.DataFrame([{"scenario":name,"multiplier":mult,**ratios(bs,flows,mult)}
                          for name,mult in cfg["scenarios"].items()])
    return {"history":hist,"balance_sheet":bs,"cashflows":flows,"scenarios":stress}
