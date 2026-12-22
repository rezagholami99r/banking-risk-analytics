"""Historical simulation and portfolio stress; all positions are synthetic IRR."""
from __future__ import annotations
import numpy as np
import pandas as pd


def synthetic_returns(seed:int=42, n:int=1000) -> pd.DataFrame:
    rng=np.random.default_rng(seed)
    z=rng.multivariate_normal([0,0],[[1,.25],[.25,1]],size=n)
    tail=np.sqrt(6/rng.chisquare(6,size=n))
    rets=z*tail[:,None]*np.array([.014,.008])+np.array([.0003,.00015])
    return pd.DataFrame({"equity":rets[:,0],"fx":rets[:,1]},
                        index=pd.bdate_range("2021-01-04",periods=n))


def historical_loss(losses, confidence:float) -> tuple[float,float]:
    values=np.asarray(losses,float)
    if not 0<confidence<1 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError("Invalid loss distribution or confidence")
    var=float(np.quantile(values,confidence))
    # Discrete empirical upper tail with fractional boundary mass.
    ordered=np.sort(values)[::-1]; mass=(1-confidence)*len(ordered)
    full=int(np.floor(mass)); fraction=mass-full
    tail_sum=float(ordered[:full].sum())
    if fraction>0:
        tail_sum+=fraction*ordered[full]
    es=tail_sum/mass
    return var,float(es)


def evaluate_market(cfg: dict, seed:int, csv_path=None) -> dict:
    if csv_path is None:
        returns=synthetic_returns(seed)
        source="Synthetic correlated fat-tailed equity/FX returns (not TEDPIX or observed FX)"
    else:
        raw=pd.read_csv(csv_path)
        raw["date"]=pd.to_datetime(raw.date,errors="raise")
        if raw.date.isna().any():
            raise ValueError("Missing observation date")
        raw=raw.sort_values("date").set_index("date")
        prices=raw[["equity_price","fx_price"]].astype(float)
        if prices.index.has_duplicates or (prices<=0).any().any() or not np.isfinite(prices.to_numpy()).all():
            raise ValueError("Market prices must be unique-date, finite and positive")
        returns=prices.pct_change(fill_method=None).dropna().rename(columns={"equity_price":"equity","fx_price":"fx"})
        source="User-provided prices; equity and FX quoted in IRR per unit, price change only"
    positions=pd.Series(cfg["positions_IRR"],dtype=float)
    if set(positions.index)!={"equity","fx"} or (positions<=0).any():
        raise ValueError("Exactly two positive notional holdings are required")
    returns=returns[positions.index]
    horizon=int(cfg["horizon_days"]); lookback=int(cfg["lookback_days"])
    if horizon<1 or lookback<100 or len(returns)<lookback+horizon+30:
        raise ValueError("Insufficient return history for configured horizon/lookback")
    horizon_returns=(1+returns).rolling(horizon).apply(np.prod,raw=True)-1
    horizon_returns=horizon_returns.dropna()
    loss=-(horizon_returns*positions).sum(axis=1)
    sample=loss.iloc[-lookback:]
    rows=[]; forecasts=[]
    for conf in cfg["confidence_levels"]:
        var,es=historical_loss(sample,conf)
        rows.append({"confidence":conf,"horizon_days":horizon,"VaR_IRR":var,"ES_IRR":es,
                     "VaR_pct":var/positions.sum(),"ES_pct":es/positions.sum(),"observations":len(sample)})
        # Non-overlapping realized horizons; forecast only using information available before each window.
        for k in range(lookback+horizon-1,len(loss),horizon):
            prior=loss.iloc[k-horizon-lookback+1:k-horizon+1]
            threshold,_=historical_loss(prior,conf)
            forecasts.append({"date":loss.index[k],"confidence":conf,"realized_loss_IRR":loss.iloc[k],
                              "forecast_VaR_IRR":threshold,"exception":bool(loss.iloc[k]>threshold)})
    backtest=pd.DataFrame(forecasts)
    summary=(backtest.groupby("confidence").agg(observations=("exception","size"),
              exceptions=("exception","sum"),observed_exception_rate=("exception","mean")).reset_index())
    summary["expected_exception_rate"]=1-summary.confidence
    stress=[]
    for name,shock in cfg["scenarios"].items():
        pnl=float(sum(positions[asset]*shock.get(asset,0) for asset in positions.index))
        stress.append({"scenario":name,"equity_shock":shock.get("equity",0),
                  "fx_shock":shock.get("fx",0),"pnl_IRR":pnl,"pnl_pct":pnl/positions.sum()})
    return {"source":source,"returns":returns,"positions":positions,"var":pd.DataFrame(rows),
            "backtest":backtest,"backtest_summary":summary,"stress":pd.DataFrame(stress)}
