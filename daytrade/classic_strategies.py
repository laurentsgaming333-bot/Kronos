"""Backtest classic daily SPY/QQQ strategies (not Kronos) with a train (<2015) / test (2015+) split.
Run: python classic_strategies.py > ../results/classic_strategies.txt"""
import yfinance as yf, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
COST=1e-4  # per side
def stats(r):
    r=r.dropna(); n=(r!=0).sum()
    if n==0: return "n=0"
    tr=r[r!=0]
    ann=r.mean()*252; vol=r.std()*np.sqrt(252)
    return f"trades {n:5d} win {100*(tr>0).mean():4.1f}% avg {1e4*tr.mean():6.1f}bp  yearly {100*ann:5.1f}%  sharpe {ann/vol if vol else 0:5.2f}  maxDD {100*((1+r).cumprod()/(1+r).cumprod().cummax()-1).min():5.1f}%"
for sym in ["SPY","QQQ"]:
    d=yf.download(sym,period="max",interval="1d",auto_adjust=True,progress=False)
    d.columns=[c[0] for c in d.columns]
    o,c,h,l=d.Open,d.Close,d.High,d.Low
    S={}
    S["buy & hold"]=c.pct_change()
    S["overnight (close->open)"]=o/c.shift()-1-2*COST
    S["intraday (open->close)"]=c/o-1-2*COST
    delta=c.diff(); up=delta.clip(lower=0).ewm(alpha=1/2).mean(); dn=(-delta.clip(upper=0)).ewm(alpha=1/2).mean()
    rsi=100-100/(1+up/dn); ma200=c.rolling(200).mean(); ma5=c.rolling(5).mean()
    # RSI2 mean reversion: in when rsi<10 & c>ma200, out when c>ma5
    pos=pd.Series(0.0,index=c.index); inpos=False
    for i in range(len(c)):
        if not inpos and rsi.iloc[i]<10 and c.iloc[i]>ma200.iloc[i]: inpos=True
        elif inpos and c.iloc[i]>ma5.iloc[i]: inpos=False
        pos.iloc[i]=1.0 if inpos else 0.0
    ret=c.pct_change()
    S["RSI2 dip-buy (uptrend)"]=pos.shift()*ret-pos.diff().abs().fillna(0)*COST
    p2=(c>ma200).astype(float)
    S["trend: above 200-day avg"]=p2.shift()*ret-p2.diff().abs().fillna(0)*COST
    dn_day=(c<c.shift())&(c<o)  # buy close after down day, sell next close
    p3=dn_day.astype(float)
    S["buy after down day, 1 day"]=p3.shift()*ret-p3.diff().abs().fillna(0)*COST
    # internal bar strength
    ibs=(c-l)/(h-l); p4=(ibs<0.2).astype(float)
    S["IBS<0.2 (closed near low), 1 day"]=p4.shift()*ret-p4.diff().abs().fillna(0)*COST
    print(f"\n=== {sym} {d.index[0].date()}..{d.index[-1].date()} ===")
    for name,r in S.items():
        print(f"{name:34s}")
        print("   TRAIN <2015:", stats(r[r.index<'2015']))
        print("   TEST 2015+ :", stats(r[r.index>='2015']))
