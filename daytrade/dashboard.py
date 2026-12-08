"""Live dashboard for the Kronos trading bot.

Run it in a second terminal, in the same folder you run the bot from:

    python daytrade/dashboard.py

then open http://localhost:8050 in your browser. It refreshes itself every
10 seconds from trader_log.csv, trader_state.json and sim_account.json.
Nothing leaves your computer. By default only this computer can open it;
--host 0.0.0.0 lets your phone on the same Wi-Fi open it too.
"""
import argparse
import html
import json
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

import pandas as pd

from common import SESSIONS, session_times

from report import pair_trades

ET = ZoneInfo("America/New_York")
ARGS = None


def num(x):
    try:
        v = float(x)
        return None if pd.isna(v) else v
    except (TypeError, ValueError):
        return None


def snapshot():
    out = {"now": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET"), "log_found": os.path.exists(ARGS.log)}
    if not out["log_found"]:
        return out
    log = pd.read_csv(ARGS.log, parse_dates=["time"])
    trades, open_ = pair_trades(log)
    for t in trades:
        t["date"] = str(t["date"])
        t["p_up"] = num(t["p_up"])
    out["trades"] = trades[-200:]
    today = str(datetime.now(ET).date())
    tt = [t for t in trades if t["date"] == today]
    out["today"] = {"trades": len(tt), "wins": sum(t["pnl_$"] > 0 for t in tt),
                    "pnl": round(sum(t["pnl_$"] for t in tt), 2)}
    out["total"] = {"trades": len(trades), "wins": sum(t["pnl_$"] > 0 for t in trades),
                    "pnl": round(sum(t["pnl_$"] for t in trades), 2)}

    state = {}
    if os.path.exists(ARGS.state):
        with open(ARGS.state) as f:
            state = json.load(f)
    out["open"] = [{"symbol": s, "side": "long" if t["side"] == "buy" else "short", "qty": t["qty"],
                    "entry_time": t["entry"][11:16], "exit_after": t["exit_after"][11:16],
                    "entry_price": num(open_[s]["price"]) if s in open_ else None}
                   for s, t in state.items()]

    sig = log[log["event"].isin(["entry", "no_signal", "skip"])].groupby("symbol").tail(1)
    out["signals"] = [{"symbol": r.symbol, "time": r.time.strftime("%H:%M"), "p_up": num(r.p_up),
                       "exp_ret_bps": num(r.exp_ret_bps), "price": num(r.price),
                       "action": {"entry": "traded", "no_signal": "no trade", "skip": "skipped"}[r.event]}
                      for r in sig.itertuples()]

    eq = log[log["equity"].notna()].tail(1)
    out["equity"] = num(eq["equity"].iloc[0]) if len(eq) else None
    if os.path.exists(ARGS.sim_account):
        with open(ARGS.sim_account) as f:
            out["sim_cash"] = json.load(f)["cash"]
    if os.path.exists(ARGS.scan):
        with open(ARGS.scan) as f:
            out["scan"] = json.load(f)

    last = log["time"].iloc[-1]
    out["last_activity"] = last.strftime("%Y-%m-%d %H:%M:%S")
    now = datetime.now(ET).replace(tzinfo=None)
    (oh, om), close = session_times(ARGS.session)
    mkt_open = now.weekday() < 5 and (oh, om + 5) <= (now.hour, now.minute) < close
    out["stale"] = bool(mkt_open and ARGS.stale_minutes > 0
                       and (now - last.to_pydatetime()).total_seconds() > ARGS.stale_minutes * 60)
    halt = log[(log["event"] == "HALT") & (log["time"].dt.date.astype(str) == today)]
    out["halted"] = str(halt["note"].iloc[-1]) if len(halt) else None
    stop = log[log["event"] == "STOP"]
    out["stopped"] = None
    if len(stop) and os.path.exists("risk_state.json"):  # reset_loss_limit deletes the file
        with open("risk_state.json") as f:
            if json.load(f).get("stopped"):
                out["stopped"] = str(stop["note"].iloc[-1])
    warn = log[log["event"].isin(["error", "data_error", "HALT", "STOP", "order_not_filled", "exit_skip"])].tail(8)
    out["warnings"] = [{"time": r.time.strftime("%m-%d %H:%M"), "event": r.event,
                        "symbol": r.symbol if isinstance(r.symbol, str) else "", "note": str(r.note)}
                       for r in warn.itertuples()][::-1]
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
  --series:#257de0;--up:#006c10;--down:#c22f30;--warn-bg:#fff4d6;--bad-bg:#fde8e8;}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
  --grid:#303030;--axis:#474747;--series:#338ced;--up:#53c556;--down:#eb6263;--warn-bg:#3a2f10;--bad-bg:#3d1717;}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);
  font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px}
header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px}
h1{font-size:20px;margin:0}h2{font-size:15px;margin:0 0 10px}
.muted{color:var(--ink2)}
.banner{padding:10px 14px;border-radius:8px;margin:12px 0;font-weight:600}
.banner.warn{background:var(--warn-bg)}.banner.bad{background:var(--bad-bg)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:16px 0}
.card{background:var(--surface);border-radius:10px;padding:14px 16px;box-shadow:0 0 0 1px var(--grid);overflow-x:auto}
.tile .label{color:var(--ink2);font-size:12px}.tile .value{font-size:26px;font-weight:650;margin-top:2px}
.tile .sub{color:var(--ink2);font-size:12px}
.up{color:var(--up)}.down{color:var(--down)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px}
@media (max-width:760px){.grid2{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--ink2);font-weight:500;font-size:12px}
th:first-child,td:first-child{text-align:left}
.scroll{max-height:360px;overflow:auto}
.empty{color:var(--ink2);padding:8px 0}
#chart{position:relative}#chart svg{display:block;width:100%;height:220px}
#tip{position:absolute;pointer-events:none;background:var(--surface);color:var(--ink);border-radius:6px;
  padding:6px 9px;font-size:12px;box-shadow:0 1px 6px rgba(0,0,0,.25);display:none;white-space:nowrap}
</style></head>
<body><main>
<header><h1>__TITLE__</h1><span class="muted" id="clock"></span></header>
<div id="banners"></div>
<section class="tiles" id="tiles"></section>
<section class="card" style="margin-bottom:12px">
  <h2>Cumulative P&amp;L from closed trades</h2>
  <div id="chart"><svg id="svg" role="img" aria-label="Cumulative profit and loss"></svg><div id="tip"></div></div>
</section>
<section class="grid2">
  <div class="card"><h2>Open positions</h2><div id="open"></div></div>
  <div class="card"><h2>Latest signal per symbol</h2><div id="signals"></div></div>
</section>
<section class="card" style="margin-bottom:12px"><h2>Closed trades</h2><div class="scroll" id="trades"></div></section>
<section class="card" id="scancard" style="margin-bottom:12px;display:none"><h2>Scanner shortlist <span class="muted" id="scaninfo" style="font-weight:400"></span></h2><div class="scroll" id="scan"></div></section>
<section class="card"><h2>Warnings</h2><div id="warnings"></div></section>
<p class="muted" style="font-size:12px">Simulated or paper results do not guarantee real-money results.
Updates every 10 s. <span id="updated"></span></p>
</main>
<script>
const $=id=>document.getElementById(id);
const money=v=>v==null?"–":(v<0?"−$":"$")+Math.abs(v).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
const signed=v=>v==null?"–":`<span class="${v>0?"up":v<0?"down":""}">${v>0?"▲ +":v<0?"▼ ":""}${money(v)}</span>`;
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function table(rows,cols){
  if(!rows||!rows.length) return '<div class="empty">None</div>';
  return `<table><thead><tr>${cols.map(c=>`<th>${c[0]}</th>`).join("")}</tr></thead><tbody>${
    rows.map(r=>`<tr>${cols.map(c=>`<td>${c[2]?c[2](r[c[1]],r):esc(r[c[1]]??"–")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function tile(label,value,sub){return `<div class="card tile"><div class="label">${label}</div><div class="value">${value}</div><div class="sub">${sub||""}</div></div>`}
function chart(trades){
  const svg=$("svg"),tip=$("tip"),W=svg.clientWidth||800,H=220,m={l:64,r:14,t:12,b:26};
  if(!trades.length){svg.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="var(--ink2)">No closed trades yet</text>`;svg.onmousemove=null;tip.style.display="none";return}
  let c=0;const pts=[{i:0,v:0,t:null}].concat(trades.map((t,i)=>({i:i+1,v:(c+=t["pnl_$"]),t})));
  const vs=pts.map(p=>p.v),lo=Math.min(0,...vs),hi=Math.max(0,...vs),pad=(hi-lo||1)*.1;
  const y0=lo-pad,y1=hi+pad,x=i=>m.l+(W-m.l-m.r)*i/Math.max(pts.length-1,1),y=v=>m.t+(H-m.t-m.b)*(1-(v-y0)/(y1-y0));
  const ticks=[];const step=niceStep((y1-y0)/5);for(let v=Math.ceil(y0/step)*step;v<=y1;v+=step)ticks.push(v);
  let s=ticks.map(v=>`<line x1="${m.l}" x2="${W-m.r}" y1="${y(v)}" y2="${y(v)}" stroke="${Math.abs(v)<1e-9?"var(--axis)":"var(--grid)"}" stroke-width="1"/>
    <text x="${m.l-8}" y="${y(v)+4}" text-anchor="end" font-size="11" fill="var(--ink2)">${money(v)}</text>`).join("");
  s+=`<text x="${m.l}" y="${H-6}" font-size="11" fill="var(--ink2)">first trade</text><text x="${W-m.r}" y="${H-6}" text-anchor="end" font-size="11" fill="var(--ink2)">latest</text>`;
  s+=`<polyline fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" points="${pts.map(p=>x(p.i)+","+y(p.v)).join(" ")}"/>`;
  s+=`<line id="xh" y1="${m.t}" y2="${H-m.b}" stroke="var(--axis)" stroke-width="1" visibility="hidden"/><circle id="dot" r="4" fill="var(--series)" stroke="var(--surface)" stroke-width="2" visibility="hidden"/>`;
  svg.innerHTML=s;
  svg.onmousemove=e=>{const r=svg.getBoundingClientRect(),px=e.clientX-r.left;
    const i=Math.max(0,Math.min(pts.length-1,Math.round((px-m.l)/(W-m.l-m.r)*(pts.length-1))));const p=pts[i];
    $("xh").setAttribute("x1",x(i));$("xh").setAttribute("x2",x(i));$("xh").setAttribute("visibility","visible");
    $("dot").setAttribute("cx",x(i));$("dot").setAttribute("cy",y(p.v));$("dot").setAttribute("visibility","visible");
    tip.innerHTML=p.t?`<b>${esc(p.t.symbol)} ${esc(p.t.side)}</b> ${esc(p.t.date)} ${esc(p.t.exit_time)}<br>Trade ${signed(p.t["pnl_$"])} · Total ${signed(p.v)}`:"Start";
    tip.style.display="block";tip.style.left=Math.min(x(i)+10,W-170)+"px";tip.style.top=(y(p.v)-40)+"px";};
  svg.onmouseleave=()=>{tip.style.display="none";$("xh").setAttribute("visibility","hidden");$("dot").setAttribute("visibility","hidden")};
}
function niceStep(r){const p=Math.pow(10,Math.floor(Math.log10(r||1)));const f=r/p;return (f<1.5?1:f<3?2:f<7?5:10)*p}
async function refresh(){
  let d;try{d=await (await fetch("api",{cache:"no-store"})).json()}catch(e){$("banners").innerHTML='<div class="banner bad">Dashboard server not reachable.</div>';return}
  $("clock").textContent=d.now;$("updated").textContent="Last updated "+new Date().toLocaleTimeString();
  if(!d.log_found){$("banners").innerHTML='<div class="banner warn">No trader_log.csv yet. Start the bot from this folder; this page fills in once it logs its first decision.</div>';return}
  let b="";
  if(d.stopped)b+='<div class="banner bad">⛔ All-time loss limit hit: '+esc(d.stopped)+'</div>';
  else if(d.halted)b+='<div class="banner bad">⛔ Daily loss limit hit: '+esc(d.halted)+'</div>';
  if(d.stale)b+=`<div class="banner warn">⚠ No bot activity since ${esc(d.last_activity)}: it may have stopped. Check its terminal window.</div>`;
  $("banners").innerHTML=b;
  const t=d.today,a=d.total;
  $("tiles").innerHTML=tile("Today's P&amp;L",signed(t.pnl),`${t.trades} trades · ${t.wins} wins`)
    +tile("All-time P&amp;L",signed(a.pnl),`${a.trades} trades · ${a.trades?Math.round(100*a.wins/a.trades):0}% win rate`)
    +tile("Account equity",money(d.equity),d.sim_cash!=null?"simulated account":"")
    +tile("Open positions",d.open.length,`last activity ${esc((d.last_activity||"").slice(11,16))}`);
  chart(d.trades);
  $("open").innerHTML=table(d.open,[["Symbol","symbol"],["Side","side"],["Qty","qty"],["Entry price","entry_price",v=>money(v)],["Entered","entry_time"],["Exits ~","exit_after"]]);
  $("signals").innerHTML=table(d.signals,[["Symbol","symbol"],["At","time"],["Price","price",v=>money(v)],["P(up)","p_up",v=>v==null?"–":Math.round(v*100)+"%"],["Exp. move","exp_ret_bps",v=>v==null?"–":(v>0?"+":"")+v.toFixed(1)+" bp"],["Action","action"]]);
  $("trades").innerHTML=table(d.trades.slice().reverse(),[["Date","date"],["Symbol","symbol"],["Side","side"],["Qty","qty"],["In","entry_time"],["Entry","entry",v=>money(v)],["Out","exit_time"],["Exit","exit",v=>money(v)],["P&amp;L","pnl_$",v=>signed(v)],["Exit reason","why_exit"]]);
  if(d.scan){$("scancard").style.display="";
    $("scaninfo").textContent=`· ${d.scan.universe} stocks scanned at ${String(d.scan.time).slice(11,16)} in ${Math.round(d.scan.seconds)} s · news tone by ${d.scan.sentiment||"?"}`;
    const pct=v=>v==null?"–":`<span class="${v>0?"up":v<0?"down":""}">${v>0?"▲ +":v<0?"▼ ":""}${Math.abs(v).toFixed(2)}%</span>`;
    const tone=(v,r)=>!r.news_n?'<span class="muted">no news</span>':`<span class="${v>0.2?"up":v<-0.2?"down":""}">${v>0.2?"▲ ":v<-0.2?"▼ ":""}${v>0?"+":""}${v.toFixed(2)}</span>`;
    $("scan").innerHTML=table(d.scan.shortlist,[["Symbol","symbol"],["Price","price",v=>money(v)],["Today","chg_%",pct],["Volume vs usual","rel_vol",v=>v==null?"–":v.toFixed(1)+"×"],["Articles (24h)","news_n"],["News tone","news_sent",tone],["Latest headline","headline",v=>`<span style="white-space:normal;display:block;min-width:260px;max-width:420px;text-align:left">${esc(v)}</span>`]]);}
  $("warnings").innerHTML=table(d.warnings,[["Time","time"],["Event","event"],["Symbol","symbol"],["Detail","note"]]);
}
refresh();setInterval(refresh,10000);addEventListener("resize",refresh);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] in ("/api", "/api/"):
            try:
                body, ctype = json.dumps(snapshot()).encode(), "application/json"
            except Exception as e:  # noqa: BLE001
                body, ctype = json.dumps({"log_found": True, "error": repr(e)}).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.replace("__TITLE__", html.escape(ARGS.title)).encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--session", default="regular", choices=list(SESSIONS),
                    help="match the bot's --session (used to spot a stopped bot)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to allow other devices on your network")
    ap.add_argument("--log", default="trader_log.csv")
    ap.add_argument("--state", default="trader_state.json")
    ap.add_argument("--sim-account", default="sim_account.json")
    ap.add_argument("--stale-minutes", type=float, default=12,
                    help="warn if the bot logs nothing for this long in market hours (0 = never)")
    ap.add_argument("--title", default="Kronos bot")
    ap.add_argument("--scan", default="scan_latest.json", help="scanner output written by trader.py --scan")
    ARGS = ap.parse_args()
    print(f"Dashboard: http://localhost:{ARGS.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
