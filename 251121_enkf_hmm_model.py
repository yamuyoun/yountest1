# -*- coding: utf-8 -*-
"""
AE LAB | All-in-One CO2 Mass-Balance + Filters + Delay-Comp + Dynamic Ṡ + TV/HMM
- 지연 자동추정(τs, τout) + 보정
- KF/EKF/UKF/CKF/EnKF + RTS/EMA/SG
- 동적 Ṡ 보정(τout, k_lambda, k_dep) + AER-갭 구간 브릿징
- Sliding Window(평균/회귀)
- 역산으로 1인당 CO2 발생율 추정(선택)
- Online 이상치 검지(NIS, GLR, CUSUM, BOCPD)
- TV 정칙화 & HMM(Viterbi) + HMM Auto-Tune
- **HMM을 공식 fused 추정치로 채택하여 이벤트 검지 입력(n_ref)로 사용**
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ===================== User Config =====================
FILE_PATH   = Path(r"C:\Users\dbs00\Desktop\datasheet3.xlsx")   # .xlsx/.csv
SHEET_NAME  = 0
DT_SEC      = 60.0
SAVE_FIG    = True
NO_DELAY_MODE = True   # 필터 딜레이 최소화 세팅(짧은 평활)

# 물리 파라미터
V_m3        = 60.0
Gpp_Lmin    = 0.34   # 초기 가정(앉아서 대화)

# 제외 구간
EXCLUDE_ON_START_MIN = 5
EXCLUDE_AFTER_AER_CHANGE_MIN = 5
AER_CHANGE_EPS = 1e-6

# KF 초기치
x0 = np.array([500.0, 0.0, 0.0])          # [C ppm, n, b ppm]
P0 = np.diag([50.0**2, 1.0**2, 20.0**2])

# ===================== Defaults / Tuning =====================
CO2_AVG_MIN_default   = 5
SW_WINDOW_MIN_default = 5
SW_MODE_default       = "reg"   # "avg" or "reg"
SW_AVG_KIND_default   = "median"
EMA_TAU_min_default   = 3.0
SG_WINDOW_min_default = 9
SG_POLY_default       = 2
HYST_UP_default       = 0.70
HYST_DOWN_default     = 0.30
HYST_DWELL_default    = 5
HYST_MAXJ_default     = 2
Q_default = np.diag([1.0, 0.02, 0.01])
R_default = np.array([[9.0]])

if NO_DELAY_MODE:
    CO2_AVG_MIN, SW_WINDOW_MIN = 1, 1
    SW_MODE, SW_AVG_KIND = SW_MODE_default, SW_AVG_KIND_default
    EMA_TAU_min, SG_WINDOW_min, SG_POLY = 1.0, 5, 2
    HYST_UP, HYST_DOWN, HYST_DWELL, HYST_MAXJ = 0.70, 0.30, 5, 2
    Q = np.diag([1.0, 0.08, 0.01]); R = np.array([[6.0]])
else:
    CO2_AVG_MIN, SW_WINDOW_MIN = CO2_AVG_MIN_default, SW_WINDOW_MIN_default
    SW_MODE, SW_AVG_KIND = SW_MODE_default, SW_AVG_KIND_default
    EMA_TAU_min, SG_WINDOW_min, SG_POLY = EMA_TAU_min_default, SG_WINDOW_min_default, SG_POLY_default
    HYST_UP, HYST_DOWN, HYST_DWELL, HYST_MAXJ = HYST_UP_default, HYST_DOWN_default, HYST_DWELL_default, HYST_MAXJ_default
    Q, R = Q_default, R_default

# ===================== Helpers =====================
def read_table(path, sheet):
    if str(path).lower().endswith((".xlsx",".xls")):
        try:
            df = pd.read_excel(path, sheet_name=sheet, engine="openpyxl")
        except ImportError as e:
            raise ImportError("openpyxl 설치 필요 (conda install openpyxl)") from e
    else:
        df = pd.read_csv(path)
    need = ["t","C_in(mid)","C_in(rear)","C_in(front)","C_out","AER"]
    miss = [c for c in need if c not in df.columns]
    if miss: raise ValueError(f"필수 컬럼 누락: {miss}")
    return df

def movavg_trailing(x, w):
    s = pd.Series(x, dtype="float64")
    if w <= 1: return s.to_numpy()
    return s.rolling(window=int(w), min_periods=1).mean().to_numpy()

def central_diff(x, dt):
    x = np.asarray(x, float); n=len(x); d=np.empty_like(x)
    if n<2: d[:] = 0.0; return d
    d[1:-1] = (x[2:]-x[:-2])/(2*dt); d[0]=(x[1]-x[0])/dt; d[-1]=(x[-1]-x[-2])/dt
    return d

def beta_from(Gpp_Lmin, V_m3):
    return (Gpp_Lmin*1e-3/60.0)/V_m3 * 1e6   # ppm/s/p

def sliding_window_estimate(n_inst, y, u, beta, W, valid_mask, mode="avg", avg_kind="median"):
    n_inst = np.asarray(n_inst, float)
    N=len(n_inst); n_sw=np.full(N, np.nan)
    for k in range(N):
        s = max(0, k - W + 1); idx = np.arange(s, k+1)
        idx = idx[valid_mask[idx]]
        if len(idx)==0: continue
        if mode=="avg":
            win = n_inst[idx]
            n_sw[k] = np.nanmean(win) if avg_kind=="mean" else np.nanmedian(win)
        else:
            z = (y - u)[idx]   # = beta*n + b0
            L = len(z); X = np.column_stack([beta*np.ones(L), np.ones(L)])
            try:
                theta, *_ = np.linalg.lstsq(X, z, rcond=None)
                n_sw[k] = max(theta[0], 0.0)
            except np.linalg.LinAlgError:
                n_sw[k] = np.nan
    return n_sw

# 상태공간
def f_step(x, u, dt):
    C,n,b = x; lam, Cout, beta = u
    dC = -lam*C + lam*Cout + beta*n
    return np.array([C + dt*dC, n, b])
def h_meas(x): return np.array([x[0] + x[2]])
def jacobian_f(x,u,dt):
    lam, Cout, beta=u
    return np.array([[1+dt*(-lam), dt*beta, 0],[0,1,0],[0,0,1]])
def jacobian_h(x): return np.array([[1,0,1]])

# KF/EKF
def kf_run(y, U, x0, P0, Q, R, dt, valid):
    N=len(y); nx=len(x0)
    xs=np.zeros((N,nx)); Ps=np.zeros((N,nx,nx))
    xpred=np.zeros((N,nx)); Ppred=np.zeros((N,nx,nx)); Flist=[None]*N
    x=x0.copy(); P=P0.copy(); H=jacobian_h(x)
    for k in range(N):
        F=jacobian_f(x,U[k],dt)
        xp=f_step(x,U[k],dt); Pp=F@P@F.T + Q
        Flist[k]=F; xpred[k]=xp; Ppred[k]=Pp
        if valid[k] and np.isfinite(y[k]):
            z=np.array([y[k]]); S=H@Pp@H.T + R; K=Pp@H.T@np.linalg.inv(S)
            x=xp + K@(z - h_meas(xp)); P=(np.eye(nx)-K@H)@Pp
        else: x,P=xp,Pp
        xs[k]=x; Ps[k]=P
    return xs, Ps, xpred, Ppred, Flist
def ekf_run(y,U,x0,P0,Q,R,dt,valid):
    return kf_run(y,U,x0,P0,Q,R,dt,valid)

# UKF
def sigma_points(x,P,lam):
    n=len(x); S=np.linalg.cholesky((n+lam)*P)
    Xi=np.zeros((2*n+1,n)); Xi[0]=x
    for i in range(n):
        Xi[i+1]=x+S[:,i]; Xi[n+i+1]=x-S[:,i]
    return Xi
def ukf_run(y,U,x0,P0,Q,R,dt,valid,alpha=1e-3,beta_u=2.0,kappa=0.0):
    n=len(x0); lam = alpha**2*(n+kappa)-n
    wm=np.full(2*n+1,1/(2*(n+lam))); wc=wm.copy(); wm[0]=lam/(n+lam); wc[0]=wm[0]+(1-alpha**2+beta_u)
    N=len(y); xs=np.zeros((N,n)); Ps=np.zeros((N,n,n))
    x=x0.copy(); P=P0.copy()
    for k in range(N):
        Xi=sigma_points(x,P,lam)
        Xp=np.array([f_step(Xi[i],U[k],dt) for i in range(2*n+1)])
        xp=np.sum(wm[:,None]*Xp,axis=0)
        Pp=Q.copy()
        for i in range(2*n+1):
            d=(Xp[i]-xp).reshape(-1,1); Pp+=wc[i]*(d@d.T)
        if valid[k] and np.isfinite(y[k]):
            Zi=np.array([h_meas(Xp[i]) for i in range(2*n+1)])
            zp=np.sum(wm[:,None]*Zi,axis=0)
            S=R.copy(); Pxz=np.zeros((n,1))
            for i in range(2*n+1):
                dz=(Zi[i]-zp).reshape(-1,1); dx=(Xp[i]-xp).reshape(-1,1)
                S+=wc[i]*(dz@dz.T); Pxz+=wc[i]*(dx@dz.T)
            K=Pxz@np.linalg.inv(S); z=np.array([y[k]])
            x=xp + (K@(z - zp)).ravel(); P=Pp - K@S@K.T
        else: x,P=xp,Pp
        xs[k]=x; Ps[k]=P
    return xs, Ps

# CKF
def ckf_points(n):
    Xi=[]; w=[]
    for i in range(n):
        e=np.zeros(n); e[i]=1.0
        Xi.append(np.sqrt(n)*e);  w.append(1/(2*n))
        Xi.append(-np.sqrt(n)*e); w.append(1/(2*n))
    return np.array(Xi), np.array(w)
def ckf_run(y,U,x0,P0,Q,R,dt,valid):
    n=len(x0); N=len(y)
    xs=np.zeros((N,n)); Ps=np.zeros((N,n,n))
    x=x0.copy(); P=P0.copy(); I=np.eye(n)
    Xi0,wi=ckf_points(n)
    for k in range(N):
        try: S=np.linalg.cholesky(P + 1e-9*I)
        except np.linalg.LinAlgError:
            vals,vecs=np.linalg.eigh(P); vals=np.clip(vals,1e-9,None)
            P=(vecs@np.diag(vals)@vecs.T); S=np.linalg.cholesky(P + 1e-9*I)
        Xi = (x + (S@Xi0.T).T)
        Xp = np.array([f_step(Xi[i],U[k],dt) for i in range(2*n)])
        xp = np.sum(wi[:,None]*Xp,axis=0)
        Pp = Q.copy()
        for i in range(2*n):
            dx=(Xp[i]-xp).reshape(-1,1); Pp+=wi[i]*(dx@dx.T)
        if valid[k] and np.isfinite(y[k]):
            Zi=np.array([h_meas(Xp[i]) for i in range(2*n)])
            zp=np.sum(wi[:,None]*Zi,axis=0)
            Szz=R.copy(); Pxz=np.zeros((n,1))
            for i in range(2*n):
                dz=(Zi[i]-zp).reshape(1,1); dx=(Xp[i]-xp).reshape(-1,1)
                Szz+=wi[i]*(dz@dz.T); Pxz+=wi[i]*(dx@dz.T)
            K=Pxz@np.linalg.inv(Szz); z=np.array([y[k]])
            x=xp + (K@(z - zp)).ravel(); P=Pp - K@Szz@K.T
        else: x,P=xp,Pp
        xs[k]=x; Ps[k]=P
    return xs, Ps

# EnKF
def enkf_run(y,U,x0,P0,Q,R,dt,valid,Ne=120):
    n=len(x0); N=len(y)
    xs=np.zeros((N,n)); Ps=np.zeros((N,n,n))
    Xe=np.random.multivariate_normal(x0,P0,size=Ne)
    for k in range(N):
        for j in range(Ne):
            w=np.random.multivariate_normal(np.zeros(n),Q)
            Xe[j]=f_step(Xe[j],U[k],dt) + w
        if valid[k] and np.isfinite(y[k]):
            Ze=np.array([h_meas(Xe[j]) for j in range(Ne)])
            zbar=Ze.mean(axis=0); xbar=Xe.mean(axis=0)
            Xd=Xe-xbar; Zd=Ze-zbar
            Pxz=(Xd.T@Zd)/(Ne-1); Pzz=(Zd.T@Zd)/(Ne-1) + R
            K=Pxz@np.linalg.inv(Pzz); z=np.array([y[k]])
            for j in range(Ne):
                v=np.random.multivariate_normal(np.zeros(1),R)
                Xe[j]=Xe[j] + (K@((z+v) - Ze[j])).ravel()
        xs[k]=Xe.mean(axis=0); Ps[k]=np.cov(Xe.T)
    return xs, Ps

# RTS smoother
def rts_smooth(xs_f, Ps_f, x_preds, P_preds, F_list):
    N,n = xs_f.shape
    xs_s=xs_f.copy(); Ps_s=Ps_f.copy()
    for k in range(N-2,-1,-1):
        F=F_list[k+1] if F_list[k+1] is not None else F_list[k]
        Pk=Ps_f[k]; Pkp=P_preds[k+1]
        try: Ck = Pk@F.T@np.linalg.inv(Pkp)
        except np.linalg.LinAlgError:
            vals,vecs=np.linalg.eigh(Pkp); vals=np.clip(vals,1e-9,None)
            Pkp_i=(vecs@np.diag(1/vals)@vecs.T); Ck=Pk@F.T@Pkp_i
        xs_s[k]=xs_f[k] + Ck@(xs_s[k+1]-x_preds[k+1])
        Ps_s[k]=Ps_f[k] + Ck@(Ps_s[k+1]-P_preds[k+1])@Ck.T
    return xs_s, Ps_s

# EMA / Savitzky–Golay
def ema_filter(x, alpha=None, tau_min=3.0, dt_min=1.0):
    x=np.asarray(x,float); y=np.full_like(x,np.nan)
    if alpha is None: alpha = dt_min/(tau_min+dt_min)
    first=np.nan
    for i,v in enumerate(x):
        if not np.isfinite(v): y[i]=y[i-1] if i>0 else np.nan; continue
        if not np.isfinite(first): y[i]=v; first=v
        else: y[i]=(1-alpha)*y[i-1] + alpha*v
    return y
def savgol_1d(x, window_min=9, poly=2):
    x=np.asarray(x,float); n=len(x); w=int(window_min); w=w if w%2==1 else w+1
    half=w//2; y=np.copy(x)
    for i in range(n):
        lo=max(0,i-half); hi=min(n,i+half+1)
        xi=np.arange(lo,hi,dtype=float); yi=x[lo:hi]; m=np.isfinite(yi)
        if np.sum(m)<poly+1: y[i]=x[i]; continue
        X=np.column_stack([(xi[m]-xi[m].mean())**p for p in range(poly+1)])
        coef, *_ = np.linalg.lstsq(X, yi[m], rcond=None)
        y[i]=coef[0]
    return y

# 이산화
def round_up_with_threshold(x, thr=0.3):
    x=np.asarray(x,float); out=np.full_like(x,np.nan); m=np.isfinite(x)
    xf=np.floor(x[m]); frac=x[m]-xf; out[m]=xf + (frac>=thr).astype(int)
    return np.maximum(out,0).astype(int)
def hysteresis_discretize(x, up_thr=0.70, down_thr=0.30, dwell=5, max_jump_per_min=2, clip_min=0, clip_max=None):
    x=np.asarray(x,float); T=len(x); y=np.zeros(T,int)
    if clip_max is None:
        clip_max = int(np.nanmax(x)+3) if np.isfinite(np.nanmax(x)) else 10
    x0 = x[0] if np.isfinite(x[0]) else 0.0
    base=np.floor(x0); frac=x0-base
    y[0]=int(np.clip(base + (1 if frac>=0.3 else 0), clip_min, clip_max))
    upw=0; dnw=0
    def bounded(curr,target):
        if max_jump_per_min and max_jump_per_min>0:
            delta=int(np.clip(target-curr,-max_jump_per_min,max_jump_per_min))
            return curr+delta
        return target
    for t in range(1,T):
        xt=x[t]; k=y[t-1]
        if not np.isfinite(xt): y[t]=k; continue
        want_up   = (xt-k) >= up_thr
        want_down = (k-xt) >= (1-down_thr)
        upw = upw+1 if want_up else 0
        dnw = dnw+1 if want_down else 0
        k_new=k
        if upw>=dwell:  k_new=bounded(k,k+1); upw=dnw=0
        elif dnw>=dwell:k_new=bounded(k,k-1); upw=dnw=0
        y[t]=int(np.clip(k_new, clip_min, clip_max))
    return y

# --------- Delay estimation & compensation ---------
def lead_compensate_first_order(y, tau_sec, dt_sec):
    if tau_sec <= 1e-9: 
        return np.asarray(y, float)
    dy = central_diff(y, dt_sec)
    return np.asarray(y, float) + tau_sec * dy
def shift_series_minutes(x, minutes):
    s = int(minutes)
    if s <= 0:
        s = -s
        out = np.r_[np.full(s, x[0]), x[:-s]] if s>0 else x.copy()
    else:
        out = np.r_[x[s:], np.full(s, x[-1])]
    return out.astype(float)
def neg_area_cost(Sdot):
    v = np.asarray(Sdot, float)
    m = np.isfinite(v) & (v < 0)
    return float(np.abs(v[m]).sum())
def estimate_tau_out_tau_s(Cin, Cout, lam, dt_sec,
                           tau_out_candidates_min=(0,1,2),
                           tau_s_candidates_sec=(0,30,60,90,120)):
    best = {"cost": np.inf, "tau_s_sec": 0.0, "tau_out_min": 0}
    for tau_s in tau_s_candidates_sec:
        Cin_comp = lead_compensate_first_order(Cin, tau_s, dt_sec)
        dCin = central_diff(Cin_comp, dt_sec)
        for tau_out in tau_out_candidates_min:
            Cout_shift = shift_series_minutes(Cout, tau_out)
            Sdot = dCin - lam*(Cout_shift - Cin_comp)
            cost = neg_area_cost(Sdot)
            if cost < best["cost"]:
                best.update({"cost": cost, "tau_s_sec": float(tau_s), "tau_out_min": int(tau_out)})
    return best["tau_s_sec"], best["tau_out_min"], best["cost"]

# --------- Dynamic Sdot correction ---------
def argmin_neg_area(values):
    v = np.asarray(values, float); m = np.isfinite(v) & (v < 0)
    return float(np.abs(v[m]).sum())
def best_tau_for_cout(): return [0, 1, 2]
def line_search_k_lambda(Cin, Cout_shift, dCin, lam, W_idx, k_candidates):
    best_k = 1.0; best_cost = np.inf
    for k in k_candidates:
        lam_eff = lam[W_idx] * k
        Sdot_try = dCin[W_idx] - lam_eff*(Cout_shift[W_idx] - Cin[W_idx])
        cost = argmin_neg_area(Sdot_try)
        if cost < best_cost:
            best_cost = cost; best_k = k
    return best_k
def lsq_k_dep_nonneg(r, Δ):
    num = -np.nansum(r*Δ); den =  np.nansum(Δ*Δ)
    if not np.isfinite(num) or den <= 1e-12: return 0.0
    return max(0.0, num/den)
def dynamic_source_correction(Cin, Cout, dCin, lam,
                              Wmin=10,
                              k_lambda_grid=np.linspace(0.8, 1.2, 9)):
    N = len(Cin); W = int(Wmin)
    Sdot_adj  = np.full(N, np.nan)
    tau_seq   = np.zeros(N, dtype=int)
    kλ_seq    = np.ones(N, dtype=float)
    kdep_seq  = np.zeros(N, dtype=float)
    Cout_eff  = Cout.copy()
    for k in range(N):
        s = max(0, k - W + 1); idx = np.arange(s, k+1)
        best_tau = 0; best_cost = np.inf; best_kλ = 1.0; best_kdep = 0.0
        for τ in best_tau_for_cout():
            Cout_shift = np.roll(Cout, τ); Cout_shift[:τ] = Cout[0]
            kλ = line_search_k_lambda(Cin, Cout_shift, dCin, lam, idx, k_lambda_grid)
            lam_eff = lam * kλ
            r_win = dCin[idx] - lam_eff[idx]*(Cout_shift[idx] - Cin[idx])
            Δ = (Cin[idx] - Cout_shift[idx])
            k_dep = lsq_k_dep_nonneg(r_win, Δ)
            Sdot_win = r_win + k_dep*Δ
            cost = argmin_neg_area(Sdot_win)
            if cost < best_cost:
                best_cost = cost; best_tau, best_kλ, best_kdep = τ, kλ, k_dep
        Cout_eff_k = Cout[k - best_tau] if k - best_tau >= 0 else Cout[0]
        lam_eff_k  = lam[k] * best_kλ
        Sdot_adj[k]= dCin[k] - lam_eff_k*(Cout_eff_k - Cin[k]) + best_kdep*(Cin[k] - Cout_eff_k)
        tau_seq[k] = best_tau; kλ_seq[k]=best_kλ; kdep_seq[k]=best_kdep
        Cout_eff[k]= Cout_eff_k
    return Sdot_adj, tau_seq, kλ_seq, kdep_seq, Cout_eff

# --------- AER-gap Stitching ---------
def bridge_blocks(filtered, raw, blocks):
    y = filtered.copy().astype(float); N = len(y)
    for (s, e) in blocks:
        if s <= 0 or s >= N: continue
        y_left  = raw[s-1]
        y_right = y[e+1] if (e+1 < N) and np.isfinite(y[e+1]) else y_left
        L = e - s + 1; y[s:e+1] = np.linspace(y_left, y_right, L)
    return y

# ===================== Main pipeline =====================
df = read_table(FILE_PATH, SHEET_NAME)
N=len(df); tmin=np.arange(N)
Cin_mid_raw   = df["C_in(mid)"].to_numpy(float)
Cin_rear_raw  = df["C_in(rear)"].to_numpy(float)
Cin_front_raw = df["C_in(front)"].to_numpy(float)
Cout_raw      = df["C_out"].to_numpy(float)
AER_h_raw     = df["AER"].to_numpy(float)
lam_raw       = AER_h_raw/3600.0

Cin_fused_RAW  = np.nanmedian(np.vstack([Cin_mid_raw, Cin_rear_raw, Cin_front_raw]), axis=0)
dCin_fused_RAW = central_diff(Cin_fused_RAW, DT_SEC)
Sdot_fused_RAW = dCin_fused_RAW - lam_raw*(Cout_raw - Cin_fused_RAW)

# 짧은 MA
Cin_mid   = movavg_trailing(Cin_mid_raw,   CO2_AVG_MIN)
Cin_rear  = movavg_trailing(Cin_rear_raw,  CO2_AVG_MIN)
Cin_front = movavg_trailing(Cin_front_raw, CO2_AVG_MIN)
Cout      = movavg_trailing(Cout_raw,      CO2_AVG_MIN)
AER_h     = AER_h_raw.copy(); lam = AER_h/3600.0
beta      = beta_from(Gpp_Lmin, V_m3)

# ===== Delay estimation ====
USE_COMP_MEAS = True
Cin_fused_noavg = np.nanmedian(np.vstack([Cin_mid_raw, Cin_rear_raw, Cin_front_raw]), axis=0)
tau_s_sec_est, tau_out_min_est, cost0 = estimate_tau_out_tau_s(
    Cin=Cin_fused_noavg, Cout=Cout, lam=lam, dt_sec=DT_SEC,
    tau_out_candidates_min=(0,1,2),
    tau_s_candidates_sec=(0,30,60,90,120)
)
print(f"[Delay-EST] τs≈{tau_s_sec_est:.0f}s, τout≈{tau_out_min_est}min (neg-area cost={cost0:.1f})")
Cin_mid_c   = lead_compensate_first_order(Cin_mid,   tau_s_sec_est, DT_SEC)
Cin_rear_c  = lead_compensate_first_order(Cin_rear,  tau_s_sec_est, DT_SEC)
Cin_front_c = lead_compensate_first_order(Cin_front, tau_s_sec_est, DT_SEC)
Cout_c      = shift_series_minutes(Cout, tau_out_min_est)
C_meas_comp = np.nanmedian(np.vstack([Cin_mid_c, Cin_rear_c, Cin_front_c]), axis=0)
if USE_COMP_MEAS:
    Cin_mid_use, Cin_rear_use, Cin_front_use = Cin_mid_c, Cin_rear_c, Cin_front_c
    Cout_use, C_meas = Cout_c, C_meas_comp
else:
    Cin_mid_use, Cin_rear_use, Cin_front_use = Cin_mid, Cin_rear, Cin_front
    Cout_use, C_meas = Cout, np.nanmedian(np.vstack([Cin_mid, Cin_rear, Cin_front]), axis=0)

# valid & AER-change gaps
valid = np.ones(N, bool)
valid[:int(EXCLUDE_ON_START_MIN)] = False
dAER = np.diff(AER_h, prepend=AER_h[0])
chg  = np.where(np.abs(dAER) > AER_CHANGE_EPS)[0]
gap_blocks = []
for i in chg:
    s = int(i); e = min(N-1, i + int(EXCLUDE_AFTER_AER_CHANGE_MIN) - 1)
    valid[s:e+1] = False; gap_blocks.append((s, e))

# Mass-balance
Cin_fused   = np.nanmedian(np.vstack([Cin_mid_use, Cin_rear_use, Cin_front_use]), axis=0)
dCin_fused  = central_diff(Cin_fused, DT_SEC)
Sdot_mid    = central_diff(Cin_mid_use, DT_SEC)   - lam*(Cout_use - Cin_mid_use)
Sdot_rear   = central_diff(Cin_rear_use, DT_SEC)  - lam*(Cout_use - Cin_rear_use)
Sdot_front  = central_diff(Cin_front_use, DT_SEC) - lam*(Cout_use - Cin_front_use)
Sdot_fused  = dCin_fused - lam*(Cout_use - Cin_fused)
n_mid   = Sdot_mid   / beta
n_rear  = Sdot_rear  / beta
n_front = Sdot_front / beta
n_inst  = np.clip(np.nanmedian(np.vstack([n_mid, n_rear, n_front]), axis=0), 0, None)

# Dynamic Sdot
Sdot_adj, tau_seq, kλ_seq, kdep_seq, Cout_eff = dynamic_source_correction(
    Cin=Cin_fused, Cout=Cout_use, dCin=dCin_fused, lam=lam, Wmin=10, k_lambda_grid=np.linspace(0.8,1.2,9)
)

# Stitching
C_meas_stitched = bridge_blocks(C_meas, Cin_fused_RAW, gap_blocks)
Sdot_fused_stitched = bridge_blocks(Sdot_fused, Sdot_fused_RAW, gap_blocks)
n_inst_stitched = bridge_blocks(n_inst, Sdot_fused_RAW/beta, gap_blocks)

# Kalman inputs & runs
U=np.column_stack([lam, Cout_use, np.full(N,beta)])
y=C_meas.copy()
kf_x,kf_P,kf_xp,kf_Pp,kf_F = kf_run(y,U,x0,P0,Q,R,DT_SEC,valid)
ekf_x,ekf_P,_,_,_          = ekf_run(y,U,x0,P0,Q,R,DT_SEC,valid)
ukf_x,ukf_P                = ukf_run(y,U,x0,P0,Q,R,DT_SEC,valid)
ckf_x,ckf_P                = ckf_run(y,U,x0,P0,Q,R,DT_SEC,valid)
enkf_x,enkf_P              = enkf_run(y,U,x0,P0,Q,R,DT_SEC,valid,Ne=120)

# Sliding window
W=max(int(SW_WINDOW_MIN),1)
y_mass=dCin_fused; u_mass = -lam*(Cin_fused - Cout_use)
n_sw = sliding_window_estimate(n_inst,y_mass,u_mass,beta,W,valid,mode=SW_MODE,avg_kind=SW_AVG_KIND)

# Smoothing
kf_xs,kf_Ps = rts_smooth(kf_x,kf_P,kf_xp,kf_Pp,kf_F)
KF_n_RTS    = kf_xs[:,1]
EnKF_n_raw  = enkf_x[:,1]
EnKF_n_EMA  = ema_filter(EnKF_n_raw, tau_min=EMA_TAU_min, dt_min=1.0)
EnKF_n_SG   = savgol_1d(EnKF_n_raw, window_min=SG_WINDOW_min, poly=SG_POLY)

# Discretization (기초)
occ_round03 = round_up_with_threshold(EnKF_n_raw, thr=0.3)
occ_hyst    = hysteresis_discretize(EnKF_n_raw, up_thr=HYST_UP, down_thr=HYST_DOWN,
                                    dwell=HYST_DWELL, max_jump_per_min=HYST_MAXJ,
                                    clip_min=0, clip_max=int(max(10,np.nanmax(EnKF_n_raw)+3)))

# 결과 DF
res = pd.DataFrame({
    "time_min": tmin, "valid": valid.astype(int),
    "C_meas": C_meas, "C_meas_stitched": C_meas_stitched,
    "n_inst": n_inst, "n_inst_stitched": n_inst_stitched, "n_sw": n_sw,
    "KF_n": kf_x[:,1], "EKF_n": ekf_x[:,1], "UKF_n": ukf_x[:,1], "CKF_n": ckf_x[:,1], "EnKF_n": EnKF_n_raw,
    "KF_n_RTS": KF_n_RTS, "EnKF_n_EMA": EnKF_n_EMA, "EnKF_n_SG": EnKF_n_SG,
    "occ_round03": occ_round03, "occ_hyst": occ_hyst,
    "KF_C": kf_x[:,0], "EKF_C": ekf_x[:,0], "UKF_C": ukf_x[:,0], "CKF_C": ckf_x[:,0], "EnKF_C": enkf_x[:,0],
    "Sdot_fused_RAW[ppm/s]": Sdot_fused_RAW,
    "Sdot_fused[ppm/s]":     Sdot_fused,
    "Sdot_fused_stitched[ppm/s]": Sdot_fused_stitched,
    "Sdot_fused_adj[ppm/s]": Sdot_adj, "tau_out[min]": tau_seq, "k_lambda": kλ_seq, "k_dep[1/s]": kdep_seq,
})
if "occupancy [count]" in df.columns:
    res["occ_true"] = df["occupancy [count]"].to_numpy(float)

# ===================== Online Detection (기초) =====================
H = np.array([[1,0,1]])
y_obs = res["C_meas"].to_numpy(float)
innov = np.full_like(y_obs, np.nan); nis = np.full_like(y_obs, np.nan)
for k in range(N):
    xp = kf_xp[k]; Pp = kf_Pp[k]
    if np.isfinite(y_obs[k]):
        nu = y_obs[k] - (H @ xp)[0]
        S  = (H @ Pp @ H.T + R)[0,0]
        innov[k] = nu; nis[k] = (nu*nu)/(S+1e-12)
res["innov"] = innov; res["NIS"] = nis
CHI2_THR = 6.63
res["alarm_NIS"] = (res["NIS"] >= CHI2_THR).astype(int)

def rolling_med_mad(x, w):
    s = pd.Series(x, dtype="float64")
    med = s.rolling(window=w, min_periods=1, center=True).median().to_numpy()
    mad = pd.Series(np.abs(x - med)).rolling(window=w, min_periods=1, center=True).median().to_numpy()
    mad_sigma = 1.4826 * mad; mad_sigma[mad_sigma<1e-9]=1e-9
    return med, mad_sigma
def glr_step(x, W=15):
    N=len(x); score=np.full(N, np.nan)
    for k in range(W, N):
        seg=x[k-W+1:k+1]
        if np.sum(np.isfinite(seg)) < W//2: continue
        med=np.nanmedian(seg); s=1.4826*np.nanmedian(np.abs(seg-med))+1e-9
        best=0.0
        for tau in range(1,W):
            a=seg[:tau]; b=seg[tau:]
            if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)): continue
            val=((np.nanmean(b)-np.nanmean(a))/s)**2
            if val>best: best=val
        score[k]=best
    return score
GLR_W=15; GLR_THR=9.0
glr_dn=glr_step(np.r_[np.nan, np.diff(np.nanmedian(np.vstack([res["KF_n_RTS"], res["EnKF_n_SG"], res["n_sw"]]), axis=0))], W=GLR_W)
res["GLR_dn"]=glr_dn; res["alarm_GLR"]=(np.nan_to_num(glr_dn)>=GLR_THR).astype(int)

# BOCPD (간단)
HAZARD_LAMBDA=30.0; hazard=1.0/HAZARD_LAMBDA
mu0,kappa0=0.0,1e-3; alpha0,beta0=2.0,1.0
def bocpd_run(x):
    N=len(x); RMAX=200; R=np.zeros((N,RMAX+1)); R[0,0]=1.0
    mu=np.full(RMAX+1,mu0); kappa=np.full(RMAX+1,kappa0)
    sigma2=beta0/(alpha0-1)
    for t in range(1,N):
        xt=x[t]
        if not np.isfinite(xt):
            R[t,:]=0.0; R[t,0]=1.0; mu[:]=mu0; kappa[:]=kappa0; continue
        pred = np.exp(-0.5*((xt-mu)**2)/(sigma2*(1+1/kappa))) / np.sqrt(2*np.pi*sigma2*(1+1/kappa)+1e-12)
        growth = R[t-1,:]*(1-hazard)*pred
        cp = np.sum(R[t-1,:]*hazard*pred)
        Rt = np.r_[cp, growth[:-1]]; s=np.sum(Rt); R[t,:]=Rt/(s+1e-12)
        mu = (kappa*mu + xt)/(kappa+1); kappa=kappa+1
    return R[:,0]
n_fused_cont = np.nanmedian(np.vstack([res["KF_n_RTS"], res["EnKF_n_SG"], res["n_sw"]]), axis=0)
dn = np.r_[np.nan, np.diff(n_fused_cont)]
cp_prob=bocpd_run(np.nan_to_num(dn, nan=0.0)); res["BOCPD_cp_prob"]=cp_prob; res["alarm_BOCPD"]=(cp_prob>=0.5).astype(int)

# CUSUM(ARL)
def tune_cusum_for_arl(dn, dt_min=1.0, target_arl_hours=6.0, shift_detect=0.8):
    dn_finite = dn[np.isfinite(dn)]
    if dn_finite.size < 30:
        sigma = np.nanstd(dn_finite) if dn_finite.size>1 else 0.5
    else:
        med = np.nanmedian(dn_finite); mad = np.nanmedian(np.abs(dn_finite - med))
        sigma = 1.4826*mad if mad>1e-9 else np.nanstd(dn_finite)
    k = max(0.1, shift_detect/2.0)
    N_target = max(60.0, target_arl_hours*60.0 / dt_min)
    H = np.clip( (np.log(N_target+1.0) * (sigma**2 + 1e-6)) / (k + 1e-6), 1.0, 20.0 )
    return float(k), float(H), float(sigma)
def cusum_online(dn, k, H):
    g_pos=g_neg=0.0
    alarm_up=np.zeros_like(dn,int); alarm_dn=np.zeros_like(dn,int)
    for i in range(1,len(dn)):
        x = dn[i]
        if not np.isfinite(x):
            g_pos = max(0.0, g_pos - k); g_neg = max(0.0, g_neg - k); continue
        g_pos = max(0.0, g_pos + (x - k)); g_neg = max(0.0, g_neg + (-x - k))
        if g_pos > H: alarm_up[i]=1; g_pos=0.0
        if g_neg > H: alarm_dn[i]=1; g_neg=0.0
    return alarm_up, alarm_dn
k_cusum, H_cusum, sigma_dn = tune_cusum_for_arl(dn, dt_min=1.0, target_arl_hours=6.0, shift_detect=0.8)
alarm_up_ARL, alarm_dn_ARL = cusum_online(dn, k_cusum, H_cusum)
res["alarm_CUSUM_UP_ARL"] = alarm_up_ARL; res["alarm_CUSUM_DN_ARL"] = alarm_dn_ARL
print(f"[CUSUM 튜닝] sigma≈{sigma_dn:.3f}, k={k_cusum:.2f}, H={H_cusum:.2f}")

# ===================== TV & HMM (기본) =====================
def tv1d_denoise(y, lam):
    y = np.asarray(y, dtype=float); n = len(y)
    if n == 0: return y
    x = np.zeros(n); k = k0 = 0
    vmin = y[0] - lam; vmax = y[0] + lam
    umin = lam; umax = -lam
    for i in range(1, n):
        val = y[i]
        umin += val - vmin; umax += val - vmax
        if umin < -lam:
            while k <= i-1: x[k] = vmin; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        elif umax > lam:
            while k <= i-1: x[k] = vmax; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        else:
            if umin >= lam: vmin += (umin - lam) / (i - k0 + 1); umin = lam
            if umax <= -lam: vmax += (umax + lam) / (i - k0 + 1); umax = -lam
    vbar = (vmin + vmax) / 2.0
    while k <= n-1: x[k] = vbar; k += 1
    return x

lambda_tv = 0.8
n_tv_cont = tv1d_denoise(n_fused_cont, lam=lambda_tv)
n_tv_disc = hysteresis_discretize(n_tv_cont, up_thr=max(0.6,HYST_UP), down_thr=min(0.4,1-HYST_DOWN),
                                  dwell=max(2,HYST_DWELL), max_jump_per_min=1, clip_min=0,
                                  clip_max=int(max(10, np.nanmax(n_tv_cont)+3)))
res["n_TV_cont"] = n_tv_cont; res["n_TV_disc"] = n_tv_disc

def viterbi_occupancy(y_cont, Nmax=10, sigma=0.6, p_stay=0.94, p_step=0.06, jump_penalty=3.5):
    T = len(y_cont); L = Nmax + 1; y = np.asarray(y_cont, float)
    log_emis = np.empty((T, L))
    for s in range(L):
        log_emis[:, s] = -0.5*((y - s)/sigma)**2 - np.log(sigma*np.sqrt(2*np.pi))
    logA = -np.inf * np.ones((L, L))
    for i in range(L):
        logA[i, i] = np.log(p_stay)
        if i-1 >= 0: logA[i, i-1] = np.log(p_step/2)
        if i+1 <= Nmax: logA[i, i+1] = np.log(p_step/2)
        for j in range(L):
            d = abs(i - j)
            if d >= 2: logA[i, j] = -jump_penalty*d
    for i in range(L):
        m = np.max(logA[i]); logA[i] = logA[i] - (m + np.log(np.sum(np.exp(logA[i]-m))))
    V = -np.inf*np.ones((T, L)); B = -np.ones((T, L), dtype=int)
    V[0,:] = -np.log(L) + log_emis[0,:]
    for t in range(1, T):
        for s in range(L):
            scores = V[t-1,:] + logA[:,s]
            j = np.argmax(scores); V[t,s] = scores[j] + log_emis[t,s]; B[t,s] = j
    path = np.zeros(T, dtype=int); path[-1] = int(np.argmax(V[-1,:]))
    for t in range(T-2, -1, -1): path[t] = B[t+1, path[t+1]]
    return path

# ===================== HMM Auto-Tune =====================
def fit_emission_scale(y_cont, n_true, valid=None):
    y = np.asarray(y_cont, float); n = np.asarray(n_true, float)
    if valid is None: m = np.isfinite(y) & np.isfinite(n)
    else: m = np.asarray(valid, bool) & np.isfinite(y) & np.isfinite(n)
    if m.sum() < 5: return 1.0, 0.0
    X = np.column_stack([n[m], np.ones(m.sum())])
    theta, *_ = np.linalg.lstsq(X, y[m], rcond=None); a, b = float(theta[0]), float(theta[1])
    if not np.isfinite(a): a=1.0
    if not np.isfinite(b): b=0.0
    return a, b
def viterbi_occupancy_scaled(y_cont, a=1.0, b=0.0, **kwargs):
    y_scaled = (np.asarray(y_cont, float) - b) / (a + 1e-9)
    return viterbi_occupancy(y_scaled, **kwargs)
def hmm_score_mae(n_hat, n_true, valid=None):
    n_hat = np.asarray(n_hat, float); n_true = np.asarray(n_true, float)
    if valid is None: m = np.isfinite(n_hat) & np.isfinite(n_true)
    else: m = np.asarray(valid, bool) & np.isfinite(n_hat) & np.isfinite(n_true)
    if m.sum() == 0: return np.inf
    return float(np.nanmean(np.abs(n_hat[m] - n_true[m])))
def tune_hmm_params(y_cont, n_true=None, valid=None, Nmax=None,
                    sigma_grid=(0.4,0.5,0.6,0.7,0.8),
                    p_stay_grid=(0.93,0.95,0.97,0.98),
                    p_step_grid=(0.06,0.05,0.04,0.03),
                    jump_penalty_grid=(3.0,3.5,4.0,5.0),
                    use_scale=True):
    y = np.asarray(y_cont, float)
    if Nmax is None:
        Nmax = int(np.nanmax(n_true) + 2) if n_true is not None and np.any(np.isfinite(n_true)) else int(max(6, np.nanmax(y) + 3))
    a, b = (1.0, 0.0)
    if use_scale and (n_true is not None) and np.any(np.isfinite(n_true)):
        a, b = fit_emission_scale(y, n_true, valid=valid)
    best = {"mae": np.inf, "params": None, "path": None}
    for sigma in sigma_grid:
        for p_stay in p_stay_grid:
            for p_step in p_step_grid:
                for jp in jump_penalty_grid:
                    if p_stay + p_step > 0.99: 
                        continue
                    path = viterbi_occupancy_scaled(y, a=a, b=b, Nmax=Nmax, sigma=sigma, p_stay=p_stay, p_step=p_step, jump_penalty=jp)
                    if n_true is not None and np.any(np.isfinite(n_true)):
                        mae = hmm_score_mae(path, n_true, valid=valid)
                    else:
                        dn = np.r_[0, np.diff(path)]
                        mae = np.mean(np.abs(dn) > 0) + 0.01*np.mean(np.abs(path - np.round(y)) )
                    if mae < best["mae"]:
                        best.update({"mae": mae, "params": dict(Nmax=Nmax, sigma=sigma, p_stay=p_stay, p_step=p_step, jump_penalty=jp), "path": path})
    return best["params"], best["path"], best["mae"], (a,b)

# 튠 실행
if "occ_true" in res.columns:
    best_params, n_hmm_best, best_mae, (a_emis, b_emis) = tune_hmm_params(
        y_cont = n_fused_cont,
        n_true = res["occ_true"].to_numpy(float),
        valid  = res["valid"].to_numpy().astype(bool),
        Nmax   = int(np.nanmax(res["occ_true"])) + 2,
        sigma_grid=(0.4,0.5,0.6,0.7,0.8),
        p_stay_grid=(0.93,0.95,0.97,0.98),
        p_step_grid=(0.06,0.05,0.04,0.03),
        jump_penalty_grid=(3.0,3.5,4.0,5.0),
        use_scale=True
    )
    print(f"[HMM 튜닝] best={best_params}, MAE={best_mae:.3f}, emission scale a={a_emis:.3f}, b={b_emis:.3f}")
    res["n_HMM_tuned"] = n_hmm_best
else:
    best_params = dict(Nmax=int(max(6, np.nanmax(n_fused_cont)+3)), sigma=0.6, p_stay=0.95, p_step=0.05, jump_penalty=3.5)
    res["n_HMM_tuned"] = viterbi_occupancy_scaled(n_fused_cont, a=1.0, b=0.0, **best_params)

# ===================== HMM을 공식 fused estimator로 채택 =====================
USE_HMM_AS_FUSED = True
if USE_HMM_AS_FUSED and "n_HMM_tuned" in res.columns:
    res["n_fused_final"] = res["n_HMM_tuned"].astype(float); fused_label = "HMM (tuned)"
else:
    res["n_fused_final"] = n_fused_cont.astype(float); fused_label = "n̂ (fused cont.)"

# n_ref로 갱신
n_ref = res["n_fused_final"].to_numpy(float)
dn_ref = np.r_[np.nan, np.diff(n_ref)]
res["dn"] = dn_ref
Sdot_use = res.get("Sdot_fused_adj[ppm/s]", res["Sdot_fused[ppm/s]"]).to_numpy(float)

# ===== 변화점 인덱스 (조합) =====
idxs = np.where(
    (res["alarm_NIS"]==1) | 
    (res["alarm_GLR"]==1) |
    (res["alarm_BOCPD"]==1) |
    (res["alarm_CUSUM_UP_ARL"]==1) |
    (res["alarm_CUSUM_DN_ARL"]==1)
)[0]

# 방향 판정 (UP/DOWN)
def classify_direction_binary(n_series, k, dn=None, Sdot=None,
                              pre_win=3, post_win=3, min_change=0.4,
                              dn_win=3, sdot_halfwin=2):
    N = len(n_series)
    s0=max(0, k-pre_win); e0=k
    s1=k+1; e1=min(N, k+1+post_win)
    d_med=0.0
    if (e0-s0)>0 and (e1-s1)>0:
        m0=np.nanmedian(n_series[s0:e0]); m1=np.nanmedian(n_series[s1:e1])
        d_med=float(m1-m0)
        if d_med>=min_change:  return "UP", d_med
        if d_med<=-min_change: return "DOWN", d_med
    if dn is not None and np.any(np.isfinite(dn)):
        s2=k+1; e2=min(N, k+1+dn_win)
        if (e2-s2)>0:
            dn_med=float(np.nanmedian(dn[s2:e2]))
            if np.isfinite(dn_med) and abs(dn_med)>1e-9:
                return ("UP" if dn_med>0 else "DOWN"), d_med
    if Sdot is not None and np.any(np.isfinite(Sdot)):
        s3=max(0, k - sdot_halfwin); e3=min(N, k + sdot_halfwin + 1)
        if (e3-s3)>0:
            sdot_med=float(np.nanmedian(Sdot[s3:e3]))
            if np.isfinite(sdot_med) and abs(sdot_med)>1e-9:
                return ("UP" if sdot_med>0 else "DOWN"), d_med
    return "UP", d_med

seen=set(); alarms_k=[]
for k in idxs:
    if any(abs(k-j)<=2 for j in seen): continue
    seen.add(k)
    label, delta = classify_direction_binary(n_ref, k, dn=dn_ref, Sdot=Sdot_use,
                                             pre_win=3, post_win=3, min_change=0.4,
                                             dn_win=3, sdot_halfwin=2)
    s=max(0,k-2); e=min(len(Sdot_use), k+3)
    sdot_med = float(np.nanmedian(Sdot_use[s:e])) if (e-s)>0 else 0.0
    consistency = 1.0 if ((label=="UP" and sdot_med>0) or (label=="DOWN" and sdot_med<0)) else 0.0
    alarms_k.append({"time_min": int(res["time_min"].iloc[k]), "k": int(k), "label": label,
                     "Δn(med)": float(delta), "Ṡ_consistency": float(consistency)})
events_dir = pd.DataFrame(alarms_k).sort_values("time_min").reset_index(drop=True)
print(f"\n[방향 판정 입력: {fused_label}]")
print("  알람 없음" if len(events_dir)==0 else events_dir.to_string(index=False))

# ===================== 플롯들 =====================
def shade_invalid(ax):
    mask = ~res["valid"].astype(bool).to_numpy()
    if mask.any():
        starts=np.where(np.diff(np.r_[0,mask.astype(int)])==1)[0]
        ends  =np.where(np.diff(np.r_[mask.astype(int),0])==-1)[0]
        for s,e in zip(starts,ends): ax.axvspan(s,e-1,color="0.92",alpha=0.9)

# Summary
plt.figure(figsize=(13,10))
ax1=plt.subplot(3,1,1)
if "occ_true" in res.columns: ax1.step(res["time_min"], res["occ_true"], where="post", label="True", linewidth=1.5)
ax1.plot(res["time_min"], res["n_inst_stitched"], label="Mass n̂ (instant, stitched)")
ax1.plot(res["time_min"], res["EnKF_n"], label="EnKF n̂")
shade_invalid(ax1); ax1.set_ylabel("Occupants [count]")
ax1.set_title("Filters & Mass-balance (Delay-comp + Dynamic Ṡ + AER-gap Stitching)")
ax1.grid(True,alpha=0.3); ax1.legend(ncol=4,fontsize=9,loc="upper left")


plt.tight_layout()
if SAVE_FIG:
    p=FILE_PATH.parent/("A_filters_delay_HMMref.png")
    plt.savefig(p,dpi=200,bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# Sdot 비교
plt.figure(figsize=(13,6))
ax=plt.gca()
ax.plot(res["time_min"], res["Sdot_fused_RAW[ppm/s]"], label="Ṡ fused RAW", linewidth=1.0)
ax.plot(res["time_min"], res["Sdot_fused_stitched[ppm/s]"], label="Ṡ fused FILTERED (stitched)", linewidth=1.6)
ax.plot(res["time_min"], res["Sdot_fused_adj[ppm/s]"], label="Ṡ fused DYNAMIC", linewidth=2.0)
ax.axhline(0, linewidth=0.8); shade_invalid(ax)
ax.set_xlabel("Time [min]"); ax.set_ylabel("Ṡ [ppm/s]")
ax.set_title("CO₂ Source Ṡ — RAW vs FILTERED vs DYNAMIC")
ax.grid(True,alpha=0.3); ax.legend(loc="upper left")
plt.tight_layout()
if SAVE_FIG:
    p=FILE_PATH.parent/("B_sdot_dynamic_HMMref.png")
    plt.savefig(p,dpi=200,bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ===== 알람 플롯(UP/DOWN 라벨 + True) =====
def plot_events_clean_with_truth(ax, t, y_ref, events_df,
                                 true_series=None, true_label="True occupants",
                                 strip_frac=0.20, n_rows=3, min_dx=3, text_size=9):
    ax.plot(t, y_ref, label="n̂ (ref)", linewidth=2)
    if true_series is not None and np.any(np.isfinite(true_series)):
        ax.step(t, true_series, where="post", label=true_label, linewidth=1.8, alpha=0.75)
    if events_df is None or len(events_df)==0:
        ax.grid(True, alpha=0.3); ax.set_ylabel("Occupants [count]"); return
    def _label_to_cd(lab, fallback_sign=+1):
        if lab == "UP": return "#0066cc", "▲"
        if lab == "DOWN": return "#cc3300", "▼"
        return ("#0066cc","#cc3300")[fallback_sign<0], ("▲","▼")[fallback_sign<0]
    ev = events_df.sort_values("time_min").reset_index(drop=True)
    for _, r in ev.iterrows():
        tt=float(r["time_min"]); kk=int(r["k"]); lab=str(r["label"]); c,_=_label_to_cd(lab)
        ax.axvline(tt, color=c, linestyle="--", alpha=0.35, linewidth=1.0)
        ax.scatter(tt, y_ref[kk], color=c, s=40, zorder=3, edgecolor="white", linewidth=0.6)
    y0,y1=ax.get_ylim(); pad=(y1-y0)*strip_frac; ax.set_ylim(y0, y1+pad)
    rows_x_last=[-np.inf]*n_rows; row_y=np.linspace(y1+pad*0.20, y1+pad*0.85, n_rows); added={}
    for _, r in ev.iterrows():
        tt=float(r["time_min"]); kk=int(r["k"]); lab=str(r["label"])
        delta=float(r["Δn(med)"]); conf=float(r["Ṡ_consistency"]); c,mk=_label_to_cd(lab)
        row_id=0
        for rr in range(n_rows):
            if (tt - rows_x_last[rr]) >= min_dx: row_id=rr; break
            if rr==n_rows-1: row_id=rr
        rows_x_last[row_id]=tt; ytxt=row_y[row_id]
        ax.plot([tt, tt],[y_ref[kk], ytxt-0.02*pad], color=c, alpha=0.35, linewidth=0.8, linestyle=":")
        txt=f"{mk} {lab}  Δ={delta:+.1f}, Ṡ={conf:.0f}"
        t_obj=ax.text(tt, ytxt, txt, ha="center", va="center", fontsize=text_size, color="black",
                      bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9, edgecolor=c, linewidth=0.8))
        added.setdefault(lab,(t_obj,lab))
    base_h,base_l=ax.get_legend_handles_labels()
    extra_h=[h for h,_ in added.values()]; extra_l=list(added.keys())
    lbl2h={lab:hdl for lab,hdl in zip(base_l+extra_l, base_h+extra_h)}
    ax.legend(lbl2h.values(), lbl2h.keys(), loc="upper left", ncol=2, fontsize=9)
    ax.grid(True, alpha=0.3); ax.set_ylabel("Occupants [count]")
    ax.set_title("Alarms (UP/DOWN labels in top strip) + True occupants")

plt.figure(figsize=(13,6))
ax = plt.gca()
true_n = res["occ_true"].to_numpy(float) if "occ_true" in res.columns else None
plot_events_clean_with_truth(
    ax=ax,
    t=res["time_min"].to_numpy(int),
    y_ref=res["n_fused_final"].to_numpy(float),
    events_df=events_dir,
    true_series=true_n, true_label="True occupants",
    strip_frac=0.20, n_rows=3, min_dx=3, text_size=9
)
ax.set_xlabel("Time [min]"); ax.set_title(f"Alarms (input = {fused_label})")
plt.tight_layout()
if SAVE_FIG:
    p = FILE_PATH.parent / "J_outlier_direction_labels_clean_UPDOWN_HMMref.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ===================== 저장 =====================
out_csv = FILE_PATH.parent / "all_in_one_HMMref_output.csv"
res.to_csv(out_csv, index=False, encoding="utf-8-sig")
print(f"[저장] {out_csv}")



# ===================== Calibration & Dynamic-Characteristics Evaluation Report =====================
from collections import defaultdict

CALIB_MIN = max(15, EXCLUDE_ON_START_MIN + 10)   # 초기 캘리브레이션 구간 길이(분)
TOL_MIN   = 3                                    # 변화점 매칭 허용 오차(±분)
OUT_DIR   = FILE_PATH.parent

def neg_sdot_area(v):
    v = np.asarray(v, float)
    m = np.isfinite(v) & (v < 0)
    return float(np.abs(v[m]).sum())

def extract_change_indices_int(series):
    s = np.asarray(series, float)
    m = np.isfinite(s)
    idx = np.where((np.r_[False, np.diff(s[m]) != 0]))[0]
    # map back to original indices
    orig = np.where(m)[0]
    return orig[idx]

def match_events_within_tol(trues, dets, tol=TOL_MIN):
    trues = list(sorted(set(int(t) for t in trues)))
    dets  = list(sorted(set(int(d) for d in dets)))
    tp, fp, fn = 0, 0, 0
    delays = []
    used = set()
    for t in trues:
        # find nearest detection within tolerance
        cand = [(abs(d - t), d) for d in dets if abs(d - t) <= tol and d not in used]
        if cand:
            cand.sort()
            d = cand[0][1]
            tp += 1
            delays.append(abs(d - t))
            used.add(d)
        else:
            fn += 1
    for d in dets:
        if d not in used:
            fp += 1
    return tp, fp, fn, np.array(delays, float)

def describe_detection(tp, fp, fn, delays):
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
    delay_mean = float(np.mean(delays)) if delays.size>0 else np.nan
    delay_med  = float(np.median(delays)) if delays.size>0 else np.nan
    return dict(precision=prec, recall=rec, F1=f1, delay_mean=delay_mean, delay_median=delay_med)

def summarize_nis(nis):
    nis = np.asarray(nis, float)
    nis = nis[np.isfinite(nis)]
    if nis.size == 0:
        return dict(NIS_mean=np.nan, NIS_median=np.nan, NIS_p95=np.nan)
    return dict(NIS_mean=float(np.mean(nis)),
                NIS_median=float(np.median(nis)),
                NIS_p95=float(np.quantile(nis, 0.95)))

def acf(x, nlags=10):
    x = np.asarray(x, float)
    m = np.isfinite(x)
    x = x[m]
    x = x - np.mean(x) if x.size else x
    if x.size <= 1: return np.zeros(nlags+1)
    c = np.correlate(x, x, mode="full")[x.size-1:]
    c = c / c[0]
    return c[:nlags+1]

# ---------- 데이터 분할(캘리브레이션/검증) ----------
split_k = min(len(res)-1, int(CALIB_MIN))
mask_cal = res["time_min"] <= res["time_min"].iloc[split_k]
mask_val = ~mask_cal

# ---------- 물리/통계 지표 ----------
metrics = defaultdict(lambda: np.nan)

# 음수 Sdot 면적(전체/검증)
metrics["negSdot_total"] = neg_sdot_area(res.get("Sdot_fused_adj[ppm/s]", res["Sdot_fused[ppm/s]"]))
metrics["negSdot_valid"] = neg_sdot_area(res.get("Sdot_fused_adj[ppm/s]", res["Sdot_fused[ppm/s]"])[mask_val])

# KF 일관성 (NIS)
nis_stats_all = summarize_nis(res["NIS"])
nis_stats_val = summarize_nis(res["NIS"][mask_val])
for k,v in nis_stats_all.items():
    metrics[f"{k}_all"] = v
for k,v in nis_stats_val.items():
    metrics[f"{k}_val"] = v

# 레벨 MAE (True가 있을 때만)
if "occ_true" in res.columns:
    true = res["occ_true"].to_numpy(float)
    cand = {
        "n_fused_final(HMMref)": res["n_fused_final"].to_numpy(float),
        "HMM_tuned": res.get("n_HMM_tuned", np.full_like(true,np.nan)),
        "TV_disc":   res.get("n_TV_disc",   np.full_like(true,np.nan)),
        "KF_RTS":    res.get("KF_n_RTS",    np.full_like(true,np.nan)),
        "EnKF_SG":   res.get("EnKF_n_SG",   np.full_like(true,np.nan)),
        "SW_reg":    res.get("n_sw",        np.full_like(true,np.nan)),
    }
    for name, est in cand.items():
        m_all = np.isfinite(true) & np.isfinite(est)
        m_val = m_all & mask_val.to_numpy()
        if np.any(m_all):
            metrics[f"MAE[{name}]_all"] = float(np.mean(np.abs(true[m_all]-est[m_all])))
        if np.any(m_val):
            metrics[f"MAE[{name}]_val"] = float(np.mean(np.abs(true[m_val]-est[m_val])))

# 변화점(입·퇴실) 성능 (True가 있을 때만)
if "occ_true" in res.columns:
    # True 변화점
    cp_true_idx = extract_change_indices_int(res["occ_true"])
    # 검지된 변화점(조합 알람)
    cp_det_idx  = np.array([int(k) for k in np.where(
        (res["alarm_NIS"]==1) | (res["alarm_GLR"]==1) | (res["alarm_BOCPD"]==1) |
        (res["alarm_CUSUM_UP_ARL"]==1) | (res["alarm_CUSUM_DN_ARL"]==1)
    )[0]], int)

    # 전체
    tp,fp,fn,delays = match_events_within_tol(cp_true_idx, cp_det_idx, tol=TOL_MIN)
    det_all = describe_detection(tp,fp,fn,delays)
    for k,v in det_all.items(): metrics[f"Detect_{k}_all"] = v

    # 검증 구간
    tmask = (res["time_min"].to_numpy(int) > res["time_min"].iloc[split_k])
    tp,fp,fn,delays = match_events_within_tol(cp_true_idx[tmask[cp_true_idx]],
                                              cp_det_idx[tmask[cp_det_idx]],
                                              tol=TOL_MIN)
    det_val = describe_detection(tp,fp,fn,delays)
    for k,v in det_val.items(): metrics[f"Detect_{k}_val"] = v

# ---------- 리포트 저장 ----------
report = pd.DataFrame([metrics])
csv_path = OUT_DIR / "Z_eval_report.csv"
report.to_csv(csv_path, index=False, encoding="utf-8-sig")
print(f"[리포트 저장] {csv_path}")
print(report.T.to_string(header=False))

# ---------- 보조 플롯: 혁신 ACF, NIS 히스토그램 ----------
innov = res["innov"].to_numpy(float)
acf_vals = acf(innov, nlags=10)
plt.figure(figsize=(11,4))

x_acf = range(len(acf_vals))
markerline, stemlines, baseline = plt.stem(x_acf, acf_vals)  # 인자 제거
plt.setp(stemlines, linewidth=1.0)
plt.setp(markerline, markersize=4)

plt.title("Innovation ACF (lags 0..10)"); plt.xlabel("lag [min]"); plt.ylabel("ACF")
plt.grid(True, alpha=0.3)
plt.tight_layout()
if SAVE_FIG:
    p = OUT_DIR / "Z_eval_innovation_ACF.png"
    plt.savefig(p, dpi=160, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

nis_vals = res["NIS"].to_numpy(float)
nis_vals = nis_vals[np.isfinite(nis_vals)]
plt.figure(figsize=(11,4))
plt.hist(nis_vals, bins=30, density=True, alpha=0.7)
plt.axvline(6.63, color="r", linestyle="--", label="χ²(1,0.99)≈6.63")
plt.title("NIS Histogram"); plt.xlabel("NIS"); plt.ylabel("Density"); plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
if SAVE_FIG:
    p = OUT_DIR / "Z_eval_NIS_hist.png"
    plt.savefig(p, dpi=160, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()


# ===================== Accuracy metrics (RMSE / CVRMSE / MAE) and MAE plot =====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 옵션: n_inst(즉시값) Baseline 비교 포함 여부 ---
INCLUDE_BASELINE_INST = True  # False로 두면 n_sw만 Baseline로 사용

def compute_metrics(y_true, y_pred, mask=None, eps=1e-12):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if mask is None:
        m = np.isfinite(y_true) & np.isfinite(y_pred)
    else:
        m = np.asarray(mask, bool) & np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return dict(RMSE=np.nan, CVRMSE=np.nan, MAE=np.nan, R2=np.nan, N=0)
    err = y_pred[m] - y_true[m]
    rmse = float(np.sqrt(np.mean(err**2)))
    mae  = float(np.mean(np.abs(err)))
    mean_true = float(np.mean(y_true[m]))
    cvrmse = float(100.0 * rmse / (abs(mean_true) + eps))  # [%]
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true[m] - mean_true)**2))
    r2 = float(1.0 - ss_res/(ss_tot + eps))
    return dict(RMSE=rmse, CVRMSE=cvrmse, MAE=mae, R2=r2, N=int(m.sum()))

if "occ_true" not in res.columns:
    print("[경고] occ_true(실제 재실자수) 없음: 지표를 계산할 수 없습니다.")
else:
    y_true = res["occ_true"].to_numpy(float)
    valid_mask = res["valid"].to_numpy().astype(bool) if "valid" in res.columns else np.isfinite(y_true)

    # ---- Baseline 1: Sliding-window mass-balance (pre-KF) ----
    y_baseline_sw = res.get("n_sw", res.get("n_inst", np.full_like(y_true, np.nan))).to_numpy(float)

    # ---- Baseline 2: Instant mass-balance (n_inst, pre-KF) [선택적] ----
    if INCLUDE_BASELINE_INST:
        if "n_inst" in res.columns:
            y_baseline_inst = res["n_inst"].to_numpy(float)
        else:
            try:
                beta_local = beta_from(Gpp_Lmin, V_m3)
            except NameError:
                beta_local = (Gpp_Lmin*1e-3/60.0)/V_m3 * 1e6
            if "Sdot_fused_adj[ppm/s]" in res.columns:
                Sdot_for_inst = res["Sdot_fused_adj[ppm/s]"].to_numpy(float)
            elif "Sdot_fused[ppm/s]" in res.columns:
                Sdot_for_inst = res["Sdot_fused[ppm/s]"].to_numpy(float)
            else:
                Sdot_for_inst = np.full_like(y_true, np.nan)
            y_baseline_inst = np.clip(Sdot_for_inst / (beta_local if beta_local!=0 else 1.0), 0, None)

    # ---- Pre-HMM (연속 융합, 정수화 전) ----
    y_prefused = np.nanmedian(
        np.vstack([
            res.get("KF_n_RTS", np.full_like(y_true, np.nan)).to_numpy(float),
            res.get("EnKF_n_SG", np.full_like(y_true, np.nan)).to_numpy(float),
            res.get("n_sw", np.full_like(y_true, np.nan)).to_numpy(float)
        ]),
        axis=0
    )

    # ---- Final (HMM+AutoTune 이후, 공식 fused 정수 추정) ----
    y_final = res.get("n_fused_final",
                      res.get("n_HMM_tuned", np.full_like(y_true, np.nan))
                     ).to_numpy(float)

    # --- 지표 계산 (전체 + 검증구간) ---
    metrics_all = {
        "Baseline(pre-KF:n_sw)": compute_metrics(y_true, y_baseline_sw),
        "Pre-HMM(n_fused_cont)": compute_metrics(y_true, y_prefused),
        "Final(HMM+Auto)":       compute_metrics(y_true, y_final),
    }
    metrics_val = {
        "Baseline(pre-KF:n_sw)": compute_metrics(y_true, y_baseline_sw, mask=valid_mask),
        "Pre-HMM(n_fused_cont)": compute_metrics(y_true, y_prefused, mask=valid_mask),
        "Final(HMM+Auto)":       compute_metrics(y_true, y_final, mask=valid_mask),
    }
    if INCLUDE_BASELINE_INST:
        metrics_all["Baseline(pre-KF:n_inst)"] = compute_metrics(y_true, y_baseline_inst)
        metrics_val["Baseline(pre-KF:n_inst)"] = compute_metrics(y_true, y_baseline_inst, mask=valid_mask)

    # --- 표로 저장 (RMSE / CVRMSE / MAE / R2 전부 포함) ---
    df_all = pd.DataFrame(metrics_all).T.round(4); df_all["Split"] = "All"
    df_val = pd.DataFrame(metrics_val).T.round(4); df_val["Split"] = "ValidationOnly(valid==1)"
    df_metrics = pd.concat([df_all, df_val], axis=0)
    out_csv_metrics = FILE_PATH.parent / "Z_metrics_RMSE_CVRMSE_R2.csv"
    df_metrics.to_csv(out_csv_metrics, encoding="utf-8-sig")
    print(f"[저장] {out_csv_metrics}")
    print(df_metrics)

    # ============= MAE 막대차트 (All & Validation 비교) =============
    # 표시 순서 결정
    methods = ["Baseline(pre-KF:n_sw)"]
    if INCLUDE_BASELINE_INST:
        methods.append("Baseline(pre-KF:n_inst)")
    methods += ["Pre-HMM(n_fused_cont)", "Final(HMM+Auto)"]

    mae_all = [metrics_all[m]["MAE"] for m in methods]
    mae_val = [metrics_val[m]["MAE"] for m in methods]

    x = np.arange(len(methods))
    w = 0.37

    plt.figure(figsize=(12,5))
    ax = plt.gca()
    b1 = ax.bar(x - w/2, mae_all, width=w, label="All", alpha=0.75)
    b2 = ax.bar(x + w/2, mae_val, width=w, label="ValidationOnly", alpha=0.9)

    # 수치 표기
    def annotate(barc):
        for b in barc:
            h = b.get_height()
            ax.annotate(f"{h:.2f}", xy=(b.get_x()+b.get_width()/2, h),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
    annotate(b1); annotate(b2)

    ax.set_xticks(x); ax.set_xticklabels(methods, rotation=12, ha="right")
    ax.set_ylabel("MAE [persons]")
    ax.set_title("Occupancy MAE comparison (All vs ValidationOnly)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    plt.tight_layout()
    if SAVE_FIG:
        p = FILE_PATH.parent / "Z_metrics_MAE_plot.png"
        plt.savefig(p, dpi=180, bbox_inches="tight"); print(f"[저장] {p}")
    plt.show()

# ============= RMSE 막대차트 (All & Validation 비교) =============
rmse_all = [metrics_all[m]["RMSE"] for m in methods]
rmse_val = [metrics_val[m]["RMSE"] for m in methods]

x = np.arange(len(methods))
w = 0.37

plt.figure(figsize=(12,5))
ax = plt.gca()
b1 = ax.bar(x - w/2, rmse_all, width=w, label="All", alpha=0.75)
b2 = ax.bar(x + w/2, rmse_val, width=w, label="ValidationOnly", alpha=0.9)

def annotate(barc):
    for b in barc:
        h = b.get_height()
        ax.annotate(f"{h:.2f}", xy=(b.get_x()+b.get_width()/2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

annotate(b1); annotate(b2)

ax.set_xticks(x); ax.set_xticklabels(methods, rotation=12, ha="right")
ax.set_ylabel("RMSE [persons]")
ax.set_title("Occupancy RMSE comparison (All vs ValidationOnly)")
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="upper right")

plt.tight_layout()
if SAVE_FIG:
    p = FILE_PATH.parent / "Z_metrics_RMSE_plot.png"
    plt.savefig(p, dpi=180, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ============= CVRMSE 막대차트 (All & Validation 비교) =============
cvrmse_all = [metrics_all[m]["CVRMSE"] for m in methods]
cvrmse_val = [metrics_val[m]["CVRMSE"] for m in methods]

x = np.arange(len(methods))
w = 0.37

plt.figure(figsize=(12,5))
ax = plt.gca()
b1 = ax.bar(x - w/2, cvrmse_all, width=w, label="All", alpha=0.75)
b2 = ax.bar(x + w/2, cvrmse_val, width=w, label="ValidationOnly", alpha=0.9)

annotate(b1); annotate(b2)

ax.set_xticks(x); ax.set_xticklabels(methods, rotation=12, ha="right")
ax.set_ylabel("CVRMSE [%]")
ax.set_title("Occupancy CVRMSE comparison (All vs ValidationOnly)")
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="upper right")

plt.tight_layout()
if SAVE_FIG:
    p = FILE_PATH.parent / "Z_metrics_CVRMSE_plot.png"
    plt.savefig(p, dpi=180, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()


# ===================== Improvement labels (Final vs others, ValidationOnly) =====================
def annotate_improvement_vs_final(ax, methods, metrics_val, metric_name="MAE",
                                  final_key="Final(HMM+Auto)", color="tab:green"):
    """
    각 방법의 ValidationOnly 지표를 Final(HMM+Auto)와 비교해
    개선율(%) = (method - final) / method * 100 을 막대 위에 표기.
    """
    if final_key not in metrics_val:
        return
    final_val = metrics_val[final_key][metric_name]
    for i, m in enumerate(methods):
        if m == final_key:  # Final 막대는 생략
            continue
        v = metrics_val[m][metric_name]
        if v is None or np.isnan(v) or v == 0:
            continue
        improv = (v - final_val) / v * 100.0  # Final로 낮아진 비율(+면 개선)
        # 현재 Axes의 모든 patch(막대) 중 i번째 'ValidationOnly' 막대 위 좌표 찾기
        # 방금 그린 플롯의 막대 순서가 [All, ValidationOnly]라고 가정
        bars = [p for p in ax.patches if isinstance(p, plt.Rectangle) and p.get_width() > 0]
        # ValidationOnly 막대: 오른쪽 세트이므로 인덱스를 한 칸 건너뛰며 찾음
        # 더 안전하게 x 좌표가 i에 가장 가까운 오른쪽 막대를 고른다.
        cand = sorted(bars, key=lambda b: abs((b.get_x()+b.get_width()/2) - i))
        if cand:
            b = cand[0]
            ax.text(b.get_x()+b.get_width()/2, b.get_height(),
                    f"↓{improv:.0f}%",
                    ha="center", va="bottom", fontsize=9, color=color, fontweight="bold")

# MAE 플롯 개선율(ValidationOnly 기준)
ax = plt.gca()  # 방금 그린 그림의 Axes (MAE 차트 직후에 호출해야 함)
annotate_improvement_vs_final(ax, methods, metrics_val, metric_name="MAE")

# RMSE 플롯 개선율
# (RMSE 차트 코드 아래에서 한 번 더 실행)
ax = plt.gca()
annotate_improvement_vs_final(ax, methods, metrics_val, metric_name="RMSE")

# CVRMSE 플롯 개선율
ax = plt.gca()
annotate_improvement_vs_final(ax, methods, metrics_val, metric_name="CVRMSE")


# ===================== Segment-wise (step-wise) diagnostics =====================
def get_change_indices(y):
    y = np.asarray(y, float)
    m = np.isfinite(y)
    idx = np.where(np.r_[False, np.diff(y[m]) != 0])[0]  # mask 내 인덱스
    orig = np.where(m)[0]
    return orig[idx]

def segment_metrics(y_true, y_pred, t_index, mask=None):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if mask is None:
        m = np.isfinite(y_true) & np.isfinite(y_pred)
    else:
        m = np.asarray(mask, bool) & np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() == 0:
        return dict(RMSE=np.nan, MAE=np.nan, N=0)
    e = y_pred[m] - y_true[m]
    return dict(RMSE=float(np.sqrt(np.mean(e**2))),
                MAE=float(np.mean(np.abs(e))),
                N=int(m.sum()),
                t_start=int(t_index[m][0]), t_end=int(t_index[m][-1]))

if "occ_true" in res.columns:
    t_idx = res["time_min"].to_numpy(int)
    y_true = res["occ_true"].to_numpy(float)

    # 대상 시리즈
    y_prefused = np.nanmedian(
        np.vstack([
            res.get("KF_n_RTS", np.full_like(y_true, np.nan)).to_numpy(float),
            res.get("EnKF_n_SG", np.full_like(y_true, np.nan)).to_numpy(float),
            res.get("n_sw", np.full_like(y_true, np.nan)).to_numpy(float)
        ]), axis=0
    )
    y_final = res.get("n_fused_final",
                      res.get("n_HMM_tuned", np.full_like(y_true, np.nan))
                     ).to_numpy(float)

    # 변화점 기반 세그먼트
    cps = get_change_indices(y_true)
    bounds = np.r_[0, cps, len(y_true)-1]  # 구간 경계 인덱스들
    seg_rows = []
    for i in range(len(bounds)-1):
        s = bounds[i]
        e = bounds[i+1]
        if e <= s: 
            continue
        seg_mask = np.zeros_like(y_true, dtype=bool)
        seg_mask[s:e+1] = True

        # Validation 마스크가 있으면 교집합
        if "valid" in res.columns:
            seg_mask = seg_mask & res["valid"].to_numpy().astype(bool)

        # 구간의 대표 true level
        true_level = np.nanmedian(y_true[seg_mask]) if seg_mask.any() else np.nan

        m_pref = segment_metrics(y_true, y_prefused, t_idx, mask=seg_mask)
        m_final= segment_metrics(y_true, y_final,    t_idx, mask=seg_mask)

        seg_rows.append(dict(
            seg_id = i+1,
            t_start = m_final.get("t_start", int(t_idx[s])),
            t_end   = m_final.get("t_end",   int(t_idx[e])),
            minutes = int(t_idx[e]-t_idx[s]+1),
            true_level = float(true_level),
            RMSE_preHMM = m_pref["RMSE"], MAE_preHMM = m_pref["MAE"], N_preHMM = m_pref["N"],
            RMSE_final  = m_final["RMSE"], MAE_final  = m_final["MAE"], N_final  = m_final["N"],
            RMSE_improv_pct = ((m_pref["RMSE"]-m_final["RMSE"])/m_pref["RMSE"]*100.0) if m_pref["RMSE"]>0 else np.nan,
            MAE_improv_pct  = ((m_pref["MAE"] -m_final["MAE"] )/m_pref["MAE"] *100.0) if m_pref["MAE"] >0 else np.nan,
        ))

    seg_df = pd.DataFrame(seg_rows)
    out_seg_csv = FILE_PATH.parent / "Z_metrics_by_segment.csv"
    seg_df.to_csv(out_seg_csv, index=False, encoding="utf-8-sig")
    print(f"[세그먼트 요약 저장] {out_seg_csv}")
    display_cols = ["seg_id","t_start","t_end","minutes","true_level",
                    "RMSE_preHMM","RMSE_final","RMSE_improv_pct",
                    "MAE_preHMM","MAE_final","MAE_improv_pct"]
    print(seg_df[display_cols].round(3).to_string(index=False))

    # ---------- 세그먼트별 RMSE 막대차트 ----------
    if len(seg_df):
        X = np.arange(len(seg_df))
        w = 0.38
        plt.figure(figsize=(max(10, len(seg_df)*0.8), 5))
        ax = plt.gca()
        b1 = ax.bar(X - w/2, seg_df["RMSE_preHMM"], width=w, label="Pre-HMM", alpha=0.75)
        b2 = ax.bar(X + w/2, seg_df["RMSE_final"],  width=w, label="Final(HMM+Auto)", alpha=0.9)

        # 개선율 표기(막대 위)
        for i,(p,f) in enumerate(zip(seg_df["RMSE_preHMM"], seg_df["RMSE_final"])):
            if np.isfinite(p) and p>0 and np.isfinite(f):
                improv = (p - f)/p*100.0
                ax.text(i + w/2, f, f"↓{improv:.0f}%", ha="center", va="bottom",
                        fontsize=9, color="tab:green", fontweight="bold")

        ax.set_xticks(X)
        ax.set_xticklabels([f"S{i+1}\n{int(s)}–{int(e)}"
                            for i,(s,e) in enumerate(zip(seg_df["t_start"], seg_df["t_end"]))],
                          rotation=0)
        ax.set_ylabel("RMSE [persons]")
        ax.set_title("Segment-wise RMSE (True step segments)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right")
        plt.tight_layout()
        if SAVE_FIG:
            p = FILE_PATH.parent / "Z_metrics_segment_RMSE.png"
            plt.savefig(p, dpi=180, bbox_inches="tight"); print(f"[저장] {p}")
        plt.show()

    # ---------- 세그먼트별 MAE 막대차트 ----------
    if len(seg_df):
        X = np.arange(len(seg_df))
        w = 0.38
        plt.figure(figsize=(max(10, len(seg_df)*0.8), 5))
        ax = plt.gca()
        b1 = ax.bar(X - w/2, seg_df["MAE_preHMM"], width=w, label="Pre-HMM", alpha=0.75)
        b2 = ax.bar(X + w/2, seg_df["MAE_final"],  width=w, label="Final(HMM+Auto)", alpha=0.9)

        for i,(p,f) in enumerate(zip(seg_df["MAE_preHMM"], seg_df["MAE_final"])):
            if np.isfinite(p) and p>0 and np.isfinite(f):
                improv = (p - f)/p*100.0
                ax.text(i + w/2, f, f"↓{improv:.0f}%", ha="center", va="bottom",
                        fontsize=9, color="tab:green", fontweight="bold")

        ax.set_xticks(X)
        ax.set_xticklabels([f"S{i+1}\n{int(s)}–{int(e)}"
                            for i,(s,e) in enumerate(zip(seg_df["t_start"], seg_df["t_end"]))],
                          rotation=0)
        ax.set_ylabel("MAE [persons]")
        ax.set_title("Segment-wise MAE (True step segments)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper right")
        plt.tight_layout()
        if SAVE_FIG:
            p = FILE_PATH.parent / "Z_metrics_segment_MAE.png"
            plt.savefig(p, dpi=180, bbox_inches="tight"); print(f"[저장] {p}")
        plt.show()


# ===================== Plot: True occupants vs Final reference (HMM+Auto) =====================
import numpy as np
import matplotlib.pyplot as plt

# 준비
t = res["time_min"].to_numpy(int)

# True occupants
if "occ_true" in res.columns:
    y_true = res["occ_true"].to_numpy(float)
else:
    y_true = np.full(len(t), np.nan)
    print("[경고] 'occ_true' 열이 없어 True 라인은 비게 됩니다.")

# Final reference (HMM+Auto) — 없으면 n_HMM_tuned 대체
if "n_fused_final" in res.columns:
    y_final = res["n_fused_final"].to_numpy(float)
elif "n_HMM_tuned" in res.columns:
    y_final = res["n_HMM_tuned"].to_numpy(float)
else:
    y_final = np.full(len(t), np.nan)
    print("[경고] 'n_fused_final' 또는 'n_HMM_tuned' 열이 없습니다.")

# 유효구간 마스크(있으면 사용)
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones_like(t, dtype=bool)

plt.figure(figsize=(12.5, 5))
ax = plt.gca()

# True: 계단으로 표시(누락값은 자동 건너뜀)
if np.isfinite(y_true).any():
    ax.step(t, y_true, where="post", label="True occupants", linewidth=2.2, color="black", alpha=0.9, zorder=3)

# Final: 계단(정수) 또는 연속선 — 값이 정수면 step, 아니면 선
if np.isfinite(y_final).any():
    # 정수형 여부 판단(소수부 최대값)
    is_integer_like = np.nanmax(np.abs(y_final - np.round(y_final))) < 1e-6
    if is_integer_like:
        ax.step(t, y_final, where="post", label="Final (HMM+Auto)", linewidth=2.0, color="#1f77b4", zorder=2)
    else:
        ax.plot(t, y_final, label="Final (HMM+Auto)", linewidth=2.0, color="#1f77b4", zorder=2)

# (선택) 유효구간이 아닌 곳을 흐리게 배경 처리
if "valid" in res.columns:
    inv = ~valid
    if inv.any():
        # 연속 블록만 찾아 음영
        idx = np.where(inv)[0]
        # 블록 분할
        splits = np.where(np.diff(idx) > 1)[0] + 1
        blocks = np.split(idx, splits)
        for b in blocks:
            ax.axvspan(t[b[0]], t[b[-1]], color="0.9", alpha=0.6, lw=0)

ax.set_xlabel("Time [min]")
ax.set_ylabel("Occupants [count]")
ax.set_title("True occupants vs Final reference")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left")
plt.tight_layout()

if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "Z_true_vs_final.png"
    plt.savefig(p, dpi=180, bbox_inches="tight")
    print(f"[저장] {p}")

plt.show()

# ===================== Plot: True occupants vs Final reference (HMM+Auto) — x-axis = hours, ticks=5h =====================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

# 준비
t_min = res["time_min"].to_numpy(float)
t_h   = t_min / 60.0  # <-- 분 → 시간[h]

# True occupants
if "occ_true" in res.columns:
    y_true = res["occ_true"].to_numpy(float)
else:
    y_true = np.full(len(t_h), np.nan)
    print("[경고] 'occ_true' 열이 없어 True 라인은 비게 됩니다.")

# Final reference (HMM+Auto) — 없으면 n_HMM_tuned 대체
if "n_fused_final" in res.columns:
    y_final = res["n_fused_final"].to_numpy(float)
elif "n_HMM_tuned" in res.columns:
    y_final = res["n_HMM_tuned"].to_numpy(float)
else:
    y_final = np.full(len(t_h), np.nan)
    print("[경고] 'n_fused_final' 또는 'n_HMM_tuned' 열이 없습니다.")

# 유효구간 마스크(있으면 사용)
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones_like(t_h, dtype=bool)

plt.figure(figsize=(12.5, 5))
ax = plt.gca()

# True: 계단으로 표시(누락값은 자동 건너뜀)
if np.isfinite(y_true).any():
    ax.step(t_h, y_true, where="post", label="True occupants",
            linewidth=2.2, color="black", alpha=0.9, zorder=3)

# Final: 계단(정수) 또는 연속선 — 값이 정수면 step, 아니면 선
if np.isfinite(y_final).any():
    is_integer_like = np.nanmax(np.abs(y_final - np.round(y_final))) < 1e-6
    if is_integer_like:
        ax.step(t_h, y_final, where="post", label="Final (HMM+Auto)",
                linewidth=2.0, color="#1f77b4", zorder=2)
    else:
        ax.plot(t_h, y_final, label="Final (HMM+Auto)",
                linewidth=2.0, color="#1f77b4", zorder=2)

# (선택) 유효구간이 아닌 곳을 흐리게 배경 처리
if "valid" in res.columns:
    inv = ~valid
    if inv.any():
        idx = np.where(inv)[0]
        splits = np.where(np.diff(idx) > 1)[0] + 1
        blocks = np.split(idx, splits)
        for b in blocks:
            ax.axvspan(t_h[b[0]], t_h[b[-1]], color="0.9", alpha=0.6, lw=0)

ax.set_xlabel("Time [h]")  # <-- 시간 단위 라벨
ax.set_ylabel("Occupants [count]")
ax.set_title("True occupants vs Final reference")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper left")

# x축 5시간 간격 눈금 설정
ax.xaxis.set_major_locator(MultipleLocator(5))  # 5 h
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x)}h"))

plt.tight_layout()

if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "Z_true_vs_final_hours.png"
    plt.savefig(p, dpi=180, bbox_inches="tight")
    print(f"[저장] {p}")

plt.show()


# ---------- 0) 평가 시리즈 선택 (교체본: 시간축=시간[h], x틱=5h) ----------
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

# 연속 추정치: 사용자가 선택한 탐지 기준(n_ref_for_detection) > n_fused > EnKF_n_SG
if "n_ref_for_detection" in res.columns:
    est_cont = res["n_ref_for_detection"].to_numpy(float)
    cont_label = "Estimated (continuous, detection source)"
elif "n_fused" in res.columns:
    est_cont = res["n_fused"].to_numpy(float)
    cont_label = "Estimated (continuous, fused)"
else:
    est_cont = res["EnKF_n_SG"].to_numpy(float)
    cont_label = "Estimated (EnKF)"

true_occ  = res["occ_true"].to_numpy(float)

# 이산 추정치: 우선순위 hysteresis > 0.3-올림 > 즉시 생성
if "occ_hyst" in res.columns:
    est_disc = res["occ_hyst"].to_numpy(int)
    disc_label = "Estimated (discrete)"
elif "occ_round03" in res.columns:
    est_disc = res["occ_round03"].to_numpy(int)
    disc_label = "Estimated (discrete, 0.3-up)"
else:
    x = np.asarray(est_cont, float)
    xf = np.floor(x); frac = x - xf
    est_disc = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)
    disc_label = "Estimated (discrete, 0.3-up, on-the-fly)"

# 유효 구간(캘리브 제외 + 결측 제외)
valid_mask = np.ones(len(true_occ), dtype=bool)
if "valid" in res.columns:
    valid_mask &= res["valid"].to_numpy(bool)
m = valid_mask & np.isfinite(true_occ) & np.isfinite(est_cont)

# ---- 시간축을 '시간[h]'로 변환 ----
t_h   = res["time_min"][m].to_numpy(float) / 60.0   # <-- 분 → 시간
y_true = true_occ[m]
y_cont = est_cont[m]
y_disc = est_disc[m].astype(int)

# (예시) 플롯: 5시간 간격 눈금
plt.figure(figsize=(12,4.2))
plt.plot(t_h, y_cont, label=cont_label, lw=1.4, alpha=0.9)
plt.step(t_h, y_disc, where="post", label=disc_label, lw=1.6, alpha=0.9)
plt.step(t_h, y_true, where="post", label="True occupants", lw=2.0)

plt.xlabel("Time [h]")
plt.ylabel("Occupants [count]")
plt.title("Occupancy — True vs Estimated")
plt.grid(True, alpha=0.3)
plt.legend(loc="upper left")

# x축 5시간 간격 설정
ax = plt.gca()
ax.xaxis.set_major_locator(MultipleLocator(5))                     # 5 h
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{int(x)}h"))

plt.tight_layout()
plt.show()

# === Quick CM + metrics from discrete series (and ROC/AUC if a continuous score exists) ===
import numpy as np
import matplotlib
try:
    matplotlib.use("Qt5Agg")  # 필요시 TkAgg 등으로 변경
except Exception:
    pass
import matplotlib.pyplot as plt

# ── (1) 유틸 ───────────────────────────────────────────────────────────────────
def pick_first_col(df, names):
    for c in names:
        if c in df.columns:
            return c
    return None

def plot_confusion_matrix_contrast(cm, classes,
                                   title="Confusion Matrix",
                                   annotate_pct=True,
                                   use_log_norm=True,
                                   gamma=0.6,
                                   cmap_name="magma"):
    from matplotlib import colors
    cm = np.asarray(cm, dtype=float)
    total = cm.sum() if cm.sum() > 0 else 1.0
    vmin, vmax = cm.min(), cm.max()
    if use_log_norm and vmax > 0:
        eps = max(1e-6, vmax * 1e-6)
        norm = colors.LogNorm(vmin=max(eps, vmin if vmin > 0 else eps), vmax=vmax)
    else:
        norm = colors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(cm, norm=norm, cmap=cmap)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)

    # 값/퍼센트 주석 + 대비 자동 색상
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            R, G, B, _ = cmap(norm(v))
            lum = 0.2126*R + 0.7152*G + 0.0722*B
            col = "white" if lum < 0.45 else "black"
            txt = f"{int(v)}\n{100*v/total:.1f}%" if annotate_pct else f"{int(v)}"
            ax.text(j, i, txt, ha="center", va="center", color=col,
                    fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=270, labelpad=12)
    plt.tight_layout()
    return fig, ax

# ── (2) 열 선택(그림과 같은 이름/당신 코드의 이름 모두 대응) ───────────────
if 'res' not in globals():
    raise RuntimeError("res DataFrame이 필요합니다.")

TRUE_COL = pick_first_col(res, [
    "occ_true","True occupants","occ_schedule","true_occ","occ"
])
PRED_DISC_COL = pick_first_col(res, [
    # 그림의 'Estimated (discrete)'에 해당
    "occ_hyst","occ_disc","occ_pred_disc","Estimated (discrete)",
    "occ_hmm","occ_hmm_autotune"
])
SCORE_COL = pick_first_col(res, [
    # ROC/AUC용 연속 스코어(그림의 주황 'Estimated (EnKF)' 등)
    "n3_tv_cont","n2_cont","n_hat_enkf","n_enkf","EnKF_estimated",
    "score","n_MB_scaled"
])

if TRUE_COL is None or PRED_DISC_COL is None:
    raise RuntimeError("필수 열을 찾지 못했습니다. TRUE/Pred(Discrete) 열 이름을 확인하세요.")

y_true = np.asarray(res[TRUE_COL], float)
y_pred_disc = np.asarray(res[PRED_DISC_COL], float)

mask = np.isfinite(y_true) & np.isfinite(y_pred_disc)
if "valid" in res.columns:
    mask &= res["valid"].to_numpy(bool)

# 이진화(0/1). 필요하면 임계값 조정
y_true_bin = (y_true > 0.5).astype(int)
y_pred_bin = (y_pred_disc > 0.5).astype(int)

# ── (3) CM/지표 ───────────────────────────────────────────────────────────────
tn = int(np.sum((y_true_bin==0)&(y_pred_bin==0)&mask))
fp = int(np.sum((y_true_bin==0)&(y_pred_bin==1)&mask))
fn = int(np.sum((y_true_bin==1)&(y_pred_bin==0)&mask))
tp = int(np.sum((y_true_bin==1)&(y_pred_bin==1)&mask))
cm = np.array([[tn, fp],[fn, tp]], int)

acc = (tp+tn) / max(cm.sum(), 1)
prec = tp / (tp+fp) if (tp+fp)>0 else np.nan
rec  = tp / (tp+fn) if (tp+fn)>0 else np.nan   # sensitivity
spec = tn / (tn+fp) if (tn+fp)>0 else np.nan
f1   = 2*prec*rec/(prec+rec) if np.isfinite(prec) and np.isfinite(rec) and (prec+rec)>0 else np.nan
bal_acc = 0.5*(rec+spec) if np.isfinite(rec) and np.isfinite(spec) else np.nan

print(f"Confusion Matrix [[TN,FP],[FN,TP]] =\n{cm}")
print(f"Accuracy = {acc:.4f}")
print(f"Precision = {prec:.4f}")
print(f"Recall (TPR) = {rec:.4f}")
print(f"Specificity (TNR) = {spec:.4f}")
print(f"Balanced Acc = {bal_acc:.4f}")
print(f"F1-score = {f1:.4f}")

fig, ax = plot_confusion_matrix_contrast(
    cm, classes=["0","1"],
    title="Confusion Matrix — Discrete occupants"
)
fig.savefig("cm_discrete.png", dpi=160, bbox_inches="tight")
plt.show()

# ── (4) 연속 스코어가 있으면 ROC/AUC 계산/표시 ────────────────────────────────
if SCORE_COL is not None:
    score = np.asarray(res[SCORE_COL], float)
    m2 = mask & np.isfinite(score)
    if m2.sum() > 0:
        # 정규화(임계 스윕을 위한 범위 확보)
        s = score.copy()
        s = (s - np.nanmin(s[m2])) / (np.nanmax(s[m2]) - np.nanmin(s[m2]) + 1e-12)

        thr = np.unique(s[m2])
        thr = np.r_[np.inf, thr[::-1], -np.inf]  # 양끝 추가
        tpr, fpr = [], []
        yt = y_true_bin[m2]
        for t_ in thr:
            yp = (s[m2] >= t_).astype(int)
            TN = np.sum((yt==0)&(yp==0)); FP = np.sum((yt==0)&(yp==1))
            FN = np.sum((yt==1)&(yp==0)); TP = np.sum((yt==1)&(yp==1))
            tpr.append(TP/(TP+FN) if (TP+FN)>0 else 0.0)
            fpr.append(FP/(FP+TN) if (FP+TN)>0 else 0.0)
        order = np.argsort(fpr)
        auc = np.trapz(np.array(tpr)[order], x=np.array(fpr)[order])

        plt.figure(figsize=(5.4,4.6))
        plt.plot(fpr, tpr, lw=2, label=f"ROC (AUC={auc:.3f})")
        plt.plot([0,1],[0,1], "--", lw=1)
        plt.xlim(0,1); plt.ylim(0,1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC — using '{SCORE_COL}' as score")
        plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig("roc_auc.png", dpi=160, bbox_inches="tight")
        plt.show()
    else:
        print("[INFO] 연속 스코어가 유효하지 않아 ROC/AUC를 건너뜁니다.")
else:
    print("[INFO] 연속 스코어 열을 찾지 못해 ROC/AUC는 생략했습니다. (예: n3_tv_cont, n2_cont, n_hat_enkf 등)")


# ===================== Occupancy Model Evaluation (All-in-One, High-Contrast CM) =====================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

if "occ_true" not in res.columns:
    raise ValueError("res['occ_true']가 없습니다. 실제 재실자 수가 있어야 평가 가능합니다.")

# ---------- 0) 평가 시리즈 선택 ----------
# 연속 추정치: 사용자가 선택한 탐지 기준(n_ref_for_detection) > n_fused > EnKF_n_SG
if "n_ref_for_detection" in res.columns:
    est_cont = res["n_ref_for_detection"].to_numpy(float)
    cont_label = "Estimated (continuous, detection source)"
elif "n_fused" in res.columns:
    est_cont = res["n_fused"].to_numpy(float)
    cont_label = "Estimated (continuous, fused)"
else:
    est_cont = res["EnKF_n_SG"].to_numpy(float)
    cont_label = "Estimated (EnKF)"

true_occ  = res["occ_true"].to_numpy(float)

# 이산 추정치: 우선순위 hysteresis > 0.3-올림 > 즉시 생성
if "occ_hyst" in res.columns:
    est_disc = res["occ_hyst"].to_numpy(int)
    disc_label = "Estimated (discrete)"
elif "occ_round03" in res.columns:
    est_disc = res["occ_round03"].to_numpy(int)
    disc_label = "Estimated (discrete, 0.3-up)"
else:
    x = np.asarray(est_cont, float)
    xf = np.floor(x); frac = x - xf
    est_disc = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)
    disc_label = "Estimated (discrete, 0.3-up, on-the-fly)"

# 유효 구간(캘리브 제외 + 결측 제외)
valid_mask = np.ones(len(true_occ), bool)
if "valid" in res.columns:
    valid_mask &= res["valid"].to_numpy(bool)
m = valid_mask & np.isfinite(true_occ) & np.isfinite(est_cont)

t_idx   = res["time_min"][m].to_numpy(int)
y_true  = true_occ[m]
y_cont  = est_cont[m]
y_disc  = est_disc[m].astype(int)

# ---------- 1) 연속지표 ----------
def rmse(a,b): 
    d = a-b; return float(np.sqrt(np.nanmean(d*d)))
def mae(a,b):
    return float(np.nanmean(np.abs(a-b)))
def mape(a,b):
    mask = np.isfinite(a) & (a != 0)
    return float(np.nanmean(np.abs((a[mask]-b[mask]) / a[mask]))) if np.any(mask) else np.nan
def r2(a,b):
    ss_res = np.nansum((a-b)**2)
    ss_tot = np.nansum((a - np.nanmean(a))**2)
    return float(1 - ss_res/(ss_tot+1e-12))

RMSE = rmse(y_true, y_cont)
MAE  = mae(y_true, y_cont)
MAPE = mape(y_true, y_cont)
R2   = r2(y_true, y_cont)
BIAS = float(np.nanmean(y_cont - y_true))

print("\n[Continuous metrics]")
print(f"  RMSE = {RMSE:.3f}  |  MAE = {MAE:.3f}  |  MAPE = {MAPE:.3%}  |  R² = {R2:.3f}  |  Bias(est-true) = {BIAS:+.3f}")

# ---------- 2) 이산지표(혼동행렬) ----------
classes = np.arange(0, int(max(np.nanmax(y_true), np.nanmax(y_disc))) + 1)
C = len(classes); idx = {c:i for i,c in enumerate(classes)}
cm = np.zeros((C,C), dtype=int)
for t,p in zip(y_true.astype(int), y_disc):
    if t in idx and p in idx:
        cm[idx[t], idx[p]] += 1

acc_exact  = float(np.trace(cm) / np.sum(cm)) if np.sum(cm)>0 else np.nan
acc_within1 = float(np.sum(np.abs(y_disc - y_true)<=1) / len(y_true)) if len(y_true)>0 else np.nan

print("\n[Discrete metrics]")
print(f"  Accuracy (exact match)   = {acc_exact:.3%}")
print(f"  Accuracy (within ±1)     = {acc_within1:.3%}")

# ---------- 3) 고대비 혼동행렬 플로터 ----------
def plot_confusion_matrix_contrast(cm, classes,
                                   title="Confusion Matrix",
                                   annotate_pct=True,
                                   use_log_norm=True,
                                   gamma=0.6,
                                   cmap_name="magma"):
    """
    값 대비를 강화:
      - use_log_norm=True: LogNorm(저빈도 셀도 눈에 띄게)
      - False: PowerNorm(gamma<1)로 중간대비↑
    주석 텍스트는 셀 휘도에 따라 흑/백 자동 선택.
    """
    cm = np.asarray(cm, dtype=float)
    total = cm.sum() if cm.sum()>0 else 1.0

    vmin, vmax = cm.min(), cm.max()
    if use_log_norm and vmax > 0:
        eps = max(1e-6, vmax*1e-6)
        norm = colors.LogNorm(vmin=max(eps, vmin if vmin>0 else eps), vmax=vmax)
    else:
        norm = colors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)

    cmap = plt.get_cmap(cmap_name)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(cm, norm=norm, cmap=cmap)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)

    # 주석(값/퍼센트) + 글자색 자동 전환
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            rgba = cmap(norm(val)); R,G,B = rgba[:3]
            lum = 0.2126*R + 0.7152*G + 0.0722*B
            txt_color = "white" if lum < 0.45 else "black"
            if annotate_pct:
                pct = 100.0 * val / total
                text = f"{int(val)}\n{pct:.1f}%"
            else:
                text = f"{int(val)}"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=10, color=txt_color, fontweight="bold")

    # 격자 강조
    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=270, labelpad=12)
    plt.tight_layout()
    return fig, ax

# ---------- 4) 시각화 ----------
# (a) 시계열 비교
plt.figure(figsize=(13,5))
plt.step(t_idx, y_true, where="post", label="True occupants", linewidth=1.8)
plt.plot(t_idx, y_cont, label=cont_label, linewidth=2.0, alpha=0.9)
plt.step(t_idx, y_disc, where="post", label=disc_label, linewidth=1.4, alpha=0.9)
plt.title("Occupancy — True vs Estimated (continuous & discrete)")
plt.xlabel("Time [min]"); plt.ylabel("Occupants [count]")
plt.grid(True, alpha=0.3); plt.legend(loc="upper left", ncol=3)
plt.tight_layout()
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "L_occupancy_timeseries_true_vs_est.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# (b) 산점도(45°선) + 지표 주석
plt.figure(figsize=(6.2,6))
plt.scatter(y_true, y_cont, s=18, alpha=0.6, edgecolor="white", linewidth=0.4)
mn = float(min(np.nanmin(y_true), np.nanmin(y_cont)))
mx = float(max(np.nanmax(y_true), np.nanmax(y_cont)))
plt.plot([mn,mx],[mn,mx], linestyle="--", linewidth=1.2, color="k", alpha=0.7)
plt.xlabel("True occupants"); plt.ylabel("Estimated (continuous)")
plt.title("True vs Estimated (continuous)")
txt = (f"RMSE={RMSE:.2f}\nMAE={MAE:.2f}\nMAPE={MAPE:.1%}\nR²={R2:.3f}\nBias={BIAS:+.2f}")
plt.gca().text(0.98, 0.02, txt, transform=plt.gca().transAxes,
               ha="right", va="bottom",
               bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.9, lw=0.8))
plt.grid(True, alpha=0.3)
plt.tight_layout()
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "M_scatter_true_vs_est_continuous.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# (c) 잔차 히스토그램 & Bland–Altman
resid = y_cont - y_true
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.hist(resid, bins=20, alpha=0.9)
plt.axvline(np.nanmean(resid), color="k", linestyle="--", label=f"Bias={np.nanmean(resid):+.2f}")
plt.title("Residuals (continuous)"); plt.xlabel("est - true"); plt.ylabel("count"); plt.legend(); plt.grid(True, alpha=0.3)

plt.subplot(1,2,2)
avg = 0.5*(y_cont + y_true)
plt.scatter(avg, resid, s=16, alpha=0.6, edgecolor="white", linewidth=0.4)
mu, sd = np.nanmean(resid), np.nanstd(resid)
plt.axhline(mu, color="k", linestyle="--", label=f"mean={mu:+.2f}")
plt.axhline(mu+1.96*sd, color="r", linestyle=":"); plt.axhline(mu-1.96*sd, color="r", linestyle=":")
plt.title("Bland–Altman (continuous)"); plt.xlabel("mean((est,true))"); plt.ylabel("est - true")
plt.grid(True, alpha=0.3); plt.legend()
plt.tight_layout()
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "N_residuals_bland_altman.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# (d) 고대비 혼동행렬
fig, ax = plot_confusion_matrix_contrast(
    cm=cm,
    classes=list(classes),
    title="Confusion Matrix — Discrete occupants (High Contrast)",
    annotate_pct=True,
    use_log_norm=True,    # 값 스케일 차이가 크면 True 권장
    gamma=0.6,            # use_log_norm=False일 때 대비 강화
    cmap_name="magma"     # 'magma'/'plasma'/'viridis' 중 선호대로
)
ax.text(1.02, 0.02,
        f"Acc(exact) = {acc_exact:.2%}\nAcc(±1) = {acc_within1:.2%}",
        transform=ax.transAxes, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.90, lw=0.8))
plt.tight_layout()
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "O_confusion_matrix_discrete_occupants_high_contrast.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()
# ===================== End of Block =====================

# ===================== High-contrast Confusion Matrix (no-overlap layout) =====================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

def plot_confusion_matrix_contrast_noclap(
    cm, classes, *,
    title="Confusion Matrix",
    annotate_pct=True,
    use_log_norm=True,
    gamma=0.6,
    cmap_name="magma",
    rotate_xticks=45,
    metrics_text=None  # dict 예: {"Acc(exact)":0.92, "Acc(±1)":0.97}
):
    """
    겹침 없는 혼동행렬 플로터:
      - 상단 좌측: 혼동행렬
      - 상단 우측: 컬러바 전용 축
      - 하단 좌측: 메트릭 텍스트 전용 축(축/눈금 없음)
    """
    cm = np.asarray(cm, dtype=float)
    total = cm.sum() if cm.sum() > 0 else 1.0

    # 정규화 스케일
    vmin, vmax = cm.min(), cm.max()
    if use_log_norm and vmax > 0:
        eps = max(1e-6, vmax*1e-6)
        norm = colors.LogNorm(vmin=max(eps, vmin if vmin>0 else eps), vmax=vmax)
    else:
        norm = colors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)

    cmap = plt.get_cmap(cmap_name)

    # 레이아웃: [행2 x 열2] (좌 메인, 우 컬러바 / 하단 좌 메트릭, 우 빈칸)
    fig = plt.figure(figsize=(8.2, 6.6), constrained_layout=True)
    gs  = fig.add_gridspec(
        nrows=2, ncols=2,
        width_ratios=[1.0, 0.055], height_ratios=[1.0, 0.25],
        wspace=0.12, hspace=0.18
    )

    ax   = fig.add_subplot(gs[0, 0])  # confusion matrix
    cax  = fig.add_subplot(gs[0, 1])  # colorbar
    axtx = fig.add_subplot(gs[1, 0])  # metrics text
    axtx.axis("off")                  # 텍스트만 표시

    # 행렬 이미지
    im = ax.imshow(cm, norm=norm, cmap=cmap)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Predicted", fontsize=11, labelpad=6)
    ax.set_ylabel("True", fontsize=11, labelpad=6)

    # 클래스 틱
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    if rotate_xticks:
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(rotate_xticks)
            lbl.set_horizontalalignment("right")
    ax.tick_params(axis='x', which='major', pad=6)

    # 셀 주석(값/%) + 흑/백 자동 전환
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            rgba = cmap(norm(val)); R, G, B = rgba[:3]
            lum  = 0.2126*R + 0.7152*G + 0.0722*B
            txt_color = "white" if lum < 0.45 else "black"
            if annotate_pct:
                pct  = 100.0 * val / total
                text = f"{int(val)}\n{pct:.1f}%"
            else:
                text = f"{int(val)}"
            ax.text(j, i, text, ha="center", va="center",
                    fontsize=10, color=txt_color, fontweight="bold", clip_on=True)

    # 셀 경계 강조(마이너 그리드)
    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)

    # 컬러바(전용 축)
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.set_ylabel("Count", rotation=270, labelpad=12)

    # 하단 메트릭 텍스트(겹침 방지용 전용 영역)
    if isinstance(metrics_text, dict) and metrics_text:
        lines = [f"{k}: {v:.2%}" if isinstance(v, (float, np.floating)) and (0 <= v <= 1)
                 else f"{k}: {v}" for k, v in metrics_text.items()]
        axtx.text(0.0, 0.95, "\n".join(lines), transform=axtx.transAxes,
                  ha="left", va="top",
                  fontsize=10,
                  bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, lw=0.8))

    return fig, ax

# ===================== 사용 예시 =====================
# cm, classes, acc_exact, acc_within1 는 앞선 평가 코드에서 계산된 값 사용
# 예: classes = list(range(cm.shape[0]))
metrics_box = {
    "Accuracy (exact match)": acc_exact,
    "Accuracy (within ±1)": acc_within1
}
fig, ax = plot_confusion_matrix_contrast_noclap(
    cm=cm,
    classes=list(classes),
    title="Confusion Matrix — Discrete occupants",
    annotate_pct=True,
    use_log_norm=True,
    gamma=0.6,
    cmap_name="magma",
    rotate_xticks=45,
    metrics_text=metrics_box
)

# 저장 옵션
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "O_confusion_matrix_discrete_occupants_no_overlap.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()
# ===================== End =====================


# ===================== Final Plots: True vs Pred (HMM+AutoTune) & Robust Confusion Matrix =====================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

# ---------- 0) 유틸: 라벨만 있을 때 HMM 이산 재실 곡선 생성 ----------
def _build_occ_from_labels(res, label_col, cont_src_col):
    labs = res[label_col].astype(str).to_numpy()
    if cont_src_col in res.columns:
        x = res[cont_src_col].to_numpy(float)
    else:
        src = "n_tv" if "n_tv" in res.columns else ("n_ref_for_detection" if "n_ref_for_detection" in res.columns
                                                    else ("n_fused" if "n_fused" in res.columns else "EnKF_n_SG"))
        x = res[src].to_numpy(float)
    # 0.3 이상 올림 규칙과 동일 효과: floor(x) + (frac>=0.3)
    xf = np.floor(x); frac = x - xf
    base = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)

    # 라벨을 ±1 스텝으로 변환 후 누적 (고립 1샘플 스파이크 제거)
    delta = np.zeros_like(base)
    u = np.char.upper(labs)
    delta[u == "UP"] = +1
    delta[u == "DOWN"] = -1
    for t in range(1, len(delta)-1):
        if delta[t] != 0 and delta[t-1] == 0 and delta[t+1] == 0:
            delta[t] = 0
    occ = base.copy()
    for t in range(1, len(occ)):
        step = delta[t]
        occ[t] = max(0, occ[t-1] + step) if step != 0 else occ[t]
    return occ.astype(int)

# ---------- 1) 예측열 선택: HMM+AutoTune > HMM > (라벨로 생성) > hysteresis > 0.3-올림 ----------
pred_col = None
if "occ_hmm_autotune" in res.columns:
    pred_col = "occ_hmm_autotune"
elif "occ_hmm" in res.columns:
    pred_col = "occ_hmm"
else:
    label_candidates = [c for c in res.columns
                        if c.lower() in ("hmm_label_final", "hmm_label", "label_hmm_final")]
    if label_candidates:
        lab_col = label_candidates[0]
        cont_src_col = ("n_tv" if "n_tv" in res.columns else
                        ("n_ref_for_detection" if "n_ref_for_detection" in res.columns else
                         ("n_fused" if "n_fused" in res.columns else "EnKF_n_SG")))
        res["occ_hmm_autotune"] = _build_occ_from_labels(res, lab_col, cont_src_col)
        pred_col = "occ_hmm_autotune"
    elif "occ_hyst" in res.columns:
        pred_col = "occ_hyst"
    elif "occ_round03" in res.columns:
        pred_col = "occ_round03"
    else:
        # 연속치에서 즉시 0.3-올림 생성
        cont_src_col = ("n_ref_for_detection" if "n_ref_for_detection" in res.columns else
                        ("n_fused" if "n_fused" in res.columns else "EnKF_n_SG"))
        x = res[cont_src_col].to_numpy(float)
        xf = np.floor(x); frac = x - xf
        res["occ_round03"] = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)
        pred_col = "occ_round03"

print(f"[Predicted reference] Using column: {pred_col}  (HMM+Auto-Tune 우선)")

# ---------- 2) 유효 구간 마스크 & 데이터 추출 ----------
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones(len(res), bool)
mask  = valid & np.isfinite(res["occ_true"]) & np.isfinite(res[pred_col])
t     = (res["time_min"][mask].to_numpy() if "time_min" in res.columns else np.arange(mask.sum()))
y_true = res["occ_true"][mask].to_numpy(int)
y_pred = res[pred_col][mask].to_numpy(int)

# (선택) 값 클리핑: 음수/비현실적 큰 값 방지
CLIP_MIN, CLIP_MAX = 0, None  # MAX 좌석수 알면 정수로 넣기 (예: 40)
if CLIP_MIN is not None:
    y_true = np.maximum(y_true, CLIP_MIN)
    y_pred = np.maximum(y_pred, CLIP_MIN)
if CLIP_MAX is not None:
    y_true = np.minimum(y_true, CLIP_MAX)
    y_pred = np.minimum(y_pred, CLIP_MAX)

# ---------- 3) 견고한 혼동행렬(참/예측 라벨의 합집합 축 사용) ----------
y_true = np.asarray(y_true, dtype=int)
y_pred = np.asarray(y_pred, dtype=int)

classes = np.array(sorted(set(y_true.tolist()) | set(y_pred.tolist())), dtype=int)  # 합집합 축
idx = {c: i for i, c in enumerate(classes)}
cm = np.zeros((len(classes), len(classes)), dtype=int)
for yt, yp in zip(y_true, y_pred):
    if (yt in idx) and (yp in idx):
        cm[idx[yt], idx[yp]] += 1

acc_exact   = float(np.trace(cm) / cm.sum()) if cm.sum() > 0 else np.nan
acc_within1 = float(np.mean(np.abs(y_true - y_pred) <= 1)) if len(y_true) > 0 else np.nan
print(f"[Discrete metrics] Acc(exact)={acc_exact:.3%} | Acc(±1)={acc_within1:.3%}")
print(f"[Classes used] {classes.tolist()} (min={classes.min()}, max={classes.max()})")

# ---------- 4) 혼동행렬 플로터(고대비, 겹침 방지 레이아웃) ----------
def plot_confusion_matrix_contrast_noclap(
    cm, classes, *, title="Confusion Matrix — Final (HMM+Auto-Tune)",
    annotate_pct=True, use_log_norm=True, gamma=0.6, cmap_name="magma",
    rotate_xticks=45, metrics_text=None
):
    fig = plt.figure(figsize=(8.2, 6.6), constrained_layout=True)
    gs  = fig.add_gridspec(nrows=2, ncols=2,
                           width_ratios=[1.0, 0.055],
                           height_ratios=[1.0, 0.25],
                           wspace=0.12, hspace=0.18)
    ax   = fig.add_subplot(gs[0, 0])   # CM
    cax  = fig.add_subplot(gs[0, 1])   # Colorbar
    axtx = fig.add_subplot(gs[1, 0])   # Metrics text
    axtx.axis("off")

    vmin, vmax = cm.min(), cm.max()
    if use_log_norm and vmax > 0:
        eps = max(1e-6, vmax*1e-6)
        norm = colors.LogNorm(vmin=max(eps, vmin if vmin>0 else eps), vmax=vmax)
    else:
        norm = colors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)

    im = ax.imshow(cm, norm=norm, cmap=cmap)
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Predicted (HMM+Auto-Tune)", fontsize=11, labelpad=6)
    ax.set_ylabel("True", fontsize=11, labelpad=6)

    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    if rotate_xticks:
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(rotate_xticks)
            lbl.set_horizontalalignment("right")
    ax.tick_params(axis='x', which='major', pad=6)

    total = cm.sum() if cm.sum() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            R, G, B, _ = cmap(norm(val))
            lum = 0.2126*R + 0.7152*G + 0.0722*B
            col = "white" if lum < 0.45 else "black"
            txt = f"{int(val)}\n{(100*val/total):.1f}%" if annotate_pct else f"{int(val)}"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=10, color=col, fontweight="bold")

    # minor grid
    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)

    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.set_ylabel("Count", rotation=270, labelpad=12)

    if isinstance(metrics_text, dict) and metrics_text:
        lines = [f"{k}: {v:.2%}" if isinstance(v, (float, np.floating)) and 0 <= v <= 1 else f"{k}: {v}"
                 for k, v in metrics_text.items()]
        axtx.text(0.0, 0.95, "\n".join(lines), transform=axtx.transAxes,
                  ha="left", va="top",
                  fontsize=10,
                  bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, lw=0.8))
    return fig, ax

# ---------- 5) 시계열 플롯 ----------
plt.figure(figsize=(12.5, 4.6))
plt.step(t, y_true, where="post", label="True occupants", lw=1.8)
plt.step(t, y_pred, where="post", label=f"Pred (final: {pred_col})", lw=1.8, alpha=0.9)
plt.title("Occupancy — True vs Predicted (Final: HMM+Auto-Tune)")
plt.xlabel("Time [min]"); plt.ylabel("Occupants [count]")
plt.grid(True, alpha=0.3); plt.legend(loc="upper left")
plt.tight_layout()
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "AA_timeseries_true_vs_pred_final.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ---------- 6) 혼동행렬 플롯 ----------
metrics_box = {"Acc(exact)": acc_exact, "Acc(±1)": acc_within1, "Pred source": pred_col}
fig, ax = plot_confusion_matrix_contrast_noclap(
    cm=cm, classes=list(classes),
    title="Confusion Matrix — Discrete Occupants (Final: HMM+Auto-Tune)",
    annotate_pct=True, use_log_norm=True, gamma=0.6, cmap_name="magma",
    rotate_xticks=45, metrics_text=metrics_box
)
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = FILE_PATH.parent / "AB_confusion_matrix_final_hmm_autotune.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()



# ===================== End =====================

# ===== Fix: define ytrue & m_valid, then align mass-balance series by best lag =====
import numpy as np

# 0) 참값/마스크 준비 (res DataFrame 가정)
if "valid" in res.columns:
    valid = res["valid"].to_numpy(bool)
else:
    valid = np.ones(len(res), dtype=bool)

ytrue = res["occ_true"].to_numpy(int)   # <-- 정의
m_valid = valid & np.isfinite(ytrue)    # <-- 정의

# 1) 유틸: R², 시프트, 최적 랙 탐색
def r2_score(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 2: return np.nan
    yt, yp = y_true[m].astype(float), y_pred[m].astype(float)
    ss_res = np.sum((yt - yp)**2); ss_tot = np.sum((yt - yt.mean())**2)
    return np.nan if ss_tot == 0 else 1.0 - ss_res/ss_tot

def shift_left_right(a, L):
    a = np.asarray(a)
    if L > 0:
        return np.r_[a[L:], np.repeat(a[-1], L)]
    elif L < 0:
        L2 = -L
        return np.r_[np.repeat(a[0], L2), a[:-L2]]
    else:
        return a

def best_lag_by_r2(y_true, y_pred, max_lag=5):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[m].astype(float), y_pred[m].astype(float)
    ss_tot = np.sum((yt - yt.mean())**2)
    bestL, bestR2 = 0, -np.inf
    for L in range(-max_lag, max_lag+1):
        yp_shift = shift_left_right(yp, L)
        r2 = (1 - np.sum((yt - yp_shift)**2)/ss_tot) if ss_tot>0 else np.nan
        if np.isfinite(r2) and r2 > bestR2:
            bestR2, bestL = r2, L
    return bestL, bestR2

# 2) n_mass 가정(이미 앞에서 만든 연속 ‘질량균형’ 추정)
#    없다면 적절한 열로부터 만듭니다.
if 'n_mass' not in globals():
    if "n_mass" in res.columns:
        n_mass = res["n_mass"].to_numpy(float)
    else:
        # fallback: Sdot/beta 또는 EnKF
        if "Sdot_fused" in res.columns and "beta_est" in res.columns:
            s = res["Sdot_fused"].to_numpy(float)
            b = res["beta_est"].to_numpy(float)
            n_mass = np.where(b>0, s/b, np.nan)
        else:
            n_mass = res.get("EnKF_n_SG", res.iloc[:,0]).to_numpy(float)

# 3) 최적 랙 탐색 및 정렬
yt = ytrue[m_valid]
yp = n_mass[m_valid]
optL, optR2 = best_lag_by_r2(yt, yp, max_lag=5)
print(f"[Mass-balance] best Lag = {optL:+d} min, R²={optR2:.3f}")

n_mass_aligned = shift_left_right(n_mass, optL)

# 4) (선택) 동일 히스테리시스 규칙으로 이산화 후 정확도 계산
def hysteresis_discretize(x, up=0.30, down=0.20, min_dur=2):
    x = np.asarray(x, float)
    occ, state = np.zeros_like(x, int), 0
    for t in range(len(x)):
        if state==0 and x[t]>=up: state=1
        elif state==1 and x[t]<=down: state=0
        occ[t]=state
    if min_dur>=2:
        for t in range(1,len(occ)-1):
            if occ[t]!=occ[t-1] and occ[t]!=occ[t+1]: occ[t]=occ[t-1]
    return occ

occ_mass_disc_aligned = hysteresis_discretize(n_mass_aligned, up=0.30, down=0.20, min_dur=2)
ACC_mass_aligned = np.mean(ytrue[m_valid].astype(int) == occ_mass_disc_aligned[m_valid].astype(int))

print(f"[Mass-balance Aligned] R²={r2_score(ytrue[m_valid], n_mass_aligned[m_valid]):.3f}, "
      f"ACC={ACC_mass_aligned:.1%}")
# ===== End patch =====



# ===================== R² & Accuracy for 4 Methods vs True (with robust fallbacks) =====================
import numpy as np
import matplotlib.pyplot as plt

# ---------- 0) 유틸: 안전한 열 찾기 ----------
def _first_col(res, candidates):
    for c in candidates:
        if c in res.columns:
            return c
    return None

# ---------- 1) HMM 라벨 → 이산 재실 곡선 생성(필요 시) ----------
def _occ_from_hmm_labels(res, label_col, cont_src_col="n_tv"):
    labs = res[label_col].astype(str).to_numpy()
    # 연속 소스
    src = cont_src_col if cont_src_col in res.columns else (
          "n_ref_for_detection" if "n_ref_for_detection" in res.columns else (
          "n_fused" if "n_fused" in res.columns else "EnKF_n_SG"))
    x = res[src].to_numpy(float)
    # 0.3-올림 정수화(베이스)
    xf = np.floor(x); frac = x - xf
    base = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)

    # HMM 라벨을 ±1 step으로 변환 후 누적(고립 스파이크 제거)
    delta = np.zeros_like(base)
    u = np.char.upper(labs)
    delta[u == "UP"] = +1
    delta[u == "DOWN"] = -1
    for t in range(1, len(delta)-1):
        if delta[t] != 0 and delta[t-1] == 0 and delta[t+1] == 0:
            delta[t] = 0
    occ = base.copy()
    for t in range(1, len(occ)):
        step = delta[t]
        occ[t] = max(0, occ[t-1] + step) if step != 0 else occ[t]
    return occ.astype(int)

# ---------- 2) 참값/마스크 ----------
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones(len(res), bool)
y_true_full = res["occ_true"].to_numpy(int)

# ---------- 3) 각 방법의 예측 시리즈 만들기 ----------
methods = {}

# (1) 질량균형 기반(연속)
# 선호: n_mass / n_mb / n_sw / n_massbalance → (없으면) Sdot / beta_est로 계산
mass_col = _first_col(res, ["n_mass","n_mb","n_sw","n_massbalance"])
if mass_col is None:
    sdot_col = _first_col(res, ["Sdot_fused","Sdot","Sdot_raw","Sdot_fused[ppm/s]"])
    beta_col = _first_col(res, ["beta_est","beta","beta_k"])
    if sdot_col is not None and beta_col is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
            n_mass_calc = np.where(res[beta_col].to_numpy(float) > 0,
                                   res[sdot_col].to_numpy(float) / res[beta_col].to_numpy(float),
                                   np.nan)
        n_mass_calc = np.clip(n_mass_calc, 0, None)
        methods["MassBalance(cont)"] = n_mass_calc
    else:
        # 최후 보루: n_ref_for_detection이 질량기반이라면 사용, 아니면 EnKF라도 사용
        fallback_col = _first_col(res, ["n_ref_for_detection","n_fused","EnKF_n_SG"])
        methods["MassBalance(cont)"] = res[fallback_col].to_numpy(float)
else:
    methods["MassBalance(cont)"] = res[mass_col].to_numpy(float)

# (2) EnKF 기반(연속)
enkf_col = _first_col(res, ["EnKF_n_SG","n_enkf"])
if enkf_col is None:
    enkf_col = _first_col(res, ["n_ref_for_detection","n_fused"])
methods["EnKF(cont)"] = res[enkf_col].to_numpy(float)

# (3) Hysteresis 기반(이산)
hyst_col = _first_col(res, ["occ_hyst","occ_round03"])
if hyst_col is None:
    # 연속치에서 0.3-올림으로 즉시 생성
    src = _first_col(res, ["n_tv","n_ref_for_detection","n_fused","EnKF_n_SG"])
    x = res[src].to_numpy(float)
    xf = np.floor(x); frac = x - xf
    occ_round = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)
    methods["Hysteresis(disc)"] = occ_round
else:
    methods["Hysteresis(disc)"] = res[hyst_col].to_numpy(int)

# (4) HMM+Auto-Tune(이산)
hmm_col = _first_col(res, ["occ_hmm_autotune","occ_hmm"])
if hmm_col is None:
    lab_col = _first_col(res, ["hmm_label_final","hmm_label","label_hmm_final"])
    if lab_col is not None:
        methods["HMM+AutoTune(disc)"] = _occ_from_hmm_labels(res, lab_col)
    else:
        # 최후 보루: hysteresis 사용
        methods["HMM+AutoTune(disc)"] = methods["Hysteresis(disc)"].astype(int)
else:
    methods["HMM+AutoTune(disc)"] = res[hmm_col].to_numpy(int)

# ---------- 4) 메트릭 계산: R²(연속), Accuracy(이산) ----------
def r2_score(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred)
    if m.sum() < 2:
        return np.nan
    yt, yp = y_true[m].astype(float), y_pred[m].astype(float)
    ss_res = np.sum((yt - yp)**2)
    ss_tot = np.sum((yt - yt.mean())**2)
    return np.nan if ss_tot == 0 else 1.0 - ss_res/ss_tot

def accuracy_exact(y_true, y_pred_disc):
    m = np.isfinite(y_true) & np.isfinite(y_pred_disc)
    if m.sum() == 0:
        return np.nan
    return float(np.mean(y_true[m].astype(int) == y_pred_disc[m].astype(int)))

results_R2 = {}
results_ACC = {}

# 연속/이산 모두 R² 산출(이산도 수치이므로 계산 가능),
# Accuracy는 연속 방법은 0.3-올림으로 이산화해서 계산
for name, yhat in methods.items():
    y_true = y_true_full.copy()
    # 유효구간만 사용
    m = valid & np.isfinite(y_true) & np.isfinite(yhat)
    yt = y_true[m]
    yp = yhat[m]

    # R²
    results_R2[name] = r2_score(yt, yp)

    # Accuracy: 연속이면 0.3-올림 정수화, 이산은 그대로
    if "cont" in name:
        xf = np.floor(yp); frac = yp - xf
        yp_disc = np.maximum(xf + (frac >= 0.3).astype(int), 0).astype(int)
    else:
        yp_disc = yp.astype(int)
    results_ACC[name] = accuracy_exact(yt, yp_disc)

print("[R²]:", {k: f"{v:.3f}" if np.isfinite(v) else "nan" for k, v in results_R2.items()})
print("[ACC]:", {k: f"{v:.3%}" if np.isfinite(v) else "nan" for k, v in results_ACC.items()})

# ---------- 5) 막대 플롯(R², Accuracy) ----------
labels = list(methods.keys())
r2_vals = [results_R2.get(k, np.nan) for k in labels]
acc_vals = [results_ACC.get(k, np.nan) for k in labels]

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

# (a) R²
axs[0].bar(range(len(labels)), r2_vals)
axs[0].set_xticks(range(len(labels)))
axs[0].set_xticklabels(labels, rotation=20, ha='right')
axs[0].set_ylim(0, 1.0)
axs[0].set_title("R² vs True Occupants")
axs[0].set_ylabel("R²")
for i, v in enumerate(r2_vals):
    if np.isfinite(v):
        axs[0].text(i, v + 0.02, f"{v:.2f}", ha='center', va='bottom')

# (b) Accuracy
axs[1].bar(range(len(labels)), acc_vals)
axs[1].set_xticks(range(len(labels)))
axs[1].set_xticklabels(labels, rotation=20, ha='right')
axs[1].set_ylim(0, 1.0)
axs[1].set_title("Accuracy (Exact Match)")
axs[1].set_ylabel("Accuracy")
for i, v in enumerate(acc_vals):
    if np.isfinite(v):
        axs[1].text(i, v + 0.02, f"{v:.0%}", ha='center', va='bottom')

plt.show()
# ===================== End =====================


yt, yp = yt.astype(float), yp.astype(float)
ssr = np.sum((yt - yp)**2); sst = np.sum((yt - yt.mean())**2)
print("mean(true)=", yt.mean(), "var(true)=", yt.var(), "SSR/SST=", ssr/sst if sst>0 else np.inf)

# 정렬 보정(지연 L을 가정해 앞/뒤로 시프트 테스트)
def shift(a,L): 
    return np.r_[a[L:], np.repeat(a[-1], L)] if L>0 else (np.r_[np.repeat(a[0], -L), a[:L]] if L<0 else a)
for L in range(-3,4):
    r2 = 1 - np.sum((yt - shift(yp,L))**2)/sst if sst>0 else np.nan
    print(f"Lag {L:+d}: R2={r2:.3f}")


# ===================== CO₂ vs Time (indoor sensors, fused, outdoor) =====================
import numpy as np
import matplotlib.pyplot as plt

def _first_col(df, names):
    for n in names:
        if n in df.columns: return n
    return None

# 1) 시간축 (분 → 시간[h])
if "time_min" in res.columns:
    t_h = res["time_min"].to_numpy(float) / 60.0
else:
    t_h = np.arange(len(res), dtype=float) / 60.0

# 2) 열 이름 자동 탐색
fused_col = _first_col(res, ["Cin_fused","C_in_fused","C_fused","C_in"])
cout_col  = _first_col(res, ["C_out","Cout","C_outdoor","C_out(fixed)","C_outdoor(ppm)"])

# 실내 개별 센서 후보(패턴 매칭)
indoor_cols = [c for c in res.columns
               if (("C_in" in c) or ("Cin" in c))
               and ("out" not in c.lower())
               and (c != fused_col)]

# 숫자형만 필터
def _is_numeric(col):
    try:
        np.asarray(res[col].to_numpy(dtype=float))
        return True
    except Exception:
        return False
indoor_cols = [c for c in indoor_cols if _is_numeric(c)]

# 3) 플롯
plt.figure(figsize=(12, 4.6))

# (a) 실내 개별 센서
for c in sorted(indoor_cols):
    plt.plot(t_h, res[c].to_numpy(float), lw=1.0, alpha=0.55, label=c)

# (b) 실내 융합치(있으면 굵게)
if fused_col is not None:
    y_f = res[fused_col].to_numpy(float)
    plt.plot(t_h, y_f, lw=2.2, label=f"{fused_col} (fused)")

    # 5분 이동평균(1분 샘플 가정) 참고선
    try:
        y_ma5 = res[fused_col].rolling(window=5, center=True, min_periods=1).mean().to_numpy(float)
        plt.plot(t_h, y_ma5, lw=1.8, linestyle="--", alpha=0.8, label=f"{fused_col} (5-min avg)")
    except Exception:
        pass

# (c) 실외 CO₂
if cout_col is not None:
    plt.plot(t_h, res[cout_col].to_numpy(float), lw=1.6, linestyle="--", color="k", alpha=0.7, label=cout_col)

plt.title("CO₂ concentration over time")
plt.xlabel("Time [h]")
plt.ylabel("CO₂ [ppm]")
plt.grid(True, alpha=0.3)
plt.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
plt.tight_layout()
plt.show()



# ================== Baseline Strategies 2 & 3 — Confusion Matrices ONLY ==================

# ---------- 작은 유틸 ----------
def beta_from(Gpp_Lmin, V_m3):
    """[L/min/person] → [ppm/s/person] in volume V_m3"""
    return (Gpp_Lmin*1e-3/60.0)/V_m3 * 1e6

def pick_first_col(df, names):
    for c in names:
        if c in df.columns: return c
    return None

# ---------- Hysteresis (호환 래퍼 포함) ----------
def _hysteresis_stepwise(x, *, up_thr=0.70, down_thr=0.30, dwell=5, max_jump=1, clip_min=0, clip_max=None):
    """
    정수 단계 히스테리시스:
      - up:   xt - k >= up_thr  -> k ← k+1 (dwell 샘플 연속 충족 시)
      - down: k - xt >= down_thr-> k ← k-1 (dwell 샘플 연속 충족 시)
    """
    x = np.asarray(x, float)
    n = len(x)
    y = np.zeros(n, dtype=int)
    if clip_max is None:
        clip_max = int(np.nanmax(x) + 3) if np.isfinite(np.nanmax(x)) else 10

    x0 = x[0] if np.isfinite(x[0]) else 0.0
    k = int(max(clip_min, min(int(np.floor(x0 + 1e-12)), clip_max)))
    y[0] = k

    upw = dnw = 0
    for t in range(1, n):
        xt = x[t]
        if not np.isfinite(xt):
            y[t] = y[t-1]; continue
        k = y[t-1]

        want_up   = (xt - k) >= up_thr
        want_down = (k - xt) >= down_thr

        upw = upw + 1 if want_up else 0
        dnw = dnw + 1 if want_down else 0

        k_new = k
        if upw >= dwell:
            k_new = k + 1 if max_jump is None else k + np.clip(1, 1, max_jump)
            upw = dnw = 0
        elif dnw >= dwell:
            k_new = k - 1 if max_jump is None else k - np.clip(1, 1, max_jump)
            upw = dnw = 0

        y[t] = int(np.clip(k_new, clip_min, clip_max))
    return y

def hysteresis_discretize(x, *args, **kwargs):
    """
    호환 래퍼:
      - 새 방식: up_thr=..., down_thr=..., dwell=..., max_jump=...
      - 구 방식: up=..., down=... (그대로 임계로 해석)
    """
    # 새 파라미터 이름
    up_thr   = kwargs.pop("up_thr", None)
    down_thr = kwargs.pop("down_thr", None)
    # 구 파라미터 이름도 받아줌
    if up_thr is None and "up" in kwargs:
        up_thr = kwargs.pop("up")
    if down_thr is None and "down" in kwargs:
        down_thr = kwargs.pop("down")
    # 기본값
    if up_thr   is None: up_thr   = 0.40
    if down_thr is None: down_thr = 0.40

    dwell    = kwargs.pop("dwell", 1)
    max_jump = kwargs.pop("max_jump", 1)
    clip_min = kwargs.pop("clip_min", 0)
    clip_max = kwargs.pop("clip_max", None)
    # 남은 kwargs 무시 (호환 목적)
    return _hysteresis_stepwise(x, up_thr=up_thr, down_thr=down_thr, dwell=dwell,
                                max_jump=max_jump, clip_min=clip_min, clip_max=clip_max)

# ---------- TV(Condat) & Fixed-lag TV ----------
def tv1d_denoise(y, lam):
    """Condat's fast 1D TV denoise (ROF)."""
    y = np.asarray(y, dtype=float); n = len(y)
    if n == 0: return y
    x = np.zeros(n); k = k0 = 0
    vmin = y[0] - lam; vmax = y[0] + lam
    umin = lam; umax = -lam
    for i in range(1, n):
        val = y[i]
        umin += val - vmin; umax += val - vmax
        if umin < -lam:
            while k <= i-1: x[k] = vmin; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        elif umax > lam:
            while k <= i-1: x[k] = vmax; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        else:
            if umin >= lam:
                vmin += (umin - lam) / (i - k0 + 1); umin = lam
            if umax <= -lam:
                vmax += (umax + lam) / (i - k0 + 1); umax = -lam
    vbar = 0.5*(vmin + vmax)
    while k <= n-1: x[k] = vbar; k += 1
    return x

def tv_fixed_lag(y, lam=0.6, L=2):
    """윈도 [t-L, t+L]에 TV 적용 후 중앙 샘플만 채택 → 지연=L(분)."""
    y = np.asarray(y, float); n = len(y)
    if n == 0: return y
    out = np.full(n, np.nan)
    for t in range(n):
        s = max(0, t-L); e = min(n, t+L+1)
        den = tv1d_denoise(y[s:e], lam=lam)
        out[t] = den[min(L, len(den)-1)]
    return out

# ---------- Confusion Matrix 플로터 ----------
def confusion_and_plot(y_true, y_pred_disc, title, save_path=None):
    y_true = np.asarray(y_true, int)
    y_pred = np.asarray(y_pred_disc, int)
    classes = np.array(sorted(set(y_true.tolist()) | set(y_pred.tolist())), int)
    idx = {c:i for i,c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y_true, y_pred):
        if (t in idx) and (p in idx):
            cm[idx[t], idx[p]] += 1
    acc_exact = float(np.trace(cm) / cm.sum()) if cm.sum() > 0 else np.nan

    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    vmin, vmax = cm.min(), (cm.max() if cm.max() > 0 else 1)
    norm = colors.PowerNorm(gamma=0.6, vmin=vmin, vmax=vmax)  # 저빈도 셀 대비 강화
    im = ax.imshow(cm, norm=norm, cmap="magma")
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ttl = f"{title}\nAcc(exact)={acc_exact:.2%}" if cm.sum() > 0 else title
    ax.set_title(ttl)

    tot = cm.sum() if cm.sum() > 0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            # 셀 배경 휘도 기반 글자색 선택
            R, G, B, _ = plt.get_cmap("magma")(norm(v))
            lum = 0.2126*R + 0.7152*G + 0.0722*B
            col = "white" if lum < 0.45 else "black"
            ax.text(j, i, f"{v}\n{(100*v/tot):.1f}%", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=col)

    # 그리드
    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Count", rotation=270, labelpad=12)
    plt.tight_layout()
    if 'SAVE_FIG' in globals() and SAVE_FIG and save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[저장] {save_path}")
    plt.show()
    return acc_exact, cm

# ---------- 입력 준비 ----------
if 'res' not in globals():
    raise RuntimeError("res DataFrame이 필요합니다. (상단 파이프라인에서 생성된 res를 사용하세요)")

sdot_col = pick_first_col(res, ["Sdot_fused_adj[ppm/s]", "Sdot_fused[ppm/s]", "Sdot_fused"])
if sdot_col is None:
    raise RuntimeError("Ṡ 열을 찾을 수 없습니다. ('Sdot_fused_adj[ppm/s]' 또는 'Sdot_fused[ppm/s]')")

if "occ_true" not in res.columns:
    raise RuntimeError("'occ_true' 열이 필요합니다. (실제 재실자 수)")

# 유효구간/시간
N = len(res)
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones(N, bool)
tmin  = res["time_min"].to_numpy(int) if "time_min" in res.columns else np.arange(N)

# β 추정 또는 기본값
if "beta_est" in res.columns:
    beta_val = float(np.nanmedian(res["beta_est"].to_numpy(float)))
    if not np.isfinite(beta_val) or beta_val <= 0:
        beta_val = beta_from(globals().get("Gpp_Lmin", 0.34), globals().get("V_m3", 60.0))
else:
    beta_val = beta_from(globals().get("Gpp_Lmin", 0.34), globals().get("V_m3", 60.0))

# 질량균형 연속치
Sdot = res[sdot_col].to_numpy(float)
n_MB = np.clip(Sdot / max(beta_val, 1e-9), 0, None)

# ---------- Strategy 2: Mass-Balance + 선형 스케일(a>=0,b>=0) + Hysteresis ----------
# 캘리브레이션 구간(초기 10% 또는 최소 10샘플)
cal_end_idx = max(10, int(0.1 * N))
if "time_min" in res.columns:
    cal_mask = (tmin <= tmin[min(cal_end_idx, N-1)])
else:
    cal_mask = np.zeros(N, bool); cal_mask[:cal_end_idx] = True

ytrue = res["occ_true"].to_numpy(float)
mcal  = cal_mask & valid & np.isfinite(n_MB) & np.isfinite(ytrue)
if mcal.sum() < 2:
    raise RuntimeError("캘리브레이션 구간에 유효한 샘플이 부족합니다.")

X = np.column_stack([n_MB[mcal], np.ones(mcal.sum())])
theta, *_ = np.linalg.lstsq(X, ytrue[mcal], rcond=None)
a_lin = float(max(theta[0], 0.0))
b_lin = float(max(theta[1], 0.0))

n2_cont  = np.maximum(a_lin * n_MB + b_lin, 0.0)
occ2_disc = hysteresis_discretize(
    n2_cont,
    up_thr=0.50, down_thr=0.38, dwell=1, max_jump=1,
    clip_min=0, clip_max=int(max(10, np.nanmax(ytrue)+3))
)

# ---------- Strategy 3: (2) + Fixed-lag TV ----------
n3_tv_cont = np.maximum(tv_fixed_lag(n2_cont, lam=0.6, L=2), 0.0)
occ3_disc  = hysteresis_discretize(
    n3_tv_cont,
    up_thr=0.48, down_thr=0.36, dwell=1, max_jump=1,
    clip_min=0, clip_max=int(max(10, np.nanmax(ytrue)+3))
)

# ---------- Confusion Matrix 플롯(유효구간 마스킹) ----------
m2 = valid & np.isfinite(ytrue) & np.isfinite(occ2_disc)
m3 = valid & np.isfinite(ytrue) & np.isfinite(occ3_disc)

acc2, cm2 = confusion_and_plot(
    ytrue[m2].astype(int), occ2_disc[m2].astype(int),
    "Strategy 2 — MB + (a,b)-scale + Hysteresis",
    save_path=(FILE_PATH.parent/"CM_strategy2.png") if 'FILE_PATH' in globals() else None
)
acc3, cm3 = confusion_and_plot(
    ytrue[m3].astype(int), occ3_disc[m3].astype(int),
    "Strategy 3 — (2) + Fixed-lag TV + Hysteresis",
    save_path=(FILE_PATH.parent/"CM_strategy3.png") if 'FILE_PATH' in globals() else None
)

print(f"[Summary] Acc(exact) — S2={acc2:.3%} | S3={acc3:.3%}")


# ================== Time-series Comparison Plots (True vs Strategy 2 & 3) ==================


# x축(시간) 준비
if "time_min" in res.columns:
    x = res["time_min"].to_numpy()
    x_label = "Time [min]"
else:
    x = np.arange(len(res))
    x_label = "Sample idx"

# 유효 마스크
m_plot = valid.copy()
m_plot &= np.isfinite(res["occ_true"].to_numpy(float))
m_plot &= np.isfinite(occ2_disc).astype(bool)
m_plot &= np.isfinite(occ3_disc).astype(bool)

# y축 한계
ymax_disc = int(max(
    np.nanmax(res["occ_true"].to_numpy(float)),
    np.nanmax(occ2_disc),
    np.nanmax(occ3_disc)
)) + 1
ymax_cont = float(np.nanmax([np.nanmax(n2_cont), np.nanmax(n3_tv_cont), ymax_disc])) + 0.5

# ---------- (1) 이산 추정 vs 실제 (steps) ----------
fig1, ax1 = plt.subplots(figsize=(12, 4.2))
ax1.step(x[m_plot], res["occ_true"].to_numpy(int)[m_plot], where="post",
         linewidth=2.0, label="True (schedule)")
ax1.step(x[m_plot], occ2_disc[m_plot], where="post",
         linewidth=1.8, alpha=0.9, label="Strategy 2 (disc)")
ax1.step(x[m_plot], occ3_disc[m_plot], where="post",
         linewidth=1.8, alpha=0.9, label="Strategy 3 (disc)")

ax1.set_xlabel(x_label); ax1.set_ylabel("Occupants [count]")
ax1.set_title("True vs Predicted (Strategy 2 & 3) — Discrete (Hysteresis)")
ax1.set_ylim(-0.5, ymax_disc + 0.5)
ax1.grid(True, alpha=0.25, linewidth=0.8)
ax1.legend(loc="upper right", ncol=3, frameon=True)

if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = (FILE_PATH.parent/"TS_discrete_true_vs_S2_S3.png") if 'FILE_PATH' in globals() else "TS_discrete_true_vs_S2_S3.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ---------- (2) 연속치(전략2/3)와 실제(steps) ----------
fig2, ax2 = plt.subplots(figsize=(12, 4.2))
ax2.plot(x, n2_cont, linewidth=1.6, label="Strategy 2 (continuous)")
ax2.plot(x, n3_tv_cont, linewidth=1.6, label="Strategy 3 (TV continuous)")
# 실제는 계단(step)으로 겹쳐 보기
ax2.step(x[m_plot], res["occ_true"].to_numpy(int)[m_plot], where="post",
         linewidth=1.8, alpha=0.85, label="True (schedule)")

ax2.set_xlabel(x_label); ax2.set_ylabel("Occupants / Proxy")
ax2.set_title("Continuous Estimates (S2/S3) with True Schedule")
ax2.set_ylim(-0.2, max(1.0, ymax_cont))
ax2.grid(True, alpha=0.25, linewidth=0.8)
ax2.legend(loc="upper right", ncol=3, frameon=True)

if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = (FILE_PATH.parent/"TS_continuous_true_S2_S3.png") if 'FILE_PATH' in globals() else "TS_continuous_true_S2_S3.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()
# ================== END Time-series Comparison ==================

# ================== Baselines 2 & 3 — NO HYSTERESIS (0.3-up discretization) ==================


# ---------- 작은 유틸 ----------
def beta_from(Gpp_Lmin, V_m3):
    # [L/min/person] → [ppm/s/person] in volume V_m3
    return (Gpp_Lmin*1e-3/60.0)/V_m3 * 1e6

def pick_first_col(df, names):
    for c in names:
        if c in df.columns:
            return c
    return None

def round_up_with_threshold(x, thr=0.3):
    """히스테리시스 없이 즉시 정수화: floor + (frac>=thr)"""
    x = np.asarray(x, float)
    xf = np.floor(x); frac = x - xf
    y = np.maximum(xf + (frac >= thr).astype(int), 0).astype(int)
    return y

# Condat 1D-TV
def tv1d_denoise(y, lam):
    y = np.asarray(y, dtype=float); n = len(y)
    if n == 0: return y
    x = np.zeros(n); k = k0 = 0
    vmin = y[0] - lam; vmax = y[0] + lam
    umin = lam; umax = -lam
    for i in range(1, n):
        val = y[i]
        umin += val - vmin; umax += val - vmax
        if umin < -lam:
            while k <= i-1: x[k] = vmin; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        elif umax > lam:
            while k <= i-1: x[k] = vmax; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        else:
            if umin >= lam:
                vmin += (umin - lam) / (i - k0 + 1); umin = lam
            if umax <= -lam:
                vmax += (umax + lam) / (i - k0 + 1); umax = -lam
    vbar = 0.5*(vmin + vmax)
    while k <= n-1: x[k] = vbar; k += 1
    return x

def tv_fixed_lag(y, lam=0.6, L=2):
    """고정 지연 L(분) 근사: 창 [t-L, t+L]에 TV 후 중앙만 채택"""
    y = np.asarray(y, float); n = len(y)
    if n == 0: return y
    out = np.full(n, np.nan)
    for t in range(n):
        s = max(0, t-L); e = min(n, t+L+1)
        den = tv1d_denoise(y[s:e], lam=lam)
        center = min(L, len(den)-1) if (t - s) >= L else (t - s)
        out[t] = den[center]
    return out

def confusion_and_plot(y_true, y_pred_disc, title, save_name=None):
    y_true = np.asarray(y_true, int); y_pred_disc = np.asarray(y_pred_disc, int)
    classes = np.array(sorted(set(y_true.tolist())|set(y_pred_disc.tolist())), int)
    idx = {c:i for i,c in enumerate(classes)}
    cm = np.zeros((len(classes), len(classes)), int)
    for t,p in zip(y_true, y_pred_disc):
        if (t in idx) and (p in idx): cm[idx[t], idx[p]] += 1
    acc_exact = float(np.trace(cm)/cm.sum()) if cm.sum()>0 else np.nan

    fig, ax = plt.subplots(figsize=(6.4,5.2))
    norm = colors.PowerNorm(gamma=0.6, vmin=cm.min(), vmax=max(cm.max(),1))
    im = ax.imshow(cm, norm=norm, cmap="magma")
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes);       ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{title}\nAcc(exact)={acc_exact:.2%}" if cm.sum()>0 else title)
    tot = cm.sum() if cm.sum()>0 else 1
    vmax = cm.max() if cm.max()>0 else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i,j]
            col = "white" if v > 0.35*vmax else "black"
            ax.text(j, i, f"{v}\n{100*v/tot:.1f}%", ha="center", va="center",
                    color=col, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Count")
    plt.tight_layout()
    if 'SAVE_FIG' in globals() and SAVE_FIG and save_name is not None:
        p = (FILE_PATH.parent/save_name) if 'FILE_PATH' in globals() else save_name
        plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
    plt.show()
    return acc_exact, cm

# ---------- 입력 확인 ----------
if 'res' not in globals():
    raise RuntimeError("res DataFrame이 필요합니다. (위 파이프라인에서 생성된 res 사용)")

true_col = pick_first_col(res, ["occ_true"])
if true_col is None:
    raise RuntimeError("실제 재실자수 'occ_true' 열이 필요합니다.")

sdot_col = pick_first_col(res, ["Sdot_fused_adj[ppm/s]","Sdot_fused[ppm/s]","Sdot_fused"])
if sdot_col is None:
    raise RuntimeError("Ṡ 열을 찾을 수 없습니다. 'Sdot_fused_adj[ppm/s]' 또는 'Sdot_fused[ppm/s]' 필요.")

# 시간/마스크
t = res["time_min"].to_numpy(int) if "time_min" in res.columns else np.arange(len(res))
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones(len(res), bool)
y_true_full = res[true_col].to_numpy(float)

# β 추정(없으면 기본치 사용)
if "beta_est" in res.columns and np.isfinite(res["beta_est"]).any():
    beta_val = float(np.nanmedian(res["beta_est"].to_numpy(float)))
    if not np.isfinite(beta_val) or beta_val <= 0:
        beta_val = beta_from(Gpp_Lmin=0.34, V_m3=60.0)
else:
    beta_val = beta_from(Gpp_Lmin=0.34, V_m3=60.0)

# ===== 연속치 생성 =====
Sdot = res[sdot_col].to_numpy(float)
n_MB = np.clip(Sdot / (beta_val if beta_val != 0 else np.nan), 0, None)

# (전략2) 캘리브 구간에서 (a,b) >= (0,0) 선형 스케일
#  - 구간: 앞쪽 10분 또는 전체의 10% 중 큰 값까지
split_idx = max(10, int(0.1*len(res)))
cal_mask = (res["time_min"] <= res["time_min"].iloc[split_idx]) if "time_min" in res.columns else (np.arange(len(res)) <= split_idx)
ytrue = res["occ_true"].to_numpy(float)

mcal = cal_mask.to_numpy(bool) & np.isfinite(n_MB) & np.isfinite(ytrue)
if mcal.sum() >= 2:
    X = np.column_stack([n_MB[mcal], np.ones(mcal.sum())])
    theta, *_ = np.linalg.lstsq(X, ytrue[mcal], rcond=None)
    a_lin = float(max(theta[0], 0.0)); b_lin = float(max(theta[1], 0.0))
else:
    a_lin, b_lin = 1.0, 0.0

n2_cont = np.maximum(a_lin*n_MB + b_lin, 0.0)        # 전략2 연속
n3_tv_cont = np.maximum(tv_fixed_lag(n2_cont, lam=0.6, L=2), 0.0)  # 전략3 연속 (fixed-lag TV)

# ===== 히스테리시스 없는 정수화 =====
occ2_disc = round_up_with_threshold(n2_cont, thr=0.30)
occ3_disc = round_up_with_threshold(n3_tv_cont, thr=0.30)

# ===== Confusion Matrices (NO HYSTERESIS) =====
acc2, cm2 = confusion_and_plot(
    ytrue[valid & np.isfinite(ytrue)], occ2_disc[valid & np.isfinite(ytrue)],
    "Strategy 2 — MB + (a,b) scale + 0.3-up (no hysteresis)",
    save_name="CM_S2_no_hysteresis.png"
)
acc3, cm3 = confusion_and_plot(
    ytrue[valid & np.isfinite(ytrue)], occ3_disc[valid & np.isfinite(ytrue)],
    "Strategy 3 — (S2) + fixed-lag TV + 0.3-up (no hysteresis)",
    save_name="CM_S3_no_hysteresis.png"
)

print(f"[NO HYST] Acc(exact) — S2={acc2:.3%}, S3={acc3:.3%}")

# ===== 시계열 비교 (이산) =====
m_plot = valid & np.isfinite(ytrue) & np.isfinite(occ2_disc) & np.isfinite(occ3_disc)
ymax_disc = int(max(np.nanmax(ytrue[m_plot]), np.nanmax(occ2_disc[m_plot]), np.nanmax(occ3_disc[m_plot]))) + 1

plt.figure(figsize=(12, 4.2))
plt.step(t[m_plot], ytrue[m_plot].astype(int), where="post", lw=2.0, label="True (schedule)")
plt.step(t[m_plot], occ2_disc[m_plot], where="post", lw=1.8, alpha=0.9, label="S2 (disc, 0.3-up)")
plt.step(t[m_plot], occ3_disc[m_plot], where="post", lw=1.8, alpha=0.9, label="S3 (TV→disc, 0.3-up)")
plt.xlabel("Time [min]" if "time_min" in res.columns else "Sample idx")
plt.ylabel("Occupants [count]")
plt.ylim(-0.5, ymax_disc + 0.5)
plt.title("True vs Strategy 2 & 3 — Discrete (NO HYSTERESIS)")
plt.grid(True, alpha=0.25)
plt.legend(loc="upper right", ncol=3)
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = (FILE_PATH.parent/"TS_discrete_S2_S3_no_hysteresis.png") if 'FILE_PATH' in globals() else "TS_discrete_S2_S3_no_hysteresis.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ===== 시계열 비교 (연속 + 실제 계단) =====
ymax_cont = float(np.nanmax([np.nanmax(n2_cont[m_plot]), np.nanmax(n3_tv_cont[m_plot]), ymax_disc])) + 0.5
plt.figure(figsize=(12, 4.2))
plt.plot(t[m_plot], n2_cont[m_plot], lw=1.6, label="S2 (continuous)")
plt.plot(t[m_plot], n3_tv_cont[m_plot], lw=1.6, label="S3 (TV continuous)")
plt.step(t[m_plot], ytrue[m_plot].astype(int), where="post", lw=1.8, alpha=0.85, label="True (schedule)")
plt.xlabel("Time [min]" if "time_min" in res.columns else "Sample idx")
plt.ylabel("Occupants / Proxy")
plt.ylim(-0.2, ymax_cont)
plt.title("Continuous Estimates (S2/S3) with True Schedule — NO HYSTERESIS")
plt.grid(True, alpha=0.25)
plt.legend(loc="upper right", ncol=3)
if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = (FILE_PATH.parent/"TS_continuous_S2_S3_no_hysteresis.png") if 'FILE_PATH' in globals() else "TS_continuous_S2_S3_no_hysteresis.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()
# ================== END (NO HYSTERESIS) ==================

# ===== One-figure overlay: True(step) + S2/S3 discrete(step) + S2/S3 continuous(line) =====

# 모든 시리즈가 유효한 지점만 플로팅
m_all = (
    (valid if 'valid' in globals() else np.ones_like(ytrue, dtype=bool)) &
    np.isfinite(ytrue) & np.isfinite(occ2_disc) & np.isfinite(occ3_disc) &
    np.isfinite(n2_cont) & np.isfinite(n3_tv_cont)
)
if not np.any(m_all):
    raise RuntimeError("겹쳐 그릴 유효 데이터가 없습니다. 마스크/결측치를 확인하세요.")

# 축 한계 계산
ymax_all = np.nanmax([
    np.nanmax(ytrue[m_all]),
    np.nanmax(occ2_disc[m_all]),
    np.nanmax(occ3_disc[m_all]),
    np.nanmax(n2_cont[m_all]),
    np.nanmax(n3_tv_cont[m_all])
])
ymax_all = float(ymax_all) + 0.6  # 약간 여유

plt.figure(figsize=(12, 4.6))
# True & discrete → step
plt.step(t[m_all], ytrue[m_all].astype(int), where="post", lw=2.2, label="True (schedule)")
plt.step(t[m_all], occ2_disc[m_all], where="post", lw=1.8, alpha=0.95, label="S2 (discrete, 0.3-up)")
plt.step(t[m_all], occ3_disc[m_all], where="post", lw=1.8, alpha=0.95, label="S3 (discrete, 0.3-up)")
# Continuous → line
plt.plot(t[m_all], n2_cont[m_all], lw=1.6, alpha=0.9, label="S2 (continuous)")
plt.plot(t[m_all], n3_tv_cont[m_all], lw=1.6, alpha=0.9, label="S3 (TV continuous)")

plt.xlabel("Time [min]" if "time_min" in res.columns else "Sample idx")
plt.ylabel("Occupants / Proxy")
plt.ylim(-0.3, ymax_all)
plt.title("True vs Strategy 2 & 3 — Discrete + Continuous (NO HYSTERESIS)")
plt.grid(True, alpha=0.25)
plt.legend(loc="upper right", ncol=3, framealpha=0.95)

if 'SAVE_FIG' in globals() and SAVE_FIG:
    p = (FILE_PATH.parent/"TS_all_in_one_S2_S3_no_hysteresis.png") if 'FILE_PATH' in globals() else "TS_all_in_one_S2_S3_no_hysteresis.png"
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"[저장] {p}")
plt.show()

# ===== Continuous-only overlay: S2(연속) + S3(TV 연속) + MB(β-스케일 보정) + True(step) =====


# ---- 안전 유틸 (없으면 정의) ----
def _first_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None

def _beta_from(Gpp_Lmin, V_m3):
    # [L/min/person] -> [ppm/s/person] for volume V_m3
    return (Gpp_Lmin * 1e-3 / 60.0) / V_m3 * 1e6

def tv1d_denoise(y, lam):
    # Condat fast-TV (1D)
    y = np.asarray(y, dtype=float); n = len(y)
    if n == 0: return y
    x = np.zeros(n); k = k0 = 0
    vmin = y[0] - lam; vmax = y[0] + lam
    umin = lam; umax = -lam
    for i in range(1, n):
        val = y[i]
        umin += val - vmin; umax += val - vmax
        if umin < -lam:
            while k <= i-1: x[k] = vmin; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        elif umax > lam:
            while k <= i-1: x[k] = vmax; k += 1
            vmin = val - lam; vmax = val + lam
            umin = lam; umax = -lam; k0 = i
        else:
            if umin >= lam:
                vmin += (umin - lam) / (i - k0 + 1); umin = lam
            if umax <= -lam:
                vmax += (umax + lam) / (i - k0 + 1); umax = -lam
    vbar = 0.5*(vmin + vmax)
    while k <= n-1: x[k] = vbar; k += 1
    return x

def tv_fixed_lag(y, lam=0.6, L=2):
    # 윈도(2L+1) 내 TV -> 중심 샘플 채택(지연=L)
    y = np.asarray(y, float); n = len(y)
    if n == 0: return y
    out = np.full(n, np.nan)
    for t in range(n):
        s = max(0, t-L); e = min(n, t+L+1)
        den = tv1d_denoise(y[s:e], lam)
        out[t] = den[min(L, e-s-1)]
    return out

# ---- 입력 확보 ----
if 'res' not in globals():
    raise RuntimeError("res DataFrame이 필요합니다.")

# 시간축
t = res["time_min"].to_numpy(int) if "time_min" in res.columns else np.arange(len(res))
# 유효 마스크
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones(len(res), bool)
# True occupants (있으면 표시)
has_true = ("occ_true" in res.columns)
y_true = res["occ_true"].to_numpy(float) if has_true else np.full(len(res), np.nan)

# Sdot, beta
sdot_col = _first_col(res, ["Sdot_fused_adj[ppm/s]","Sdot_fused[ppm/s]","Sdot_fused","Sdot"])
if sdot_col is None:
    raise RuntimeError("Ṡ 열이 없습니다. (예: 'Sdot_fused_adj[ppm/s]' 또는 'Sdot_fused[ppm/s]')")
Sdot = res[sdot_col].to_numpy(float)

if "beta_est" in res.columns:
    beta_val = float(np.nanmedian(res["beta_est"].to_numpy(float)))
    if not np.isfinite(beta_val) or beta_val <= 0:
        beta_val = _beta_from(Gpp_Lmin=0.34, V_m3=60.0)
else:
    # 필요하면 여기 Gpp_Lmin, V_m3를 프로젝트 값으로 바꿔줘
    beta_val = _beta_from(Gpp_Lmin=0.34, V_m3=60.0)

# ---- (A) 단순 질량균형 연속치 (raw) ----
n_MB_raw = np.clip(Sdot / (beta_val if beta_val != 0 else np.nan), 0, None)

# ---- (B) β-스케일 보정(무절편 선형) : y ≈ s * n_MB_raw -> s = (n·y)/(n·n) ----
N = len(res)
cal_len = max(10, int(0.1*N))  # 앞 10% 또는 10 샘플
mcal = np.zeros(N, bool); mcal[:cal_len] = True
mcal &= valid & np.isfinite(n_MB_raw) & (np.isfinite(y_true) if has_true else False)

if has_true and np.any(mcal):
    den = float(np.nansum(n_MB_raw[mcal]**2))
    s = float(np.nansum(n_MB_raw[mcal]*y_true[mcal]) / den) if den > 1e-12 else 1.0
    s = max(s, 0.0)  # 음수 방지
else:
    s = 1.0

n_MB_beta_scaled = np.maximum(s * n_MB_raw, 0.0)

# ---- (C) 전략2: (a,b) 선형 스케일 (nonneg) ----
if has_true:
    mfit = valid & np.isfinite(n_MB_raw) & np.isfinite(y_true)
    if np.any(mfit):
        X = np.column_stack([n_MB_raw[mfit], np.ones(np.sum(mfit))])
        theta, *_ = np.linalg.lstsq(X, y_true[mfit], rcond=None)
        a_lin = float(max(theta[0], 0.0))
        b_lin = float(max(theta[1], 0.0))
    else:
        a_lin, b_lin = 1.0, 0.0
else:
    a_lin, b_lin = 1.0, 0.0

n2_cont = np.maximum(a_lin*n_MB_raw + b_lin, 0.0)   # 연속

# ---- (D) 전략3: 전략2 연속치에 Fixed-lag TV ----
n3_tv_cont = np.maximum(tv_fixed_lag(n2_cont, lam=0.6, L=2), 0.0)  # 연속

# ---- 플롯용 마스크 ----
mplot = valid & np.isfinite(n2_cont) & np.isfinite(n3_tv_cont) & np.isfinite(n_MB_beta_scaled)
if has_true:
    mplot &= np.isfinite(y_true)

if not np.any(mplot):
    raise RuntimeError("플롯할 유효 데이터가 없습니다. 마스크/결측을 확인하세요.")

# ---- 플롯 ----
plt.figure(figsize=(12.2, 4.8))

# True는 참고용 계단(이산이지만 정답이므로 유지)
if has_true:
    plt.step(t[mplot], y_true[mplot], where="post", lw=2.2, color="black", alpha=0.9, label="True (schedule)")

# 연속 추정 3종
plt.plot(t[mplot], n2_cont[mplot],      lw=1.8, alpha=0.95, label="Strategy 2 — linear (a,b) scaled (continuous)")
plt.plot(t[mplot], n3_tv_cont[mplot],   lw=1.8, alpha=0.95, label="Strategy 3 — fixed-lag TV on (2) (continuous)")
plt.plot(t[mplot], n_MB_beta_scaled[mplot], lw=1.8, alpha=0.95, label="Mass-balance (β scaled) (continuous)")

plt.xlabel("Time [min]" if "time_min" in res.columns else "Sample idx")
plt.ylabel("Occupants [count] (continuous proxy)")
plt.title("Continuous Occupancy: Strategy2/3 vs MB(β-scaled)  (+ True for reference)")
plt.grid(True, alpha=0.3)
plt.legend(loc="upper right", ncol=2)

# 저장 옵션
out_path = None
if 'SAVE_FIG' in globals() and SAVE_FIG:
    try:
        out_path = (FILE_PATH.parent / "TS_cont_S2_S3_MBbetascale.png") if 'FILE_PATH' in globals() else "TS_cont_S2_S3_MBbetascale.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight"); print(f"[저장] {out_path}")
    except Exception:
        pass

plt.tight_layout()
plt.show()


# --- 폴백 유틸(없을 때만 정의) ---
if '_first_col' not in globals():
    def _first_col(df, names):
        for c in names:
            if c in df.columns:
                return c
        return None

if '_beta_from' not in globals():
    def _beta_from(Gpp_Lmin, V_m3):
        # [L/min/person] → [ppm/s/person] in volume V_m3
        return (Gpp_Lmin*1e-3/60.0)/V_m3 * 1e6

if 'tv_fixed_lag' not in globals():
    # Condat TV 1D
    def tv1d_denoise(y, lam):
        y = np.asarray(y, dtype=float); n = len(y)
        if n == 0: return y
        x = np.zeros(n); k = k0 = 0
        vmin = y[0] - lam; vmax = y[0] + lam
        umin = lam; umax = -lam
        for i in range(1, n):
            val = y[i]
            umin += val - vmin; umax += val - vmax
            if umin < -lam:
                while k <= i-1: x[k] = vmin; k += 1
                vmin = val - lam; vmax = val + lam
                umin = lam; umax = -lam; k0 = i
            elif umax > lam:
                while k <= i-1: x[k] = vmax; k += 1
                vmin = val - lam; vmax = val + lam
                umin = lam; umax = -lam; k0 = i
            else:
                if umin >= lam:
                    vmin += (umin - lam) / (i - k0 + 1); umin = lam
                if umax <= -lam:
                    vmax += (umax + lam) / (i - k0 + 1); umax = -lam
        vbar = 0.5*(vmin + vmax)
        while k <= n-1: x[k] = vbar; k += 1
        return x

    def tv_fixed_lag(y, lam=0.6, L=2):
        # window [t-L, t+L]에서 TV 후 중앙 샘플을 채택(지연=L)
        y = np.asarray(y, float); n = len(y)
        if n == 0: return y
        out = np.full(n, np.nan)
        for t in range(n):
            s = max(0, t-L); e = min(n, t+L+1)
            den = tv1d_denoise(y[s:e], lam=lam)
            center = min(L, len(den)-1) if (t-s) >= L else (t-s)
            out[t] = den[center]
        return out

# ---- 입력 확보 ----
if 'res' not in globals():
    raise RuntimeError("res DataFrame이 필요합니다.")

# 시간축
t = res["time_min"].to_numpy(int) if "time_min" in res.columns else np.arange(len(res))
# 유효 마스크
valid = res["valid"].to_numpy(bool) if "valid" in res.columns else np.ones(len(res), bool)
# True occupants (있으면 표시)
has_true = ("occ_true" in res.columns)
y_true = res["occ_true"].to_numpy(float) if has_true else np.full(len(res), np.nan)

# Sdot, beta
sdot_col = _first_col(res, ["Sdot_fused_adj[ppm/s]","Sdot_fused[ppm/s]","Sdot_fused","Sdot"])
if sdot_col is None:
    raise RuntimeError("Ṡ 열이 없습니다. (예: 'Sdot_fused_adj[ppm/s]' 또는 'Sdot_fused[ppm/s]')")
Sdot = res[sdot_col].to_numpy(float)

if "beta_est" in res.columns:
    beta_val = float(np.nanmedian(res["beta_est"].to_numpy(float)))
    if not np.isfinite(beta_val) or beta_val <= 0:
        beta_val = _beta_from(Gpp_Lmin=0.34, V_m3=60.0)
else:
    # 필요하면 여기 Gpp_Lmin, V_m3를 프로젝트 값으로 바꿔줘
    beta_val = _beta_from(Gpp_Lmin=0.34, V_m3=60.0)

# ---- (A) 단순 질량균형 연속치 (raw) ----
n_MB_raw = np.clip(Sdot / (beta_val if beta_val != 0 else np.nan), 0, None)

# ---- (B) β-스케일 보정(무절편 선형) ----
N = len(res)
cal_len = max(10, int(0.1*N))  # 앞 10% 또는 10 샘플
mcal = np.zeros(N, bool); mcal[:cal_len] = True
mcal &= valid & np.isfinite(n_MB_raw) & (np.isfinite(y_true) if has_true else False)

if has_true and np.any(mcal):
    den = float(np.nansum(n_MB_raw[mcal]**2))
    s = float(np.nansum(n_MB_raw[mcal]*y_true[mcal]) / den) if den > 1e-12 else 1.0
    s = max(s, 0.0)
else:
    s = 1.0

# (Mass Balance after beta scaling) — 계산은 유지하지만 "플롯에서는 제외"
n_MB_beta_scaled = np.maximum(s * n_MB_raw, 0.0)

# ---- (C) 전략2: (a,b) 선형 스케일 (nonneg) ----
if has_true:
    mfit = valid & np.isfinite(n_MB_raw) & np.isfinite(y_true)
    if np.any(mfit):
        X = np.column_stack([n_MB_raw[mfit], np.ones(np.sum(mfit))])
        theta, *_ = np.linalg.lstsq(X, y_true[mfit], rcond=None)
        a_lin = float(max(theta[0], 0.0))
        b_lin = float(max(theta[1], 0.0))
    else:
        a_lin, b_lin = 1.0, 0.0
else:
    a_lin, b_lin = 1.0, 0.0

n2_cont = np.maximum(a_lin*n_MB_raw + b_lin, 0.0)   # 연속

# ---- (D) 전략3: 전략2 연속치에 Fixed-lag TV ----
n3_tv_cont = np.maximum(tv_fixed_lag(n2_cont, lam=0.6, L=2), 0.0)  # 연속

# ---- 플롯용 마스크 ----
mplot = valid & np.isfinite(n2_cont) & np.isfinite(n3_tv_cont)
if has_true:
    mplot &= np.isfinite(y_true)

if not np.any(mplot):
    raise RuntimeError("플롯할 유효 데이터가 없습니다. 마스크/결측을 확인하세요.")

# ---- 플롯 (Mass Balance 라인은 의도적으로 제외) ----
plt.figure(figsize=(12.2, 4.8))
if has_true:
    plt.plot(t[mplot], y_true[mplot], lw=2.2, alpha=0.9, label="True occupants")

plt.plot(t[mplot], n2_cont[mplot], lw=2.0, alpha=0.95, label="MBE + Auto-tune")
plt.plot(t[mplot], n3_tv_cont[mplot], lw=2.0, alpha=0.95, label="Fixed-lag TV + Auto-tune")

plt.xlabel("Time [min]")
plt.ylabel("Occupants (continuous)")
plt.title("Continuous Occupant Count (Mass Balance trace excluded)")
plt.grid(True, alpha=0.25)

# y-limit 자동 설정
vals = []
if has_true: vals.append(y_true[mplot])
vals.extend([n2_cont[mplot], n3_tv_cont[mplot]])
ymax = np.nanmax(np.concatenate(vals)) if len(vals) else 1.0
plt.ylim(-0.2, max(1.0, ymax*1.15))

plt.legend(loc="upper left", ncol=1, frameon=True)
plt.tight_layout()
plt.show()


# === HMM(Viterbi) 결과 Confusion Matrix (counts + %) ===

def plot_hmm_confusion_matrix(res,
                              true_col="occ_true",
                              pred_col=None,
                              hmm_candidates=(
                                  # 가장 흔한 이름들
                                  "occ_hmm_autotune","occ_hmm","occ_viterbi",
                                  "viterbi_state","state_hmm","hmm_state",
                                  "occ_hmm_pred","occ_hmm_vit","occ_state_hmm"
                              ),
                              allow_non_hmm_fallback=True,  # 없으면 마지막으로 occ_hyst/occ_disc 사용
                              title="Confusion Matrix — HMM (Viterbi)"):
    # 0) 예측 열 선택 로직
    use_col = None
    # (a) 사용자가 명시했다면 우선 사용
    if pred_col and pred_col in res.columns:
        use_col = pred_col
    # (b) 사전 후보들 중 존재하는 첫 번째
    if use_col is None:
        for c in hmm_candidates:
            if c in res.columns:
                use_col = c; break
    # (c) 컬럼명에 'hmm' 또는 'viterbi' 가 포함된 열 자동 탐색(대소문자 무시)
    if use_col is None:
        lower_map = {c: c.lower() for c in res.columns}
        for c,lc in lower_map.items():
            if ("hmm" in lc) or ("viterbi" in lc):
                use_col = c; break
    # (d) HMM 열이 정말 없고, 허용 시 fallback (히스테리시스/이산화 완성본 등)
    used_fallback = False
    if use_col is None and allow_non_hmm_fallback:
        for c in ("occ_hyst","occ_disc","occ_pred_disc","occ_pred"):
            if c in res.columns:
                use_col = c; used_fallback = True; break

    if use_col is None:
        raise RuntimeError(
            "HMM 예측 열을 찾을 수 없습니다. pred_col로 직접 지정하거나, "
            "res에 존재하는 HMM/Viterbi 열 이름을 확인하세요.\n"
            f"현재 보유 열 예: {list(res.columns)[:15]}..."
        )

    # 1) 데이터 추출/정리
    y_true = res[true_col].to_numpy()
    y_pred = res[use_col].to_numpy()
    valid  = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid].astype(int)
    y_pred = y_pred[valid].astype(int)

    # 2) 클래스(정수 점유수의 합집합)
    classes = np.array(sorted(set(y_true.tolist()) | set(y_pred.tolist())), dtype=int)
    idx = {c:i for i,c in enumerate(classes)}

    # 3) Confusion Matrix
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t,p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1

    # 4) 지표
    total = cm.sum() if cm.sum() > 0 else 1
    acc_exact = cm.trace() / total

    tb = (y_true >= 1).astype(int)
    pb = (y_pred >= 1).astype(int)
    cm_bin = np.zeros((2,2), dtype=int)
    for t,p in zip(tb, pb): cm_bin[t,p] += 1
    acc_ge1 = cm_bin.trace() / (cm_bin.sum() if cm_bin.sum() > 0 else 1)

    # 5) 플롯(고대비)
    vmax = cm.max() if cm.max() > 0 else 1
    norm = colors.LogNorm(vmin=1, vmax=vmax) if vmax >= 10 else colors.PowerNorm(gamma=0.6, vmin=0, vmax=vmax)

    title_final = title if not used_fallback else f"{title} (fallback: {use_col})"
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    im = ax.imshow(cm, cmap="magma", norm=norm)
    ax.set_title(title_final, fontsize=14, pad=8)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            R, G, B, _ = im.cmap(im.norm(v)); lum = 0.2126*R + 0.7152*G + 0.0722*B
            col = "white" if lum < 0.5 else "black"
            ax.text(j, i, f"{v}\n{100*v/total:.1f}%", ha="center", va="center",
                    color=col, fontsize=11, fontweight="bold")

    # grid & colorbar
    ax.set_xticks(np.arange(-0.5, cm.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, cm.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.6)
    ax.tick_params(which='minor', bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count", rotation=270, labelpad=12)

    # metrics 박스
    ax.text(1.02, 0.02,
            f"Acc(exact) = {acc_exact:.2%}\nAcc(≥1) = {acc_ge1:.2%}\nN = {int(total)}\ncol = {use_col}",
            transform=ax.transAxes, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, lw=0.8))

    plt.tight_layout()
    plt.show()

    print("[CM source] true column =", true_col)
    print("[CM source] predicted column =", use_col)
    return cm, {"acc_exact": acc_exact, "acc_ge1": acc_ge1, "classes": classes}

# === 사용 예시 ===
# 1) 자동 탐지(권장)
cm_hmm, metrics_hmm = plot_hmm_confusion_matrix(res)

# 2) 열 이름을 이미 알고 있다면 명시(예: 'occ_viterbi' 또는 'my_hmm_state')
# cm_hmm, metrics_hmm = plot_hmm_confusion_matrix(res, pred_col="occ_viterbi")


# ===================== End =====================

