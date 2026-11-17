# Generates LaTeX tables directly from the CSVs so no number is retyped by hand.
import pandas as pd, numpy as np, sys
D=sys.argv[1]; OUT=sys.argv[2]
m=pd.read_csv(f'{D}/metrics.csv').set_index(['protocol','method'])
M=['Vanilla-PINN','RAD-PINN','GRAVIS-PINN','BF-Hard-PINN','Causal-BF-PINN','ECBF-PINN']
def f(v,n=3): return f"{v:.{n}f}"
def e(v): 
    s=f"{v:.2e}"; a,b=s.split('e'); return f"${a}\\times10^{{{int(b)}}}$"
def bold_best(vals, lower=True):
    arr=np.array(vals); best=arr.min() if lower else arr.max()
    if np.allclose(arr,arr[0]): return [False]*len(arr)
    return [np.isclose(v,best) for v in arr]
def table_main(p):
    cols=[('relative_psi_L2',True,3),('relative_density_L2',True,3),('event_window_density_L2',True,3),
          ('peak_amplitude',None,3),('amplitude_at_true_event',None,3),('exceedance_IoU',False,3),
          ('independent_residual_RMS',True,3),('runtime_seconds',None,0)]
    lines=[]
    data={c:[m.loc[(p,mm),c] for mm in M] for c,_,_ in cols}
    marks={}
    for c,low,_ in cols:
        if low is None:
            if c in('peak_amplitude','amplitude_at_true_event'):
                d=[abs(v-3) for v in data[c]]; marks[c]=bold_best(d,True)
            else: marks[c]=[False]*6
        else: marks[c]=bold_best(data[c],low)
    for i,mm in enumerate(M):
        row=[mm]
        for c,low,n in cols:
            s=f(data[c][i],n); row.append(f"\\textbf{{{s}}}" if marks[c][i] else s)
        lines.append(' & '.join(row)+r' \\')
    return '\n'.join(lines)
open(f'{OUT}/tab_recon.tex','w').write(table_main('reconstruction'))
open(f'{OUT}/tab_fore.tex','w').write(table_main('forecast'))
# forecast event structure
lines=[]
cols=[('peak_t_absolute_error',2),('peak_width_relative_error',3),('left_hole_absolute_error',2),('right_hole_absolute_error',2),('far_field_density_RMSE',3),('max_excess_mass_error',3)]
data={c:[m.loc[('forecast',mm),c] for mm in M] for c,_ in cols}
for i,mm in enumerate(M):
    row=[mm]
    for c,n in cols:
        best=bold_best(data[c],True)[i] if c not in ('peak_t_absolute_error','far_field_density_RMSE') else False
        s=f(data[c][i],n); row.append(f"\\textbf{{{s}}}" if best else s)
    lines.append(' & '.join(row)+r' \\')
lines.append(r'\midrule')
x=np.linspace(-6,6,241); t=np.linspace(-2,0,121); X,T=np.meshgrid(x,t); r=abs(1-(4+8j*T)/(1+4*X**2+4*T**2))**2
ff=np.sqrt(np.mean((r[abs(X)>=4.5]-1)**2))
lines.append(r'\textit{Exact solution} & 0 & 0 & 0 & 0 & '+f(ff)+r' & 0 \\')
open(f'{OUT}/tab_struct.tex','w').write('\n'.join(lines))
# degradation
lines=[]
for mm in M:
    r=m.loc[('forecast',mm)]; c=m.loc[('reconstruction',mm)]
    lines.append(' & '.join([mm,f(c.relative_psi_L2),f(r.relative_psi_L2),f(r.relative_psi_L2/c.relative_psi_L2,2),
                             f(c.event_window_density_L2),f(r.event_window_density_L2),f(r.event_window_density_L2/c.event_window_density_L2,2)])+r' \\')
open(f'{OUT}/tab_degr.tex','w').write('\n'.join(lines))
# training diagnostics
lines=[]
for p in ['reconstruction','forecast']:
    for mm in M:
        h=pd.read_csv(f"{D}/{p}_{mm.lower().replace('-','_')}_history.csv")
        fin=h.iloc[-1].pde; ind=m.loc[(p,mm),'independent_residual_RMS']
        mincw=h[h.stage<h.stage.max()].minimum_causal_weight.min()
        cw = '---' if mincw==1.0 else e(mincw)
        lines.append(' & '.join([('Recon.' if p=='reconstruction' else 'Forecast') if mm==M[0] else '', mm, e(fin), f(np.sqrt(fin)), f(ind), f(ind/np.sqrt(fin),2), cw])+r' \\')
    if p=='reconstruction': lines.append(r'\midrule')
open(f'{OUT}/tab_train.tex','w').write('\n'.join(lines))
print(open(f'{OUT}/tab_fore.tex').read()); print(open(f'{OUT}/tab_train.tex').read())
