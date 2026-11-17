# Evaluate the split-step baseline with the same event-window metric as the PINNs.
import numpy as np
def per(x,t):
    d=1+4*x**2+4*t**2; return (1-(4+8j*t)/d)*np.exp(1j*t)
L,N=100,8000
dt=(2/120)/40  # exactly 40 steps per evaluation time level
x=np.linspace(-L,L,N,endpoint=False); k=2*np.pi*np.fft.fftfreq(N,d=x[1]-x[0]); lin=np.exp(-0.25j*k**2*dt)
xg=np.linspace(-6,6,241); tg=np.linspace(-2,0,121)
for name,u0 in [("exact IC",per(x,-2.0)),("truncated IC",np.where(np.abs(x)<=6,per(x,-2.0),np.exp(-2j)))]:
    u=u0.copy(); idx=np.rint((xg+L)/(x[1]-x[0])).astype(int); assert np.allclose(x[idx],xg); snaps=[abs(u[idx])**2]; steps_per=40
    for j in range(1,len(tg)):
        for _ in range(steps_per):
            u=np.fft.ifft(lin*np.fft.fft(u)); u*=np.exp(1j*abs(u)**2*dt); u=np.fft.ifft(lin*np.fft.fft(u))
        snaps.append(abs(u[idx])**2)
    R=np.array(snaps); X,T=np.meshgrid(xg,tg); E=abs(per(X,T))**2
    w=(abs(X)<=1.5)&(abs(T)<=0.5)
    ew=np.linalg.norm(R[w]-E[w])/np.linalg.norm(E[w]); dl2=np.linalg.norm(R-E)/np.linalg.norm(E)
    iou=((np.sqrt(R)>2)&(np.sqrt(E)>2)).sum()/((np.sqrt(R)>2)|(np.sqrt(E)>2)).sum()
    print(f"{name}: peak={np.sqrt(R.max()):.4f} event-window density L2={ew:.2e} global density L2={dl2:.2e} IoU={iou:.3f}")
