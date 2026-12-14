#!/usr/bin/env python3
"""Compact, button-driven EEG/ICA teaching app. Run: streamlit run app_ica_demo.py"""
import sys
from pathlib import Path
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy import signal

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ica_demo_core as core

st.set_page_config(page_title="EEG ICA Demo",page_icon="🧠",layout="wide",initial_sidebar_state="collapsed")
st.markdown("""<style>
.block-container{padding:1rem .8rem .4rem;max-width:1600px}
[data-testid="stHeader"]{display:none}
h1,h2,h3{margin:.15rem 0 .35rem!important;padding:0!important}
p{margin:.1rem 0 .3rem!important}
div.stButton>button{min-height:2.1rem;padding:.25rem .5rem}
[data-testid="stMetric"]{padding:.35rem .55rem}
[data-testid="stVerticalBlock"]{gap:.45rem}
[data-testid="stPlotlyChart"]{margin:0;padding:0}
</style>""",unsafe_allow_html=True)

STAGES=["Sources","Mix","Filter","Whiten","ICA","Identify","Reconstruct"]
NAMES=core.NAMES
COLORS=["#4A4E8A","#2E6F95","#A45A2A","#54806B"]
BASE_MIX=np.array([[1,.42,.62,.12],[.35,1,.58,.30],[.72,.20,1,.55],[.15,.63,.38,1.]])
FS=250
if "stage" not in st.session_state: st.session_state.stage=-1
if "demo" not in st.session_state: st.session_state.demo={}
d=st.session_state.demo


def clear_after(key):
    order=["sources","mixed","filtered","whitened","ica","labels","cleaned"]
    for k in order[order.index(key)+1:]:d.pop(k,None)
    # Nested dictionaries are not reliably tracked by Streamlit's state proxy.
    # Reassign the top-level container so navigation sees each completed step.
    st.session_state.demo=d.copy()
    if key in order[:5]:st.session_state.pop("remove_ics",None)


def plot_stack(t,data,names,title,colors=None,height=300,scales=None):
    data=np.atleast_2d(np.asarray(data));colors=colors or ["#1F4E79"]*len(data)
    if scales is None:scales=np.std(data,axis=1)+1e-12
    scales=np.asarray(scales).reshape(-1)
    if len(scales)!=len(data):scales=np.resize(scales,len(data))
    gap=2.8;fig=go.Figure()
    for i,y in enumerate(data):
        fig.add_trace(go.Scatter(x=t,y=y/(scales[i]+1e-12)+(len(data)-1-i)*gap,mode="lines",name=names[i],
          line=dict(color=colors[i%len(colors)],width=1.05),hovertemplate="%{x:.3f}s · %{y:.2f}<extra>%{fullData.name}</extra>"))
    fig.update_layout(template="plotly_white",height=height,title=dict(text=title,font=dict(size=13),x=.02),
      margin=dict(l=28,r=8,t=34,b=28),showlegend=False,hovermode="x unified")
    fig.update_xaxes(title="s",title_font=dict(size=10),tickfont=dict(size=9),gridcolor="#edf0f3",nticks=6)
    fig.update_yaxes(visible=False)
    return fig


def before_after(t,before,after,names,title_before="Before",title_after="After",colors=None,height=300,scales=None,names_after=None,colors_after=None):
    a,b=st.columns(2,gap="small")
    with a:st.plotly_chart(plot_stack(t,before,names,title_before,colors,height,scales),width="stretch",config={"displayModeBar":False})
    with b:st.plotly_chart(plot_stack(t,after,names_after or names,title_after,colors_after or colors,height,scales),width="stretch",config={"displayModeBar":False})


def cap_source_figure(t, sources=None):
    """Scalp-source dots wired directly to their corresponding simulated traces."""
    fig=go.Figure()
    theta=np.linspace(0,2*np.pi,240)
    # Top-view head outline, nose and ears.
    fig.add_trace(go.Scatter(x=np.cos(theta)-2.65,y=np.sin(theta),mode="lines",
      line=dict(color="#33465a",width=2),hoverinfo="skip",showlegend=False))
    fig.add_trace(go.Scatter(x=[-2.77,-2.65,-2.53],y=[.98,1.13,.98],mode="lines",
      line=dict(color="#33465a",width=2),hoverinfo="skip",showlegend=False))
    for side in [-1,1]:
        ey=np.linspace(-.19,.15,40);ex=-2.65+side*(1+.065*np.cos(np.linspace(-np.pi/2,np.pi/2,40)))
        fig.add_trace(go.Scatter(x=ex,y=ey,mode="lines",line=dict(color="#33465a",width=2),hoverinfo="skip",showlegend=False))
    # 32 illustrative cap electrodes as unobtrusive context points.
    cappts=[(-3.0,.7),(-2.65,.78),(-2.3,.7),(-3.2,.4),(-2.95,.35),(-2.65,.35),(-2.35,.35),(-2.1,.4),
      (-3.35,.05),(-3.05,.05),(-2.85,.05),(-2.65,.05),(-2.45,.05),(-2.25,.05),(-1.95,.05),
      (-3.35,-.25),(-3.05,-.25),(-2.85,-.25),(-2.65,-.25),(-2.45,-.25),(-2.25,-.25),(-1.95,-.25),
      (-3.05,-.53),(-2.85,-.55),(-2.65,-.58),(-2.45,-.55),(-2.25,-.53),(-2.9,-.78),(-2.65,-.83),(-2.4,-.78)]
    fig.add_trace(go.Scatter(x=[p[0] for p in cappts],y=[p[1] for p in cappts],mode="markers",
      marker=dict(size=5,color="#c2cbd5"),hoverinfo="skip",showlegend=False))
    # Approximate scalp sites for the four synthetic source classes.
    sites=[(-2.65,-.69),(-2.65,-.12),(-2.65,.70),(-3.36,-.12)]
    labels=["Brain alpha · Oz","Brain theta · Cz","Eye blink · Fpz","Muscle · T7"]
    # Distinct vertical tracks for signals on the right side of the schematic.
    track_y=[.66,.22,-.22,-.66]
    xwave=np.linspace(-.65,5.75,len(t))
    for i,(site,label,color,y0) in enumerate(zip(sites,labels,COLORS,track_y)):
        # Connector routes from scalp site to its own trace track.
        fig.add_trace(go.Scatter(x=[site[0],-.95,-.35],y=[site[1],y0,y0],mode="lines",
          line=dict(color=color,width=2),hoverinfo="skip",showlegend=False))
        fig.add_trace(go.Scatter(x=[-.35,5.8],y=[y0,y0],mode="lines",
          line=dict(color="#e3e8ee",width=1,dash="dot"),hoverinfo="skip",showlegend=False))
        if sources is not None:
            wave=sources[i]
            wave=wave/(np.max(np.abs(wave))+1e-12)*.17
            fig.add_trace(go.Scatter(x=xwave,y=y0+wave,mode="lines",line=dict(color=color,width=1.5),
              hovertemplate=f"{label}<br>%{{x:.2f}} s<extra></extra>",showlegend=False))
        fig.add_trace(go.Scatter(x=[site[0]],y=[site[1]],mode="markers+text",text=[label],
          textposition="top center",textfont=dict(size=9,color=color),
          marker=dict(size=11,color=color,line=dict(color="white",width=1.5)),
          hovertemplate=f"Approximate source location: {label}<extra></extra>",showlegend=False))
        fig.add_annotation(x=-.25,y=y0+.12,text=label,font=dict(size=10,color=color),showarrow=False,xanchor="left")
    fig.add_annotation(x=-2.65,y=1.34,text="EEG cap · top view",font=dict(size=12,color="#263849"),showarrow=False)
    fig.add_annotation(x=2.45,y=1.08,text="Each colored lead points to its simulated source waveform",font=dict(size=12,color="#263849"),showarrow=False)
    fig.update_layout(template="plotly_white",height=245,margin=dict(l=5,r=5,t=30,b=5),showlegend=False,
      hovermode="closest",plot_bgcolor="white")
    fig.update_xaxes(visible=False,range=[-3.9,6.0],showgrid=False,zeroline=False)
    fig.update_yaxes(visible=False,range=[-1.25,1.5],showgrid=False,zeroline=False,scaleanchor="x",scaleratio=1)
    return fig


def objective(y,algo):
    return float(np.sum(core.negentropy_proxy(y) if algo=="FastICA" else core.standardized_logcosh(y)))


def init_model(z,algo,seed=37):
    rng=np.random.default_rng(seed);n=z.shape[0]
    w=core.symmetric_decorrelation(rng.normal(size=(n,n)) if algo=="FastICA" else np.eye(n)+.08*rng.normal(size=(n,n)))
    y=w@z
    return {"algorithm":algo,"W":w,"iteration":0,"history":[objective(y,algo)],"previous":y.copy(),"current":y.copy(),"deltas":[],"convergence_streak":0,"converged":False,"limit_reached":False,"solver_version":2}


def update_model(m,z,lr):
    if m.get("converged",False):return
    w=m["W"];algo=m["algorithm"];y=w@z;old=y.copy();n,ns=y.shape
    if algo=="FastICA":
        g=np.tanh(y);gp=1-g*g;new=(g@z.T)/ns-np.diag(gp.mean(axis=1))@w
        new=core.symmetric_decorrelation(new);delta=float(np.max(np.abs(np.abs(np.diag(new@w.T))-1)))
    else:
        centered=y-y.mean(axis=1,keepdims=True)
        kurt=np.mean(centered**4,axis=1)/(np.mean(centered**2,axis=1)**2+1e-12)-3
        signs=np.where(kurt>=0,1.0,-1.0)
        score=np.eye(n)-(signs[:,None]*(np.tanh(y)@y.T))/ns
        residual=float(np.linalg.norm((score-score.T)/2.0)/np.sqrt(w.size))
        new=core.symmetric_decorrelation(w+lr*(score@w));delta=float(np.linalg.norm(new-w)/np.sqrt(w.size))
    m["W"]=new;m["iteration"]+=1;m["previous"]=old;m["current"]=new@z
    m["history"].append(objective(m["current"],algo));m["deltas"].append(delta)
    if algo=="Infomax":
        m["residual"]=residual
        m["convergence_streak"]=m.get("convergence_streak",0)+1 if residual<1e-7 else 0
        m["converged"]=m["convergence_streak"]>=20
        m["limit_reached"]=False


def correlations(y,s):
    yy=(y-y.mean(1,keepdims=True))/(y.std(1,keepdims=True)+1e-12)
    ss=(s-s.mean(1,keepdims=True))/(s.std(1,keepdims=True)+1e-12)
    return yy@ss.T/yy.shape[1]


def ready(i):
    state=st.session_state.demo
    checks=["sources","mixed","filtered","whitened",None,"labels","cleaned"]
    if i==4:return "whitened" in state and "ica" in state and state["ica"]["iteration"]>0
    if i==5:return "labels" in state and "remove" in state["labels"]
    return checks[i] in state


def nav():
    labels=["1 · Sources","2 · Mix","3 · Filter","4 · Whiten","5 · ICA","6 · Identify","7 · Output"]
    bar=st.columns([1,3,1],gap="small")
    with bar[0]:
        if st.button("← Previous page",width="stretch",key="nav_back"):
            st.session_state.stage=max(st.session_state.stage-1,-1);st.rerun()
    with bar[1]:
        st.markdown(f"**{st.session_state.stage+1} / 7 · {STAGES[st.session_state.stage]}**")
    with bar[2]:
        if st.button("Next page →",type="primary",disabled=st.session_state.stage>=6,width="stretch",key="nav_next"):
            st.session_state.stage=min(st.session_state.stage+1,6);st.rerun()
    for i,(col,label) in enumerate(zip(st.columns(7,gap="small"),labels)):
        with col:
            if st.button(label,key=f"jump_page_{i}",width="stretch",
                         type="primary" if i==st.session_state.stage else "secondary"):
                st.session_state.stage=i;st.rerun()


st.session_state.stage=min(max(st.session_state.stage,-1),6)
if st.session_state.stage==-1:
    st.markdown('''<div style="text-align:center;padding:22vh 0 2rem">
      <h1 style="font-size:clamp(3rem,8vw,6rem);font-weight:700;color:#263849">ICA demo</h1>
      <p style="font-size:1rem;color:#687a99;margin-top:.8rem!important">by @manni</p>
    </div>''',unsafe_allow_html=True)
    _,start,_=st.columns([2,1,2])
    with start:
        if st.button("Start demo →",type="primary",width="stretch",key="start_demo"):
            st.session_state.stage=0;st.rerun()
    st.stop()
nav();step=st.session_state.stage
d=st.session_state.demo

# ── 1. Sources ─────────────────────────────────────────────────────────────
if step==0:
    controls,view=st.columns([.72,2.4],gap="small")
    with controls:
        st.subheader("Generate")
        secs=st.slider("Duration · s",4.,10.,6.,.5,key="src_secs")
        eye=st.slider("Blink amplitude",0.,3.,1.,.1,key="src_eye")
        emg=st.slider("Muscle amplitude",0.,3.,1.,.1,key="src_emg")
        run=st.button("▶ Run source generator",type="primary",width="stretch")
        st.caption("Output: S(t)")
    if run:
        t0,s0=core.make_sources(FS,secs,18);s0=s0.copy();s0[2]*=eye;s0[3]*=emg
        d["sources"]={"t":t0,"s":s0,"fs":FS};clear_after("sources")
        st.rerun()
    with view:
        st.subheader("Source signals and where EEG is recorded")
        st.caption("In a real recording, electrodes in an EEG cap pick up scalp voltage differences. This demo generates four hidden sources and mixes them into four example channels.")
        if "sources" in d:
            t=d["sources"]["t"];generated=d["sources"]["s"];empty=np.zeros_like(generated)
            sc=np.std(generated,axis=1)+1e-12
            before_after(t,empty,generated,NAMES,"Before · empty source buffer","After · generated signals",COLORS,220,sc)
        else:
            st.info("Press Run to generate the source waveforms; the empty buffer is shown until then.")
            t=np.arange(int(FS*secs))/FS
            empty=np.zeros((4,len(t)));flat_scale=np.ones(4)
            before_after(t,empty,empty,NAMES,"Before · empty buffer","After · run generation",COLORS,220,flat_scale)
        st.plotly_chart(cap_source_figure(t,d["sources"]["s"] if "sources" in d else None),width="stretch",config={"displayModeBar":False})

# ── 2. Mixing ──────────────────────────────────────────────────────────────
elif step==1:
    if "sources" not in d:st.info("Run Sources first.")
    else:
        controls,view=st.columns([.72,2.4],gap="small")
        with controls:
            st.subheader("Mixing inputs")
            mat=st.data_editor(BASE_MIX,num_rows="fixed",width="stretch",key="mix_matrix")
            line=st.slider("Line noise · 50 Hz",0.,.8,.23,.01,key="mix_line")
            noise=st.slider("Sensor noise",0.,.25,.06,.01,key="mix_noise")
            run=st.button("▶ Run mixing",type="primary",width="stretch")
            st.caption("X = A·S + noise")
        if run:
            a=np.asarray(mat,float)
            if a.shape!=(4,4) or abs(np.linalg.det(a))<1e-5:st.error("A must be invertible (4 × 4).")
            else:
                t=d["sources"]["t"];s=d["sources"]["s"];rng=np.random.default_rng(24)
                mains=np.sin(2*np.pi*50*t)[None,:];drift=.35*np.sin(2*np.pi*.25*t+.4)[None,:]
                x=a@s+line*mains*np.array([[1.],[.7],[.45],[.8]])+drift*np.array([[.7],[.4],[1.],[.5]])+noise*rng.standard_normal((4,len(t)))
                d["mixed"]={"x":x,"A":a,"line":line,"noise":noise};clear_after("mixed")
                st.rerun()
        with view:
            st.subheader("Sources → sensor mixtures")
            source=d["sources"]["s"]
            mixed=d["mixed"]["x"] if "mixed" in d else np.zeros((4,source.shape[1]))
            source_scale=np.std(source,axis=1)+1e-12
            before_after(d["sources"]["t"],source,mixed,
                ["Brain α","Brain θ","Eye","Muscle"],"Input · generated sources","Output · sensor mixtures",["#4A4E8A","#687A99","#2E6F95","#A45A2A"],310,source_scale,[f"Channel {i+1}" for i in range(4)])
            if "mixed" in d:
                with st.expander("Calculated matrices and sample values"):
                    st.write("X = A @ S + line noise + drift + sensor noise")
                    x,y=st.columns(2);x.dataframe(np.round(d["mixed"]["A"],3),hide_index=True);y.dataframe(np.round(d["mixed"]["x"][:,:6],3),hide_index=True)
            else:st.caption("The previous step's source output is already loaded as input. Run mixing to populate the output.")

# ── 3. Filtering ───────────────────────────────────────────────────────────
elif step==2:
    if "mixed" not in d:st.info("Run Mix first.")
    else:
        controls,view=st.columns([.72,2.4],gap="small")
        with controls:
            st.subheader("Filter settings")
            low=st.slider("High-pass · Hz",.2,5.,1.,.1,key="f_low")
            high=st.slider("Low-pass · Hz",20,100,80,5,key="f_high")
            notch=st.toggle("50 Hz notch",True,key="f_notch")
            run=st.button("▶ Run preprocessing",type="primary",width="stretch")
            st.caption("Butterworth · zero phase")
        if run:
            if high<=low:st.error("Upper cutoff must be higher than lower cutoff.")
            else:
                x=d["mixed"]["x"];x=x-x.mean(1,keepdims=True)
                sos=signal.butter(4,[low,high],btype="bandpass",fs=FS,output="sos");xf=signal.sosfiltfilt(sos,x,axis=1)
                if notch:
                    b,a=signal.iirnotch(50,30,fs=FS);xf=signal.filtfilt(b,a,xf,axis=1)
                d["filtered"]={"x":xf,"low":low,"high":high,"notch":notch};clear_after("filtered")
                st.rerun()
        with view:
            st.subheader("Mixed → filtered · same channel scale")
            mixed=d["mixed"]["x"];filtered=d["filtered"]["x"] if "filtered" in d else np.zeros_like(mixed)
            sc=np.std(mixed,axis=1)+1e-12
            before_after(d["sources"]["t"],mixed,filtered,[f"Ch {i+1}" for i in range(4)],"Input · mixed EEG","Output · filtered EEG",["#7B8997"]*4,310,sc)
            if "filtered" in d:
                st.caption(f"Applied {d['filtered']['low']:g}–{d['filtered']['high']:g} Hz; notch={d['filtered']['notch']}. Blink retained for ICA.")
            else:st.caption("Mixed EEG from the previous step is loaded as input. Run preprocessing to populate the output.")

# ── 4. Whitening ───────────────────────────────────────────────────────────
elif step==3:
    if "filtered" not in d:st.info("Run Filter first.")
    else:
        controls,view=st.columns([.72,2.4],gap="small")
        with controls:
            st.subheader("Whitening settings")
            rank=st.slider("PCA dimensions",1,4,4,key="pca_rank")
            run=st.button("▶ Run eigendecomposition + whitening",type="primary",width="stretch")
            st.caption("Covariance → eigenvectors → V X")
        if run:
            x=d["filtered"]["x"];cov=np.cov(x);vals,vecs=np.linalg.eigh(cov);idx=np.argsort(vals)[::-1];vals=vals[idx];vecs=vecs[:,idx]
            v=vecs[:,:rank].T/np.sqrt(vals[:rank,None]);z=v@x
            d["whitened"]={"z":z,"V":v,"eigvals":vals,"cov_before":cov,"cov_after":np.cov(z),"rank":rank};clear_after("whitened")
            st.rerun()
        with view:
            st.subheader("Filtered channels → whitened signals")
            before=d["filtered"]["x"];sc=np.std(before,axis=1)+1e-12
            after=d["whitened"]["z"] if "whitened" in d else np.zeros((int(st.session_state.get("pca_rank",4)),before.shape[1]))
            after_names=[f"PC {i+1}" for i in range(after.shape[0])]
            before_after(d["sources"]["t"],before,after,[f"Ch {i+1}" for i in range(4)],"Input · filtered channels","Output · whitened PCs",["#7B8997"]*4,310,sc,after_names)
            st.caption("Filtered output from the previous step is loaded as input. Run whitening to calculate the principal components.")
            if "whitened" in d:
                with st.expander("Eigenvalues, whitening matrix V, and covariance before/after"):
                    a,b=st.columns(2);a.dataframe(np.round(d["whitened"]["eigvals"],4),hide_index=True);b.dataframe(np.round(d["whitened"]["V"],4),hide_index=True)
                    a,b=st.columns(2);a.dataframe(np.round(d["whitened"]["cov_before"],3),hide_index=True);b.dataframe(np.round(d["whitened"]["cov_after"],3),hide_index=True)

# ── 5. ICA updates ─────────────────────────────────────────────────────────
elif step==4:
    if "whitened" not in d:st.info("Run Whiten first.")
    else:
        controls,view=st.columns([.72,2.4],gap="small")
        with controls:
            st.subheader("ICA update")
            algo=st.radio("Method",["FastICA","Infomax"],horizontal=True,key="ica_method")
            lr=st.number_input("Infomax η",.001,.1,.08,.005,format="%.3f",key="infomax_eta_extended")
            model=d.get("ica")
            if model and model["algorithm"]=="Infomax" and model.get("solver_version")!=2:
                d.pop("ica",None);clear_after("whitened");model=None
                st.info("Infomax solver updated. Initialize W again to start the corrected algorithm.")
            if model and model["algorithm"]!=algo:st.warning("Reinitialize after changing method.")
            if st.button("⟳ Initialize W",width="stretch"):
                d["ica"]=init_model(d["whitened"]["z"],algo);clear_after("ica");st.rerun()
            model=d.get("ica")
            if model and model["algorithm"]==algo:
                x,y=st.columns(2)
                with x:
                    if st.button("▶ One update",type="primary",width="stretch"):
                        update_model(model,d["whitened"]["z"],lr);clear_after("ica");st.rerun()
                with y:
                    if st.button("▶▶ Ten",width="stretch"):
                        for _ in range(10):update_model(model,d["whitened"]["z"],lr)
                        clear_after("ica");st.rerun()
                if algo=="Infomax":
                    if st.button("⏩ Run to convergence",width="stretch",disabled=model.get("converged",False)):
                        for _ in range(5000):
                            update_model(model,d["whitened"]["z"],lr)
                            if model["converged"]:break
                        model["limit_reached"]=not model["converged"]
                        clear_after("ica");st.rerun()
                st.metric("Updates" if model.get("converged") else "Update",model["iteration"])
                if model["deltas"]:st.caption(f"ΔW this run: {model['deltas'][-1]:.4g}")
                if algo=="Infomax":
                    if "residual" in model:st.caption(f"Gradient residual (independent of η): {model['residual']:.3g}")
                    if model.get("converged"):
                        st.success(f"Stationary after {model['iteration']} updates (gradient residual < 1e−7 for 20 updates).")
                    elif model.get("limit_reached"):
                        st.warning("Iteration limit reached; convergence was not established. Check the gradient residual and component diagnostics.")
                    else:
                        st.caption("Extended Infomax handles sub- and super-Gaussian components. ‘Run to convergence’ runs at most 5,000 updates per click.")
                    if model.get("converged"):
                        validation=correlations(model["current"],d["sources"]["s"])
                        rows,cols=core.linear_sum_assignment(-np.abs(validation))
                        st.caption(f"Known-source validation (simulation only): weakest matched |r| = {np.min(np.abs(validation[rows,cols])):.3f}.")
            else:st.caption("Initialize W to start.")
        with view:
            st.subheader("Components before → after this update")
            model=d.get("ica")
            if model and model["algorithm"]==algo:
                z=d["whitened"]["z"];t=d["sources"]["t"];before=model["previous"];after=model["W"]@z
                sc=np.std(before,axis=1)+1e-12
                before_after(t,before,after,[f"IC{i+1}" for i in range(len(after))],"Before update","After update",COLORS,270,sc)
                hist=model["history"];fig=go.Figure(go.Scatter(x=np.arange(len(hist)),y=hist,mode="lines+markers",line=dict(color="#A45A2A",width=2),marker=dict(size=5)))
                fig.update_layout(template="plotly_white",height=150,title=dict(text=f"{algo} contrast monitor · update 0 → {model['iteration']}",font=dict(size=12),x=.02),margin=dict(l=38,r=10,t=32,b=25),showlegend=False)
                fig.update_xaxes(title="Update",title_font=dict(size=9),tickfont=dict(size=8));fig.update_yaxes(title="Contrast",title_font=dict(size=9),tickfont=dict(size=8))
                st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})
                if algo=="Infomax":
                    with st.expander("Synthetic separation check (known sources)"):
                        corr=correlations(model["current"],d["sources"]["s"])
                        rows,cols=core.linear_sum_assignment(-np.abs(corr))
                        scores=np.abs(corr[rows,cols])
                        st.write("Best absolute IC-to-source correlations; this validation is available only because this demo generated the hidden sources.")
                        st.dataframe({"Independent component":[f"IC {int(i)+1}" for i in rows],"Matched source":[core.NAMES[int(j)] for j in cols],"|r|":np.round(scores,3)},hide_index=True)
                with st.expander("Current W and update equation"):
                    st.dataframe(np.round(model["W"],4),hide_index=True)
                    st.latex(r"w^+=E[z\\tanh(w^Tz)]-E[1-\\tanh^2(w^Tz)]w")
                    st.latex(r"W^+=\operatorname{decorrelate}\!\left(W+\eta[I-D\tanh(Y)Y^T/N]W\right),\quad D_{ii}=\operatorname{sign}(\operatorname{kurtosis}(y_i))")
            else:
                st.caption("Input from the previous step · whitened signals. Initialize W to populate the ICA output.")
                z=d["whitened"]["z"];blank=np.zeros_like(z)
                before_after(d["sources"]["t"],z,blank,[f"PC {i+1}" for i in range(z.shape[0])],
                    "Input · whitened data","Output · awaiting ICA",["#64869A"]*z.shape[0],270,
                    np.std(z,axis=1)+1e-12,[f"IC {i+1}" for i in range(z.shape[0])])

# ── 6. Component diagnosis ────────────────────────────────────────────────
elif step==5:
    if "ica" not in d or d["ica"]["iteration"]<1:
        st.info("Run ICA first. The previous step's whitened signals are shown as input.")
        if "whitened" in d:
            z=d["whitened"]["z"];blank=np.zeros_like(z)
            before_after(d["sources"]["t"],z,blank,[f"PC {i+1}" for i in range(z.shape[0])],
                "Input · whitened signals","Output · awaiting ICA",["#64869A"]*z.shape[0],270,
                np.std(z,axis=1)+1e-12,[f"IC {i+1}" for i in range(z.shape[0])])
    else:
        model=d["ica"];z=d["whitened"]["z"];y=model["W"]@z;s=d["sources"]["s"];t=d["sources"]["t"]
        controls,view=st.columns([.72,2.4],gap="small")
        with controls:
            st.subheader("Component check")
            pick=st.selectbox("Inspect IC",range(y.shape[0]),format_func=lambda i:f"IC {i+1}")
            run=st.button("▶ Calculate diagnostics",type="primary",width="stretch")
            st.caption("Map · time · spectrum")
        if run:
            corr=correlations(y,s);a_est=np.linalg.pinv(model["W"]@d["whitened"]["V"])
            default=[]
            for i in range(y.shape[0]):
                j=int(np.argmax(np.abs(corr[i])))
                if NAMES[j] in ("Eye blink","Muscle burst"):default.append(i)
            d["labels"]={"correlation":corr,"raw_y":y.copy(),"y":y.copy(),"A":a_est,"remove":default};d.pop("cleaned",None)
            st.session_state.demo=d.copy()
            st.rerun()
        with view:
            st.subheader("Unlabeled ICs → diagnosed component view")
            if "labels" in d:
                lab=d["labels"];corr=lab["correlation"];raw_y=lab["raw_y"]
                display,_,order=core.match_components(raw_y,s)
                source_for_ic=np.full(raw_y.shape[0],-1,dtype=int)
                for source_index,raw_index in enumerate(order):source_for_ic[int(raw_index)]=source_index
                raw_colors=[COLORS[int(source_for_ic[i])] for i in range(raw_y.shape[0])]
                before_after(t,raw_y,display,[f"IC{i+1}" for i in range(len(raw_y))],"Before · raw ICA order","After · matched for display",raw_colors,250,
                    np.std(raw_y,axis=1)+1e-12,["Brain α","Brain θ","Eye blink","Muscle burst"][:len(display)],COLORS)
                j=int(np.argmax(np.abs(corr[pick])));score=abs(corr[pick,j])
                st.caption(f"IC {pick+1} simulation hint: {NAMES[j]} · |r|={score:.2f} · color identifies this matched source; remove selection is manual.")
                aa,bb=st.columns(2)
                with aa:
                    fig=go.Figure(go.Bar(x=[f"Ch {i+1}" for i in range(4)],y=lab["A"][:,pick],marker_color=raw_colors[pick]))
                    fig.update_layout(template="plotly_white",height=180,title=dict(text="Sensor projection",font=dict(size=12),x=.02),margin=dict(l=25,r=5,t=28,b=22),showlegend=False)
                    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})
                with bb:
                    f,power=signal.welch(lab["y"][pick],fs=FS,nperseg=min(512,lab["y"].shape[1]))
                    fig=go.Figure(go.Scatter(x=f,y=10*np.log10(power+1e-15),mode="lines",line=dict(color=raw_colors[pick],width=1.6)))
                    fig.update_layout(template="plotly_white",height=180,title=dict(text="Power spectrum",font=dict(size=12),x=.02),margin=dict(l=30,r=5,t=28,b=22),showlegend=False)
                    fig.update_xaxes(range=[0,100],title="Hz",title_font=dict(size=9));fig.update_yaxes(title="dB",title_font=dict(size=9))
                    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})
                removed=st.multiselect("Artifact ICs to remove",range(y.shape[0]),default=lab["remove"],format_func=lambda i:f"IC {i+1}",key="remove_ics")
                if st.button("✓ Save selection",width="stretch"):
                    lab["remove"]=list(removed);d.pop("cleaned",None);st.session_state.demo=d.copy();st.rerun()
            else:
                blank=np.zeros((1,y.shape[1]))
                before_after(t,y,blank,[f"IC {i+1}" for i in range(y.shape[0])],
                    "Input · separated ICs","Output · awaiting diagnostics",COLORS,250,
                    np.std(y,axis=1)+1e-12,["Selected IC"])
                st.caption("ICA components from the previous step are loaded as input. Run diagnostics to populate the selected-component view.")

# ── 7. Reconstruction ─────────────────────────────────────────────────────
else:
    if "labels" not in d:
        st.info("Run component diagnostics first. The filtered EEG from the earlier pipeline step is shown as input.")
        if "filtered" in d:
            x=d["filtered"]["x"];blank=np.zeros_like(x);scale=np.std(x,axis=1)+1e-12
            before_after(d["sources"]["t"],x,blank,[f"Ch {i+1}" for i in range(4)],
                "Input · filtered EEG","Output · awaiting reconstruction",["#778795"]*4,320,scale)
    else:
        controls,view=st.columns([.72,2.4],gap="small")
        with controls:
            st.subheader("Removal")
            removed=d["labels"].get("remove",[])
            st.write("ICs: "+(", ".join(f"{i+1}" for i in removed) if removed else "none"))
            run=st.button("▶ Zero ICs + back-project",type="primary",width="stretch")
            st.caption("Set selected activations to zero; apply A.")
        if run:
            lab=d["labels"];y=lab["y"].copy();keep=np.ones(y.shape[0]);keep[removed]=0
            d["cleaned"]={"x":lab["A"]@(y*keep[:,None]),"keep":keep};d.pop("cleaned_run",None)
            st.session_state.demo=d.copy()
            st.rerun()
        with view:
            st.subheader("Filtered EEG → reconstructed EEG · same scale")
            if "cleaned" in d:
                x=d["filtered"]["x"];out=d["cleaned"]["x"];scale=np.std(x,axis=1)+1e-12
                before_after(d["sources"]["t"],x,out,[f"Ch {i+1}" for i in range(4)],"Before · filtered EEG","After · reconstructed EEG",["#778795"]*4,320,scale)
                with st.expander("Calculated mixing matrix, component mask, and output samples"):
                    st.dataframe(np.round(d["labels"]["A"],4),hide_index=True)
                    st.dataframe(np.diag(d["cleaned"]["keep"]),hide_index=True)
                    st.dataframe(np.round(out[:,:8],4),hide_index=True)
            else:st.info("Press Run to apply the selected component mask and calculate reconstructed output.")

