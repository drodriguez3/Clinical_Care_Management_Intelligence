import streamlit as st
import pandas as pd
from engine import build,search,analytics
st.set_page_config(page_title='IronGate | Care Management',layout='wide')
@st.cache_data
def load():return build()
d,m=load()
st.title('Clinical Care Management Intelligence')
st.caption('Prepared for Scripps Health | IronGate Data Solutions LLC | Independent synthetic demonstration')
st.info('Synthetic data only. Simulated Cortex capabilities; not a clinical decision system or affiliated Scripps product.')
page=st.sidebar.radio('Explore',['Executive Overview','Ask Your Data','Ask Your Knowledge','Predictive Intelligence','AI Care Management Copilot','Technology & Value'])
f=st.sidebar.multiselect('Facilities',sorted(d.facility.unique()),default=sorted(d.facility.unique())); a=d[d.facility.isin(f)]
if a.empty:st.warning('Select at least one facility.');st.stop()
def show_search(q):
 hits=search(q)
 if not hits:st.warning('No matching fictional guidance found.')
 for title,body,score in hits:st.markdown(f'**{title}** — {body} (similarity {score:.2f})')
def show_data(q):
 result=analytics(a,q)
 if result is None:st.warning('Supported questions include readmissions by department, facility or month.')
 else:st.dataframe(result,use_container_width=True,hide_index=True)
if page=='Executive Overview':
 for c,(label,value) in zip(st.columns(4),[('Encounters',f'{len(a):,}'),('30-day readmission',f'{a.readmission.mean():.1%}'),('30-day ED return',f'{a.ed_return.mean():.1%}'),('Follow-up booked',f'{a.followup_booked.mean():.1%}')]):c.metric(label,value)
 st.line_chart(a.groupby(a.date.dt.to_period('M').astype(str))[['readmission','ed_return']].mean());st.dataframe(analytics(a,'department'),hide_index=True)
elif page=='Ask Your Data':
 q=st.text_input('Ask a supported analytics question','Readmission rates by department');show_data(q)
elif page=='Ask Your Knowledge':show_search(st.text_input('Search fictional workflow documents','discharge follow-up'))
elif page=='Predictive Intelligence':
 st.dataframe(pd.DataFrame(m).T); target=st.selectbox('Outcome',['readmission','ed_return']); threshold=st.slider('Illustrative review threshold',0.,1.,.35); risk=target+'_risk'; queue=a[a[risk]>=threshold].sort_values(risk,ascending=False);st.metric('Held-out encounters flagged',len(queue));st.dataframe(queue[['patient_id','date','facility','department',risk]].head(100),hide_index=True)
elif page=='AI Care Management Copilot':
 q=st.text_input('Analytics question','Readmission by department');show_data(q);show_search(st.text_input('Operational knowledge question','risk review follow-up'));st.write('Held-out review workload:',int((a.readmission_risk>=.35).sum()));st.caption('Deterministic orchestration, not a live LLM agent.')
else:
 st.header('Bring AI to your data. Not your data to AI.')
 st.write('Save time. Reduce costs. Minimize security risks.');st.table(pd.DataFrame({'Demo':['Structured analytics','TF-IDF retrieval','Logistic regression','Combined workflow','Interface'],'Proposed Snowflake':['Cortex Analyst','Cortex Search','Snowpark ML','Cortex Agents','Streamlit in Snowflake']})); n=st.number_input('Annual discharges',min_value=0,value=50000); rate=st.slider('Readmission rate',0.,1.,.15); reduction=st.slider('Assumed relative reduction',0.,1.,.10); cost=st.number_input('Illustrative net value per avoided readmission',min_value=0,value=2000);st.metric('Illustrative gross annual value',f'${n*rate*reduction*cost:,.0f}');st.caption('Scenario only; not validated savings. Requires clinical validation and governance.')
