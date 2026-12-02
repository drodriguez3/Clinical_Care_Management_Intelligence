import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,brier_score_loss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURES=['age','prior_admissions','prior_ed','comorbidities','length_of_stay','followup_booked']
def build(n=250000):
 r=np.random.default_rng(42); day=np.sort(r.integers(0,731,n)); d=pd.DataFrame({'date':pd.Timestamp('2023-01-01')+pd.to_timedelta(day,unit='D'),'patient_id':r.integers(1,50001,n),'facility':r.choice([f'Facility {i}' for i in range(1,6)],n),'department':r.choice(['Cardiology','Medicine','Surgery','Neurology','Oncology','Pulmonary','Orthopedics','Renal','Endocrine','Geriatrics','GI','Urology'],n),'age':r.integers(18,95,n),'prior_admissions':r.poisson(1.1,n),'prior_ed':r.poisson(1.5,n),'comorbidities':r.poisson(2,n),'length_of_stay':1+r.poisson(4,n),'followup_booked':r.binomial(1,.72,n)})
 z=.018*(d.age-55)+.43*d.prior_admissions+.28*d.comorbidities+.13*d.length_of_stay-.65*d.followup_booked
 for target,logit in [('readmission',-3.4+z),('ed_return',-3.2+.65*z+.48*d.prior_ed)]: d[target]=r.binomial(1,1/(1+np.exp(-logit)))
 train=day<518; test=day>=548; metrics={}
 for target in ['readmission','ed_return']:
  model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)); model.fit(d.loc[train,FEATURES],d.loc[train,target]); p=model.predict_proba(d.loc[test,FEATURES])[:,1]; d.loc[test,target+'_risk']=p; y=d.loc[test,target]; metrics[target]={'AUC':roc_auc_score(y,p),'Brier':brier_score_loss(y,p),'Baseline Brier':brier_score_loss(y,np.full(len(y),d.loc[train,target].mean())),'Training':int(train.sum()),'Test':int(test.sum())}
 return d,metrics
DOCS={'Discharge coordination':'Illustrative workflow: confirm discharge summary, responsible coordinator and follow-up appointment before closing the transition task.','Follow-up outreach':'Illustrative workflow: record contact attempts, preferred contact channel and unresolved scheduling barriers.','Medication reconciliation':'Illustrative workflow: route medication discrepancies to a qualified clinician for review.','Risk review':'Illustrative workflow: care managers review model flags with clinical context; scores never determine eligibility or treatment.','ED return review':'Illustrative workflow: review return-visit patterns by department and route operational issues to the appropriate team.','Data governance':'Illustrative workflow: apply least privilege, masking, audit logging and approved retention rules.','Quality reporting':'Illustrative workflow: validate denominator, observation window and encounter definitions before reporting.','Escalation':'Illustrative workflow: direct clinical concerns to licensed clinical staff using approved escalation procedures.','Referral coordination':'Illustrative workflow: document referral status and coordinate unresolved appointments.','Patient access':'Illustrative workflow: identify scheduling and transportation barriers without penalizing patients.','Model monitoring':'Illustrative workflow: monitor calibration, drift and subgroup performance before operational use.','Care transition handoff':'Illustrative workflow: assign ownership and document open transition tasks.','Privacy':'Illustrative workflow: use minimum necessary information and authorized access.','Capacity planning':'Illustrative workflow: aggregate anticipated outreach workload for staffing review.','Outcome validation':'Illustrative workflow: evaluate interventions prospectively with clinical oversight.'}
def search(q):
 titles=list(DOCS); v=TfidfVectorizer(stop_words='english'); x=v.fit_transform([t+' '+DOCS[t] for t in titles]); s=cosine_similarity(v.transform([q]),x)[0]; return [(titles[i],DOCS[titles[i]],float(s[i])) for i in np.argsort(s)[::-1][:3] if s[i]>0]
def analytics(d,q):
 q=q.lower(); group='department' if 'department' in q else 'facility' if 'facility' in q or 'hospital' in q else 'month' if 'month' in q or 'trend' in q else None
 if group is None:return None
 a=d.assign(month=d.date.dt.to_period('M').astype(str)); return a.groupby(group).agg(encounters=('patient_id','size'),readmission_rate=('readmission','mean'),ed_return_rate=('ed_return','mean'),followup_booking_rate=('followup_booked','mean')).reset_index()
