"""Nov 27–28 Data/NLP work. Run python -m src.data_nlp from project root."""
import json, re, hashlib
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from src.train import ROOT, SEED, TFIDF_CONFIG, LR_CONFIG, preprocess_text
OUT = ROOT / 'reports/data_nlp'
NAMES = ['words','characters','mean_word_length','exclamations','questions','quotes','negations','hedges','intensifiers']
class LinguisticFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        rows = []
        for text in X:
            words = re.findall(r'\b\w+\b', text.lower())
            c = Counter(words)
            rows.append([len(words),len(text),np.mean([len(w) for w in words]) if words else 0,text.count('!'),text.count('?'),sum(text.count(q) for q in '"“”'),sum(c[w] for w in ['no','not','never','none'])+len(re.findall(r"n['’]t\b",text)),sum(c[w] for w in ['may','might','perhaps','possibly','apparently','seems']),sum(c[w] for w in ['very','extremely','clearly','absolutely','totally','utterly'])])
        return np.array(rows,dtype=float)

def leakage_safe_groups(df):
    """Merge article groups connected by identical normalized sentences."""
    parent = {link: link for link in df.news_link.unique()}
    def root(link):
        while parent[link] != link:
            parent[link] = parent[parent[link]]
            link = parent[link]
        return link
    for _, rows in df.groupby('model_text', sort=False):
        links = rows.news_link.unique()
        for link in links[1:]:
            parent[root(link)] = root(links[0])
    return df.news_link.map(root)


def audit(train,test,clean,folds):
    def overlap(a,b,col): return len(set(a[col]) & set(b[col]))
    result = {'shared_article_ids':overlap(train,test,'news_link'),'shared_normalized_sentences':overlap(train,test,'model_text'),'datasets':{},'cv_folds':[]}
    for name,df in [('train',train),('test',test),('babe_clean',clean)]:
        result['datasets'][name]={'rows':len(df),'article_ids':int(df.news_link.nunique()),'unknown_article_ids':int(df.news_link.str.startswith('unknown_link_').sum()),'duplicate_normalized_rows':int(df.model_text.duplicated().sum()),'conflicting_text_labels':int((df.groupby('model_text').label.nunique()>1).sum()),'preprocessing_mismatches':int((df.original_text.map(preprocess_text)!=df.model_text).sum()),'label_mapping_mismatches':int((df.label_bias.map({'Biased':1,'Non-biased':0})!=df.label).sum()),'missing_required_cells':int(df[['original_text','model_text','label','news_link']].isna().sum().sum()),'empty_model_text':int(df.model_text.str.strip().eq('').sum()),'sha256':hashlib.sha256((ROOT/'data'/f'{name}.csv').read_bytes()).hexdigest()}
    result['split_reconstructs_clean']=Counter(pd.concat([train,test]).itertuples(index=False,name=None))==Counter(clean.itertuples(index=False,name=None))
    for i,(a,b) in enumerate(folds,1):
        result['cv_folds'].append({'fold':i,'shared_article_ids':overlap(train.iloc[a],train.iloc[b],'news_link'),'shared_normalized_sentences':overlap(train.iloc[a],train.iloc[b],'model_text')})
    result['limitations']=['Unknown article IDs are synthetic; actual source separation cannot be verified.','Exact overlap checks do not detect paraphrases or URL aliases.','Existing duplicate rows retained to preserve the locked split.']
    return result

def eda(train):
    df=train.assign(class_name=train.label.map({0:'Non-biased',1:'Biased'}),words=train.model_text.str.findall(r'\b\w+\b').str.len())
    def save(ax,name):
        ax.figure.tight_layout(); ax.figure.savefig(OUT/f'{name}.png',dpi=160); plt.close(ax.figure)
    counts=df.class_name.value_counts(); counts.to_csv(OUT/'class_balance.csv'); save(counts.plot.bar(rot=0,title='Training class balance',ylabel='Sentences'),'class_balance')
    for col in ['topic','outlet']:
        tab=pd.crosstab(df[col],df.class_name); tab.to_csv(OUT/f'{col}_counts.csv'); tab=tab.loc[tab.sum(axis=1).sort_values().index]; save(tab.plot.barh(stacked=True,figsize=(10,8),title=f'Training distribution by {col}',xlabel='Sentences'),f'{col}_distribution')
    ax=df[df.label==0].words.plot.hist(bins=30,alpha=.5,label='Non-biased'); df[df.label==1].words.plot.hist(bins=30,alpha=.5,label='Biased',ax=ax); ax.legend(); ax.set_xlabel('Words per sentence'); ax.set_title('Training sentence length'); save(ax,'sentence_length')
    df.groupby('class_name').words.describe().to_csv(OUT/'sentence_length_stats.csv')
    features=pd.DataFrame(LinguisticFeatures().transform(train.model_text),columns=NAMES).assign(class_name=df.class_name)
    means=features.groupby('class_name').mean(); means.to_csv(OUT/'linguistic_feature_means.csv'); save(means[NAMES[3:]].T.plot.bar(figsize=(9,5),title='Mean linguistic counts per training sentence'),'linguistic_counts')

def trials(train,folds):
    def linguistic(): return Pipeline([('counts',LinguisticFeatures()),('scale',StandardScaler(with_mean=False))])
    variants={'tfidf_only':TfidfVectorizer(**TFIDF_CONFIG),'linguistic_only':linguistic(),'tfidf_plus_linguistic':FeatureUnion([('tfidf',TfidfVectorizer(**TFIDF_CONFIG)),('linguistic',linguistic())])}
    rows=[]
    for name,features in variants.items():
        pipe=Pipeline([('features',features),('classifier',LogisticRegression(**LR_CONFIG))])
        scores=cross_validate(pipe,train.model_text,train.label,cv=folds,scoring=['f1_macro','accuracy'],error_score='raise')
        for i,(f,a) in enumerate(zip(scores['test_f1_macro'],scores['test_accuracy']),1): rows.append({'variant':name,'fold':i,'macro_f1':f,'accuracy':a})
    scores=pd.DataFrame(rows); scores.to_csv(OUT/'feature_trial_folds.csv',index=False)
    summary=scores.groupby('variant',sort=False).agg(macro_f1=('macro_f1','mean'),accuracy=('accuracy','mean'),macro_f1_std=('macro_f1',lambda x:x.std(ddof=0))).reset_index(); summary.to_csv(OUT/'feature_trial_summary.csv',index=False); return summary

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train,test,clean=[pd.read_csv(ROOT/'data'/f'{n}.csv') for n in ['train','test','babe_clean']]
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(train.model_text,train.label,train.news_link))
    result=audit(train,test,clean,folds); (OUT/'leakage_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    eda(train); summary=trials(train,folds)
    # Preserve the historical folds for comparison, then repeat using safer folds.
    groups=leakage_safe_groups(train)
    safe_folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(train.model_text,train.label,groups))
    safe_audit=audit(train,test,clean,safe_folds)
    assert all(f['shared_article_ids']==0 and f['shared_normalized_sentences']==0 for f in safe_audit['cv_folds'])
    (OUT/'safe_cv_audit.json').write_text(json.dumps(safe_audit['cv_folds'],indent=2),encoding='utf-8')
    for n in ['feature_trial_folds.csv','feature_trial_summary.csv']:
        (OUT/n).replace(OUT/('original_cv_'+n))
    summary=trials(train,safe_folds)
    pd.DataFrame({'train_row':range(len(train)), 'cv_group':groups}).to_csv(OUT/'safe_cv_groups.csv',index=False)
    duplicates=train[train.model_text.duplicated(keep=False)][['model_text','news_link','label']]
    duplicates.to_csv(OUT/'duplicate_training_rows.csv',index=False)
    (OUT/'tfidf_config.json').write_text(json.dumps({'configuration':TFIDF_CONFIG,'status':'frozen starting config for Member 2 tuning','input':'model_text','preprocessing':'src.train.preprocess_text','fit_scope':'training folds only','seed':SEED,'recommended_cv_groups':'src.data_nlp.leakage_safe_groups(train)','extra_features':'experimental; retain TF-IDF-only starting baseline unless later tuning supports change'},indent=2),encoding='utf-8')
    samples=[('neutral','The council voted on the proposal on Tuesday.'),('loaded','The utterly reckless proposal is a disgrace!'),('hedged','The proposal may possibly affect the budget.'),('negation','The report does not confirm the claim.'),('formatting','  The <b>COUNCIL</b>   met on Tuesday.  '),('quotation','The minister said, “The plan is ready.”'),('mixed','The bill passed by 20 votes, but critics called it disastrous.')]
    pd.DataFrame([{'case':case,'raw_text':s,'model_text':preprocess_text(s)} for case,s in samples]).to_csv(OUT/'demo_test_texts.csv',index=False)
    print(summary.to_string(index=False)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
