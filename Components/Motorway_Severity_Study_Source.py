# %% [markdown]
# # Beyond random splits: casualty-severity transfer between motorways
# **MajorProject · fresh study notebook · UK STATS19 2021–2025**
#
# This notebook predicts **KSI (killed or seriously injured) versus Slight**, one row per recorded casualty.
# It is a **retrospective classification study**, not a system that predicts collisions or provides validated emergency triage.
# We compare Logistic Regression, Random Forest, XGBoost and CatBoost with a dummy baseline on **M1, M4, M6 and M25**.
# The research question is whether and how performance changes on an unseen motorway; a performance drop is **not assumed**.
#
# **How to use this notebook**
# 1. Open it from the project folder using `Open_Notebook.cmd` (or choose this folder's `.venv` interpreter in VS Code).
# 2. Read the configuration below. The supplied run uses every eligible casualty and a compact, documented tuning search.
# 3. Choose **Kernel → Restart Kernel and Run All Cells**. Training takes longer than the descriptive plots.
# 4. Read the explanations below each stage. Outputs are embedded here and exported to a new folder under `outputs/`.
# 5. Changing features, metrics or tuning after seeing test results makes later analyses exploratory; record that change.
#
# **Experiments**
# - Primary: leave one whole motorway out (LOMO), rotating over all four roads.
# - Prespecified feature comparison: 29 core predictors versus those 29 plus eight collision-circumstance predictors.
# - Grouped random benchmark: one pooled split keeping whole collisions together (descriptive comparator).
# - Controlled companion: compare external-road and mixed-road training on **identical test casualties**, with the same model settings and number of training collisions.
# - SHAP: CatBoost core models were chosen for explanation **before** looking at test performance.
#
# Read the final limitations before using figures in a manuscript. The outputs are evidence from this run, not a publication guarantee.

# %% [markdown]
# ## 1. Imports, folders and a reproducible configuration
# The raw CSV, XLSX and DOCX inputs are read only. This notebook creates a new timestamped results directory on every run.
# The environment is isolated in `.venv`; no automatic package installation happens inside the notebook.
# The saved `requirements-lock.txt`, input hashes, split membership and selected settings document the actual run.

# %%
from pathlib import Path
from datetime import datetime, timezone
import calendar, hashlib, importlib.metadata, json, os, platform, re, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import seaborn as sns
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
    balanced_accuracy_score, precision_score, recall_score, brier_score_loss,
    precision_recall_curve, roc_curve, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.calibration import calibration_curve
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from catboost import CatBoostClassifier, Pool
import shap
import joblib
from IPython.display import display, Markdown

try:
    get_ipython().run_line_magic('matplotlib', 'inline')
except NameError:
    pass

ROOT = Path.cwd().resolve()
if not (ROOT / 'dft-road-casualty-statistics-collision-last-5-years.csv').exists():
    ROOT = Path(r'D:\JECRC\Sem7\codexMajorProject')
assert ROOT.is_dir(), f'Project folder not found: {ROOT}'
FILES = {
    'collision': ROOT / 'dft-road-casualty-statistics-collision-last-5-years.csv',
    'casualty': ROOT / 'dft-road-casualty-statistics-casualty-last-5-years.csv',
    'vehicle': ROOT / 'dft-road-casualty-statistics-vehicle-last-5-years.csv',
    'guide': ROOT / 'dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx',
}
assert all(p.is_file() for p in FILES.values()), 'Put the three CSV files and the data guide in ROOT.'
SEED = 20261028
ROADS = ['M1', 'M4', 'M6', 'M25']
MODELS = ['Dummy', 'Logistic Regression', 'Random Forest', 'XGBoost', 'CatBoost']
N_JOBS = min(4, os.cpu_count() or 1)  # Avoid consuming every CPU core.
INNER_FOLDS = 3
BOOTSTRAPS = 300  # Compact exploratory CIs; use >=2000 for the final, frozen manuscript run.
SHAP_SAMPLE_PER_ROAD = 400
RUN_MATCHED_COMPARISON = True
RUN_TEMPORAL = True
RUN_THREE_CLASS = False  # Secondary, optional task; implemented near the end.
SAVE_MODELS = True
REUSE_CACHED_MODELS = os.environ.get('MAJORPROJECT_REUSE_CACHE') == '1'  # Recovery only; normal reruns create a new results folder.
RUN_ID = os.environ.get('MAJORPROJECT_RUN_ID') or datetime.now().strftime('%Y%m%d_%H%M%S')
OUT = ROOT / 'outputs' / ('study_' + RUN_ID)
for folder in [OUT, OUT/'figures', OUT/'tables', OUT/'models', OUT/'splits']:
    folder.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook', palette='colorblind')
plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 300,
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
ROAD_COLORS = dict(zip(ROADS, sns.color_palette('colorblind', 4)))
MODEL_COLORS = dict(zip(MODELS, sns.color_palette('colorblind', 5)))

def savefig(fig, name):
    """Embed the figure and export both PNG and vector PDF."""
    fig.savefig(OUT/'figures'/f'{name}.png', bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.pdf', bbox_inches='tight')
    plt.show()
    plt.close(fig)

def save_table(frame, name, show=True):
    frame.to_csv(OUT/'tables'/f'{name}.csv', index=False)
    if show:
        display(frame)

def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

versions = {p: importlib.metadata.version(p) for p in
    ['numpy','pandas','scipy','scikit-learn','xgboost','catboost','shap','matplotlib','seaborn','openpyxl']}
input_manifest = [{'file':p.name, 'bytes':p.stat().st_size, 'sha256':sha256_file(p)} for p in FILES.values()]
configuration = {'seed':SEED, 'roads':ROADS, 'models':MODELS, 'inner_folds':INNER_FOLDS,
    'bootstrap_replicates':BOOTSTRAPS, 'shap_sample_per_road':SHAP_SAMPLE_PER_ROAD,
    'run_matched':RUN_MATCHED_COMPARISON, 'run_temporal':RUN_TEMPORAL,
    'run_three_class':RUN_THREE_CLASS, 'primary_metric':'average precision',
    'threshold_rule':'maximum inner out-of-fold macro-F1; tie nearest 0.5',
    'python':platform.python_version(), 'packages':versions, 'input_manifest':input_manifest}
if REUSE_CACHED_MODELS:
    previous=json.loads((OUT/'run_configuration.json').read_text(encoding='utf-8'))
    for key in ['input_manifest','seed','roads','models','inner_folds','bootstrap_replicates']:
        assert previous[key]==configuration[key], f'Cached run differs in {key}; create a new run instead.'
(OUT/'run_configuration.json').write_text(json.dumps(configuration, indent=2), encoding='utf-8')
print('Project:', ROOT)
print('Results:', OUT)
print('All eligible records are used; no synthetic data and no casualty subsampling for training.')
display(pd.DataFrame(versions.items(), columns=['Package','Version']))

# %% [markdown]
# ## 2. Read the files and verify keys before joining
# We filter collisions using **first road class = 1 (Motorway)** and first road number in {1,4,6,25}.
# This is a road-record definition, not a polygon definition: nearby A-roads are not included just because they are nearby.
# The provided modern columns already contain DfT's historical recoding; we do not mix in historical duplicates.
#
# A casualty joins to its collision once and to the relevant vehicle using **collision_index + vehicle_reference**.
# Pedestrian references identify the first striking vehicle. A missing match is retained and flagged, not silently discarded.
# The assertions stop on duplicate keys or changes to casualty count.

# %%
raw_collision = pd.read_csv(FILES['collision'], dtype={'collision_index':'string'}, low_memory=False)
raw_casualty = pd.read_csv(FILES['casualty'], dtype={'collision_index':'string'}, low_memory=False)
raw_vehicle = pd.read_csv(FILES['vehicle'], dtype={'collision_index':'string'}, low_memory=False)
# Preserve the literal category label "None"; pandas otherwise treats it as a missing cell.
guide = pd.read_excel(FILES['guide'], sheet_name=0, keep_default_na=False)
guide.columns = [str(c).strip().lower() for c in guide.columns]
assert {'table','field name','code/format','label'}.issubset(guide.columns)
assert not raw_collision.duplicated(['collision_index']).any(), 'Duplicate collision IDs: investigate input.'
assert not raw_vehicle.duplicated(['collision_index','vehicle_reference']).any(), 'Duplicate vehicle keys.'
assert not raw_casualty.duplicated(['collision_index','casualty_reference']).any(), 'Duplicate casualty keys.'
collision = raw_collision.loc[raw_collision.first_road_class.eq(1) &
    raw_collision.first_road_number.isin([1,4,6,25])].copy()
collision['motorway'] = 'M' + collision.first_road_number.astype(int).astype(str)
casualty = raw_casualty.loc[raw_casualty.collision_index.isin(collision.collision_index)].copy()
vehicle = raw_vehicle.loc[raw_vehicle.collision_index.isin(collision.collision_index)].copy()
starting_n = len(casualty)
data = casualty.merge(collision, on='collision_index', how='left', validate='many_to_one',
    suffixes=('', '_collision'))
assert data.collision_year.eq(data.collision_year_collision).all(), 'Mismatched years.'
vehicle_predictors = vehicle.rename(columns={c:'veh__'+c for c in vehicle.columns
    if c not in ['collision_index','vehicle_reference']})
data = data.merge(vehicle_predictors, on=['collision_index','vehicle_reference'],
    how='left', validate='many_to_one', indicator='_vehicle_match')
assert len(data) == starting_n
assert not data.duplicated(['collision_index','casualty_reference']).any()
invalid_targets = ~data.casualty_severity.isin([1,2,3])
invalid_n = int(invalid_targets.sum())
data = data.loc[~invalid_targets].copy().reset_index(drop=True)
data['row_id'] = np.arange(len(data))
data['target_ksi'] = data.casualty_severity.isin([1,2]).astype(int)
data['severity_label'] = data.casualty_severity.map({1:'Fatal',2:'Serious',3:'Slight'})
data['collision_date'] = pd.to_datetime(data['date'], format='%d/%m/%Y', errors='coerce')
parsed_time = pd.to_datetime(data['time'], format='%H:%M', errors='coerce')
data['hour'] = parsed_time.dt.hour
data['month'] = data.collision_date.dt.month
data['day_of_week_derived'] = data.collision_date.dt.dayofweek
audit = pd.DataFrame([
    ['Raw collisions',len(raw_collision)], ['Selected motorway collisions',len(collision)],
    ['Selected casualties before target exclusions',starting_n], ['Invalid target rows excluded',invalid_n],
    ['Final casualty rows',len(data)], ['Unmatched casualty-to-vehicle links',int(data._vehicle_match.ne('both').sum())],
    ['Missing/unparseable dates',int(data.collision_date.isna().sum())],
    ['Missing/unparseable times',int(parsed_time.isna().sum())]], columns=['Check','Count'])
save_table(audit,'data_flow_counts')
save_table(pd.crosstab(data.motorway,data.collision_year).reindex(ROADS).reset_index(),'casualties_by_road_year')
print('Coverage:', sorted(data.collision_year.unique()), '| Casualties:',len(data),
      '| Collision groups:',data.collision_index.nunique())
del raw_collision, raw_casualty, raw_vehicle

# %% [markdown]
# ## 3. An explicit feature contract: 29 core + eight extended predictors
# The model receives **only** the allow-listed fields below. IDs, coordinates, outcomes, reporting flags and other raw columns
# remain available for audits, but cannot enter a model accidentally.
# `number_of_vehicles` is included for our retrospective setting; `number_of_casualties` is excluded.
# Sex, road-user categories and other associations are not causal effects. Check subgroup performance before any operational use.

# %%
CASUALTY_FEATURES = ['age_of_casualty','sex_of_casualty','casualty_class','casualty_type',
    'car_passenger','bus_or_coach_passenger','pedestrian_location','pedestrian_movement']
COLLISION_FEATURES = ['speed_limit','road_type','junction_detail','junction_control','pedestrian_crossing',
    'light_conditions','weather_conditions','road_surface_conditions','urban_or_rural_area',
    'number_of_vehicles','hour','day_of_week_derived','month']
VEHICLE_RAW_FEATURES = ['vehicle_type','age_of_vehicle','engine_capacity_cc','propulsion_code',
    'towing_and_articulation','age_of_driver','sex_of_driver','journey_purpose_of_driver']
EXTENDED_RAW_FEATURES = ['vehicle_manoeuvre','junction_location','vehicle_location_restricted_lane',
    'skidding_and_overturning','vehicle_leaving_carriageway','first_point_of_impact',
    'hit_object_in_carriageway','hit_object_off_carriageway']
CORE = CASUALTY_FEATURES + COLLISION_FEATURES + ['veh__'+c for c in VEHICLE_RAW_FEATURES]
EXTENDED = CORE + ['veh__'+c for c in EXTENDED_RAW_FEATURES]
FEATURE_SETS = {'Core': CORE, 'Extended': EXTENDED}
NUMERIC = ['age_of_casualty','speed_limit','number_of_vehicles',
    'veh__age_of_vehicle','veh__engine_capacity_cc','veh__age_of_driver']
assert len(CORE)==29 and len(EXTENDED)==37
assert all(c in data for c in EXTENDED), 'A required modern feature is absent; check source release.'
assert len(set(EXTENDED))==len(EXTENDED)
for c in EXTENDED:
    assert not any(s in c.lower() for s in ['severity','injury_based','adjusted','collision_index',
        'latitude','longitude','road_number','casualty_reference','number_of_casualties'])

def source_field(column):
    if column.startswith('veh__'): return 'vehicle',column[5:]
    if column in CASUALTY_FEATURES: return 'casualty',column
    return 'collision',column

def pretty(column):
    return column.replace('veh__','Vehicle: ').replace('day_of_week_derived','Weekday').replace('_',' ').capitalize()

feature_contract = pd.DataFrame([{
    'feature':c, 'display_name':pretty(c), 'source':source_field(c)[0],
    'raw_field':source_field(c)[1], 'feature_set':'Core' if c in CORE else 'Extended addition',
    'treatment':'numeric' if c in NUMERIC else 'categorical',
    'availability':'retrospective collision circumstances' if c not in CORE else 'retrospective core context'
} for c in EXTENDED])
save_table(feature_contract,'feature_contract')

# %% [markdown]
# ## 4. Decode categories using the supplied guide
# Codes are labels, not measured quantities. For example, a weather code of 8 is not twice code 4.
# We preserve **not applicable**, **unknown**, and **missing** distinctions. No global rule turns every 9/99 into missing.
# We decode all categories with fixed public definitions; this does not learn anything from test outcomes.
# Imputation/scaling/encoding that estimate data-dependent parameters happen inside the training folds later.
# Some columns can be nearly constant on motorways; the training pipeline can handle this without selecting features from test data.

# %%
def code_string(value):
    if pd.isna(value): return '__MISSING__'
    try:
        f=float(value)
        return str(int(f)) if f.is_integer() else str(f)
    except (ValueError,TypeError): return str(value).strip()

codebook = {}
for (table,field), frame in guide.groupby(['table','field name'],dropna=True):
    codebook[(str(table),str(field))] = {code_string(row['code/format']):str(row['label']).strip()
        for _,row in frame.iterrows() if str(row['code/format']).strip() and str(row['label']).strip()}

unmapped_rows = []
X_all = pd.DataFrame(index=data.index)
for c in EXTENDED:
    s=data[c]
    if c in NUMERIC:
        values=pd.to_numeric(s, errors='coerce').astype(float)
        if c=='speed_limit': values=values.where(values.isin([20,30,40,50,60,70]))
        elif c in ['age_of_casualty','veh__age_of_driver']: values=values.where(values.between(0,120))
        elif c=='veh__age_of_vehicle': values=values.where(values.between(0,120))
        elif c=='number_of_vehicles': values=values.where(values>=1)
        elif c=='veh__engine_capacity_cc': values=values.where(values>0)
        X_all[c]=values
    elif c=='hour':
        X_all[c]=s.map(lambda v: f'{int(v):02d}:00' if pd.notna(v) else '__MISSING__')
    elif c=='month':
        X_all[c]=s.map(lambda v:calendar.month_abbr[int(v)] if pd.notna(v) else '__MISSING__')
    elif c=='day_of_week_derived':
        X_all[c]=s.map(lambda v:calendar.day_name[int(v)] if pd.notna(v) else '__MISSING__')
    else:
        mapping=codebook.get(source_field(c),{})
        assert mapping, f'No codebook entries for {c}'
        def decode(value):
            key=code_string(value)
            if key=='__MISSING__': return key
            label=mapping.get(key)
            if label is None: return 'UNMAPPED_CODE_'+key
            if any(t in label.lower() for t in ['data missing','out of range','no data']): return '__MISSING__'
            return label
        X_all[c]=s.map(decode).astype(str)
        unknown=X_all[c].str.startswith('UNMAPPED_CODE_')
        if unknown.any():
            unmapped_rows.append({'feature':c,'n':int(unknown.sum()),'codes':', '.join(X_all.loc[unknown,c].unique())})
assert not unmapped_rows, f'Unmapped codes require investigation, not silent recoding: {unmapped_rows}'
assert list(X_all.columns)==EXTENDED
y_all=data.target_ksi.to_numpy()
groups_all=data.collision_index.to_numpy()
missing_report=[]
for road in ROADS:
    for c in EXTENDED:
        s=X_all.loc[data.motorway.eq(road),c]
        missing=s.isna() if c in NUMERIC else s.eq('__MISSING__')
        unknown=pd.Series(False,index=s.index) if c in NUMERIC else s.str.lower().str.contains('unknown|not known|not requested',regex=True)
        missing_report.append({'motorway':road,'feature':c,'missing_fraction':missing.mean(),
            'unknown_fraction':unknown.mean(),'distinct_nonmissing':s.loc[~missing].nunique()})
missing_report=pd.DataFrame(missing_report)
save_table(missing_report,'missingness_by_road',show=False)
print('29 core / 37 extended predictors; all category codes matched the supplied guide.')
display(missing_report.groupby('feature')[['missing_fraction','unknown_fraction']].mean()
    .sort_values('unknown_fraction',ascending=False).head(10).round(3))

# %% [markdown]
# ## 5. Study geography and data composition
# Coordinates are used for this descriptive plot only. Each dot represents a **distinct collision**, not one dot per casualty.
# The figure is a coordinate plot of observed records, not a full motorway network or exposure-adjusted risk map.
# Casualty counts and KSI percentages describe police-reported injury casualties; they do not estimate collision risk per kilometre.

# %%
fig,axes=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1,1.2]})
for road in ROADS:
    s=collision.loc[collision.motorway.eq(road)]
    valid=s.location_easting_osgr.gt(0)&s.location_northing_osgr.gt(0)
    axes[0].scatter(s.loc[valid,'location_easting_osgr']/1000,s.loc[valid,'location_northing_osgr']/1000,
        s=4,alpha=.35,label=road,color=ROAD_COLORS[road],rasterized=True)
axes[0].set(xlabel='British National Grid easting (km)',ylabel='Northing (km)',title='Observed motorway collision locations')
axes[0].set_aspect('equal',adjustable='datalim');axes[0].legend(markerscale=3)
severity_counts=pd.crosstab(data.motorway,data.severity_label).reindex(index=ROADS,columns=['Fatal','Serious','Slight'],fill_value=0)
severity_pct=severity_counts.div(severity_counts.sum(axis=1),axis=0)*100
severity_pct.plot.barh(stacked=True,ax=axes[1],color=['#B34847','#D99036','#669DAA'])
axes[1].set(xlabel='Percentage of recorded casualties',ylabel='',title='Natural severity distribution')
axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3,frameon=False)
for i,road in enumerate(ROADS):
    axes[1].text(101,i,f'n={severity_counts.loc[road].sum():,}',va='center',fontsize=9)
axes[1].set_xlim(0,120)
fig.tight_layout();savefig(fig,'01_geography_and_severity')
summary=severity_counts.reset_index()
summary['collisions']=summary.motorway.map(data.groupby('motorway').collision_index.nunique())
summary['casualties']=summary[['Fatal','Serious','Slight']].sum(axis=1)
summary['KSI_percent']=100*(summary.Fatal+summary.Serious)/summary.casualties
save_table(summary,'dataset_summary')
fig,axes=plt.subplots(1,2,figsize=(12,4))
annual=pd.crosstab(data.collision_year,data.motorway).reindex(columns=ROADS)
annual.plot(ax=axes[0],marker='o',color=[ROAD_COLORS[r] for r in ROADS])
axes[0].set(title='Included casualties by year',xlabel='Year',ylabel='Casualties')
axes[0].set_xticks(annual.index)
heat=pd.crosstab(data.collision_date.dt.dayofweek,data['hour']).reindex(index=range(7),columns=range(24),fill_value=0)
sns.heatmap(heat,ax=axes[1],cmap='Blues',yticklabels=list(calendar.day_abbr),cbar_kws={'label':'Casualties'})
axes[1].set(title='Weekday × hour: recorded casualty counts',xlabel='Hour',ylabel='')
fig.tight_layout();savefig(fig,'02_temporal_descriptions')

# %% [markdown]
# ## 6. Draw the workflow and train/test separation
# In each outer experiment, an entire motorway is held out. The three remaining roads supply all tuning and threshold selection.
# Inner cross-validation uses collision groups: passengers or pedestrians from one collision cannot cross its train/validation boundary.
# The primary inner protocol is collision-grouped CV, not an independent spatial holdout; test inner geographic CV as a future sensitivity analysis.

# %%
fig,axes=plt.subplots(1,2,figsize=(13,4.5))
ax=axes[0];ax.axis('off')
boxes=[('Casualty + collision + linked vehicle\nValidate joins; one row per casualty',.84),
       ('Hold out one whole motorway\nFit preprocessing only inside training folds',.59),
       ('Tune on grouped training folds\nSelect threshold from training OOF predictions',.34),
       ('Refit on the three training motorways\nEvaluate untouched motorway; export all results',.09)]
for text,y in boxes:
    patch=FancyBboxPatch((.04,y),.92,.14,boxstyle='round,pad=0.015',facecolor='#E5EFF2',edgecolor='#456A75')
    ax.add_patch(patch);ax.text(.5,y+.07,text,ha='center',va='center',fontsize=9)
for a,b in zip(boxes,boxes[1:]):
    ax.add_patch(FancyArrowPatch((.5,a[1]),(.5,b[1]+.15),arrowstyle='->',mutation_scale=15,color='#456A75'))
matrix=np.ones((4,4),int);np.fill_diagonal(matrix,0)
sns.heatmap(matrix,annot=np.where(matrix==0,'TEST','TRAIN'),fmt='',cbar=False,
    cmap=sns.color_palette(['#D6E4EF','#74A895'],as_cmap=True),ax=axes[1],
    xticklabels=ROADS,yticklabels=[f'Hold out {r}' for r in ROADS],linewidths=2)
axes[1].set_title('Outer leave-one-motorway-out experiments')
fig.tight_layout();savefig(fig,'03_workflow_and_splits')

# %% [markdown]
# ## 7. Describe distribution differences and recording differences
# The panels compare feature distributions. Percentages are within motorway, so unequal road sample sizes do not dominate.
# Jensen–Shannon distance is a descriptive measure: 0 means identical distributions, larger values indicate more difference.
# Numeric features use fixed, declared bins, not bins chosen to maximize a test-set effect.
# With only four roads, do not fit a persuasive-looking regression claiming that shift *causes* performance loss.
# Reporting-system flags are audited but never fitted as predictors.

# %%
distribution_features=['speed_limit','light_conditions','veh__vehicle_type','age_of_casualty']
fig,axes=plt.subplots(2,2,figsize=(13,9))
for c,ax in zip(distribution_features,axes.flat):
    if c=='age_of_casualty':
        for road in ROADS:
            s=X_all.loc[data.motorway.eq(road),c].dropna()
            ax.hist(s,bins=np.arange(0,111,10),weights=np.ones(len(s))/max(1,len(s)),histtype='step',
                linewidth=2,label=road,color=ROAD_COLORS[road])
        ax.set(ylabel='Proportion of known ages',xlabel='Casualty age')
    else:
        s=X_all[c].fillna('__MISSING__').astype(str)
        if c=='veh__vehicle_type':
            # A display-only top-six grouping; it does not modify model features.
            top=s.value_counts().head(6).index;s=s.where(s.isin(top),'Other types (display only)')
        dist=pd.crosstab(s,data.motorway,normalize='columns').reindex(columns=ROADS)
        dist.plot.barh(ax=ax,color=[ROAD_COLORS[r] for r in ROADS],legend=False)
        ax.set(ylabel='',xlabel='Within-motorway proportion')
    ax.set_title(pretty(c));ax.legend(ROADS,fontsize=8)
fig.tight_layout();savefig(fig,'04_feature_distributions')
shift_features=['speed_limit','light_conditions','weather_conditions','road_surface_conditions',
    'junction_detail','casualty_class','casualty_type','veh__vehicle_type','age_of_casualty','hour']
shift_rows=[]
for c in shift_features:
    if c=='age_of_casualty':
        s=pd.cut(X_all[c],[-1,15,25,40,60,80,120],include_lowest=True).astype(str).fillna('__MISSING__')
    else:s=X_all[c].fillna('__MISSING__').astype(str)
    levels=sorted(s.unique())
    for road in ROADS:
        p=s[data.motorway.eq(road)].value_counts().reindex(levels,fill_value=0).to_numpy(float)
        q=s[data.motorway.ne(road)].value_counts().reindex(levels,fill_value=0).to_numpy(float)
        shift_rows.append({'feature':c,'motorway':road,'JS_distance':float(jensenshannon(p/p.sum(),q/q.sum(),base=2))})
shift=pd.DataFrame(shift_rows);save_table(shift,'distribution_shift',show=False)
fig,ax=plt.subplots(figsize=(8,5))
sns.heatmap(shift.pivot(index='feature',columns='motorway',values='JS_distance').reindex(columns=ROADS),
    annot=True,fmt='.2f',cmap='YlOrBr',vmin=0,vmax=1,ax=ax,cbar_kws={'label':'Jensen–Shannon distance'})
ax.set(title='Each motorway versus the three other motorways',xlabel='',ylabel='')
fig.tight_layout();savefig(fig,'05_distribution_shift')
fig,ax=plt.subplots(figsize=(8,9))
sns.heatmap(missing_report.pivot(index='feature',columns='motorway',values='missing_fraction').reindex(columns=ROADS),
    cmap='Reds',vmin=0,vmax=1,ax=ax,cbar_kws={'label':'Missing fraction'})
ax.set(title='Missingness by feature and motorway',xlabel='',ylabel='')
fig.tight_layout();savefig(fig,'06_missingness')
reporting=data.groupby(['motorway','collision_year','casualty_injury_based']).agg(
    casualties=('row_id','size'),ksi_fraction=('target_ksi','mean')).reset_index()
save_table(reporting,'reporting_system_audit')

# %% [markdown]
# ## 8. Models, preprocessing and a small declared tuning search
# All models use exactly the same eligible casualties and feature-set definitions.
# Logistic Regression, RF and XGBoost receive fold-fitted median imputation, numeric scaling and one-hot categories.
# CatBoost receives labeled categories directly and numeric NaNs through its native handling.
# Thus model comparisons compare complete, sensible pipelines, not identical encodings forced onto every algorithm.
#
# Three candidate configurations per learned model are declared below; class balancing is a candidate choice.
# This is a **compact initial benchmark**, not an exhaustive optimization or proof that an algorithm is best.
# Every candidate is evaluated on identical collision-grouped folds. Average precision (AP) selects settings.
# AP is the step-weighted precision–recall summary from `average_precision_score`; it is not a trapezoidal PR integral.
# The winning candidate's training OOF predictions select a macro-F1 threshold, never the outer test labels.

# %%
CANDIDATES = {
 'Dummy':[{'balance':False}],
 'Logistic Regression':[
    {'C':0.1,'balance':False},{'C':1.0,'balance':True},{'C':10.0,'balance':True}],
 'Random Forest':[
    {'max_depth':8,'min_samples_leaf':5,'balance':False},
    {'max_depth':None,'min_samples_leaf':5,'balance':True},
    {'max_depth':12,'min_samples_leaf':10,'balance':True}],
 'XGBoost':[
    {'max_depth':3,'learning_rate':.05,'n_estimators':250,'balance':False},
    {'max_depth':3,'learning_rate':.05,'n_estimators':250,'balance':True},
    {'max_depth':5,'learning_rate':.05,'n_estimators':250,'balance':True}],
 'CatBoost':[
    {'depth':4,'iterations':300,'learning_rate':.05,'balance':False},
    {'depth':4,'iterations':300,'learning_rate':.05,'balance':True},
    {'depth':6,'iterations':300,'learning_rate':.05,'balance':True}],
}
if REUSE_CACHED_MODELS:
    assert json.loads((OUT/'candidate_search.json').read_text(encoding='utf-8'))==CANDIDATES
(OUT/'candidate_search.json').write_text(json.dumps(CANDIDATES,indent=2),encoding='utf-8')

def make_estimator(name, params, features, multiclass=False):
    p={k:v for k,v in params.items() if k!='balance'}
    numeric=[c for c in features if c in NUMERIC]
    categorical=[c for c in features if c not in NUMERIC]
    if name=='CatBoost':
        return CatBoostClassifier(**p,loss_function='MultiClass' if multiclass else 'Logloss',
            cat_features=categorical,random_seed=SEED,thread_count=N_JOBS,verbose=False,
            allow_writing_files=False)
    if name=='Dummy': model=DummyClassifier(strategy='prior')
    elif name=='Logistic Regression': model=LogisticRegression(**p,max_iter=2500,solver='lbfgs',random_state=SEED)
    elif name=='Random Forest': model=RandomForestClassifier(**p,n_estimators=200,n_jobs=N_JOBS,random_state=SEED)
    elif name=='XGBoost':
        extra={'objective':'multi:softprob','num_class':3,'eval_metric':'mlogloss'} if multiclass else {
            'objective':'binary:logistic','eval_metric':'logloss'}
        model=XGBClassifier(**p,**extra,tree_method='hist',n_jobs=N_JOBS,random_state=SEED,
            subsample=.9,colsample_bytree=.9)
    else: raise ValueError(name)
    pre=ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                             ('scale',StandardScaler())]),numeric),
        ('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical)],
        remainder='drop',verbose_feature_names_out=True)
    return Pipeline([('preprocess',pre),('model',model)])

def fit_estimator(model,name,params,X,y):
    weights=compute_sample_weight('balanced',y) if params.get('balance',False) else None
    if name=='CatBoost':model.fit(X,y,sample_weight=weights)
    else:model.fit(X,y,model__sample_weight=weights)
    return model

def choose_threshold(y,prob):
    grid=np.linspace(.02,.98,97)
    scores=np.array([f1_score(y,prob>=t,average='macro',labels=[0,1],zero_division=0) for t in grid])
    best=np.flatnonzero(np.isclose(scores,scores.max()))
    idx=best[np.argmin(abs(grid[best]-.5))]
    return float(grid[idx])

search_records=[]
def train_selected(train_idx,name,features,experiment):
    X=X_all.loc[train_idx,features];y=y_all[train_idx];g=groups_all[train_idx]
    cv=StratifiedGroupKFold(n_splits=INNER_FOLDS,shuffle=True,random_state=SEED)
    splits=list(cv.split(X,y,g))
    for tr,va in splits:
        assert not set(g[tr]) & set(g[va]), 'Inner collision leakage.'
        assert len(np.unique(y[tr]))==2 and len(np.unique(y[va]))==2
    best=None
    for candidate_id,params in enumerate(CANDIDATES[name]):
        oof=np.full(len(y),np.nan);fold_scores=[]
        for tr,va in splits:
            model=make_estimator(name,params,features)
            fit_estimator(model,name,params,X.iloc[tr],y[tr])
            prob=model.predict_proba(X.iloc[va])[:,1]
            oof[va]=prob;fold_scores.append(average_precision_score(y[va],prob))
        assert np.isfinite(oof).all()
        score=float(np.mean(fold_scores))
        search_records.append({'experiment':experiment,'model':name,'candidate':candidate_id,
            'mean_inner_AP':score,'fold_AP':json.dumps(fold_scores),'parameters':json.dumps(params)})
        if best is None or score>best['score']:
            best={'score':score,'params':dict(params),'oof':oof.copy()}
    threshold=.5 if name=='Dummy' else choose_threshold(y,best['oof'])
    fitted=make_estimator(name,best['params'],features)
    fit_estimator(fitted,name,best['params'],X,y)
    return {'estimator':fitted,'params':best['params'],'threshold':threshold,'inner_AP':best['score'],
        'features':list(features),'train_rows':len(train_idx),'train_collisions':len(np.unique(g))}

display(pd.DataFrame([{'model':k,'candidates':len(v),'settings':json.dumps(v)} for k,v in CANDIDATES.items()]))

# %% [markdown]
# ## 9. Evaluation metrics and collision-cluster confidence intervals
# We report AP, macro-F1, balanced accuracy, KSI precision/recall/F1, ROC-AUC and Brier score.
# The dummy uses training prevalence as its predicted probability. On each test set, AP's no-skill reference is test KSI prevalence.
# The bootstrap resamples **whole collisions**, preserving dependency between casualties from the same collision.
# The intervals condition on a fitted model and one observed motorway. They do not include retuning uncertainty or justify generalization to all roads.
# The compact run uses 300 replicates. Freeze the protocol and increase this for a manuscript run.

# %%
def score_predictions(y,prob,threshold=.5,weights=None):
    pred=(np.asarray(prob)>=threshold).astype(int)
    return {'AP':average_precision_score(y,prob,sample_weight=weights),
        'macro_F1':f1_score(y,pred,average='macro',labels=[0,1],sample_weight=weights,zero_division=0),
        'balanced_accuracy':balanced_accuracy_score(y,pred,sample_weight=weights),
        'KSI_precision':precision_score(y,pred,sample_weight=weights,zero_division=0),
        'KSI_recall':recall_score(y,pred,sample_weight=weights,zero_division=0),
        'KSI_F1':f1_score(y,pred,sample_weight=weights,zero_division=0),
        'ROC_AUC':roc_auc_score(y,prob,sample_weight=weights),
        'Brier':brier_score_loss(y,prob,sample_weight=weights)}

def cluster_intervals(y,prob,pred,groups,repeats=BOOTSTRAPS,seed=SEED):
    unique,inverse=np.unique(groups,return_inverse=True);rng=np.random.default_rng(seed)
    ap=[];mf=[]
    for _ in range(repeats):
        counts=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))
        w=counts[inverse]
        if len(np.unique(y[w>0]))<2:continue
        ap.append(average_precision_score(y,prob,sample_weight=w))
        mf.append(f1_score(y,pred,average='macro',labels=[0,1],sample_weight=w,zero_division=0))
    assert len(ap)>=.9*repeats, 'Too many single-class bootstrap samples.'
    return {'AP_lo':np.quantile(ap,.025),'AP_hi':np.quantile(ap,.975),
        'macro_F1_lo':np.quantile(mf,.025),'macro_F1_hi':np.quantile(mf,.975),'bootstrap_valid':len(ap)}

def prediction_frame(indices,prob,fit,name,feature_set,protocol,road):
    frame=data.loc[indices,['row_id','collision_index','casualty_reference','motorway','collision_year',
        'casualty_severity','target_ksi']].copy()
    frame['probability_ksi']=prob;frame['prediction_ksi']=(prob>=fit['threshold']).astype(int)
    frame['threshold']=fit['threshold'];frame['model']=name;frame['feature_set']=feature_set
    frame['protocol']=protocol;frame['test_road']=road
    return frame

# %% [markdown]
# ## 10. Train and evaluate all four motorway holdouts
# This is the main training cell. Read the progress lines as it runs. No model is removed for having a weak or unexpected result.
# Each road supplies test data only in its own outer experiment. Core and extended sets are planned comparisons, not a test-selected winner.
# All split membership is exported. Models are saved only for trusted local reuse; do not load arbitrary joblib files from other sources.

# %%
fits={};prediction_parts=[];result_rows=[];split_rows=[]
cached_results={};cached_predictions=None
if REUSE_CACHED_MODELS and (OUT/'tables'/'lomo_results.csv').exists():
    cached=pd.read_csv(OUT/'tables'/'lomo_results.csv')
    cached_results={(r['feature_set'],r['motorway'],r['model']):r.to_dict() for _,r in cached.iterrows()}
    cached_predictions=pd.read_csv(OUT/'tables'/'lomo_predictions.csv',dtype={'collision_index':str})
    assert len(cached_predictions.query('feature_set=="Core" and model=="Dummy"')) <= len(data)
    previous_search=pd.read_csv(OUT/'tables'/'inner_search.csv')
    search_records=previous_search.loc[previous_search.experiment.str.startswith('LOMO|')].to_dict('records')
    print('Recovery: restoring completed outer fits from this explicitly selected run folder.')
t0=time.time()
for set_name,features in FEATURE_SETS.items():
    for road in ROADS:
        train_idx=np.flatnonzero(data.motorway.ne(road).to_numpy())
        test_idx=np.flatnonzero(data.motorway.eq(road).to_numpy())
        assert not set(groups_all[train_idx]) & set(groups_all[test_idx])
        assert set(data.loc[train_idx,'motorway'])==set(ROADS)-{road}
        if set_name=='Core':
            split_rows.extend({'protocol':'LOMO','test_road':road,'row_id':int(i),
                'collision_index':str(groups_all[i]),'role':'test' if data.loc[i,'motorway']==road else 'train'}
                for i in data.index)
        for name in MODELS:
            cache_key=(set_name,road,name)
            cache_file=OUT/'models'/f'{set_name}_{road}_{name.replace(" ","_")}.joblib'
            if cache_key in cached_results and cache_file.exists():
                fit=joblib.load(cache_file)
                assert fit['features']==features
                part=cached_predictions.query('feature_set==@set_name and model==@name and test_road==@road').copy()
                assert set(part.row_id)==set(test_idx)
                record=cached_results[cache_key]
                result_rows.append(record);fits[cache_key]=fit;prediction_parts.append(part)
                print(f'{set_name} | {road} | {name}: restored completed fit',flush=True)
                continue
            start=time.time();fit=train_selected(train_idx,name,features,f'LOMO|{set_name}|{road}')
            prob=fit['estimator'].predict_proba(X_all.loc[test_idx,features])[:,1]
            assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
            pred=prob>=fit['threshold']
            record={'protocol':'LOMO','feature_set':set_name,'motorway':road,'model':name,
                'test_casualties':len(test_idx),'test_collisions':len(np.unique(groups_all[test_idx])),
                'train_casualties':len(train_idx),'train_collisions':fit['train_collisions'],
                'KSI_prevalence':y_all[test_idx].mean(),'threshold':fit['threshold'],
                'inner_AP':fit['inner_AP'],'parameters':json.dumps(fit['params'])}
            record.update(score_predictions(y_all[test_idx],prob,fit['threshold']))
            record.update(cluster_intervals(y_all[test_idx],prob,pred,groups_all[test_idx]))
            result_rows.append(record);fits[(set_name,road,name)]=fit
            prediction_parts.append(prediction_frame(test_idx,prob,fit,name,set_name,'LOMO',road))
            if SAVE_MODELS:joblib.dump(fit,OUT/'models'/f'{set_name}_{road}_{name.replace(" ","_")}.joblib')
            print(f'{set_name:8} | {road:3} | {name:20} | AP={record["AP"]:.3f} | macro-F1={record["macro_F1"]:.3f} | {time.time()-start:.1f}s',flush=True)
        pd.DataFrame(result_rows).to_csv(OUT/'tables'/'lomo_results.csv',index=False)
        pd.concat(prediction_parts,ignore_index=True).to_csv(OUT/'tables'/'lomo_predictions.csv',index=False)
        pd.DataFrame(search_records).to_csv(OUT/'tables'/'inner_search.csv',index=False)
results=pd.DataFrame(result_rows);predictions=pd.concat(prediction_parts,ignore_index=True)
pd.DataFrame(split_rows).to_csv(OUT/'splits'/'lomo_membership.csv',index=False)
print(f'LOMO completed in {(time.time()-t0)/60:.1f} minutes.')
save_table(results[['feature_set','motorway','model','AP','AP_lo','AP_hi','macro_F1','KSI_recall','Brier']], 'main_results_display')

# %% [markdown]
# ## 11. Central results: absolute performance, uncertainty and feature-set differences
# Each point is one road/model result; whiskers are collision-cluster 95% intervals.
# The dashed horizontal line is the held-out road's KSI prevalence, the no-skill AP reference.
# A core-to-extended improvement is measured on identical casualties; show all directions, including deterioration.
# A road-average gives each motorway equal weight. Pooled scores instead give large roads more influence and are reported separately.

# %%
fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
for road,ax in zip(ROADS,axes.flat):
    part=results.query('feature_set=="Core" and motorway==@road').set_index('model').reindex(MODELS)
    for i,name in enumerate(MODELS):
        r=part.loc[name]
        ax.errorbar(i,r.AP,yerr=[[max(0,r.AP-r.AP_lo)],[max(0,r.AP_hi-r.AP)]],fmt='o',
            color=MODEL_COLORS[name],capsize=3)
    ax.axhline(part.KSI_prevalence.iloc[0],ls='--',color='gray',label='KSI prevalence')
    ax.set(title=road,ylabel='Average precision',ylim=(0,1),xticks=range(5),xticklabels=['Dummy','LR','RF','XGB','CatBoost'])
    ax.legend(fontsize=8)
fig.suptitle('Core features: performance on each unseen motorway',y=1.02)
fig.tight_layout();savefig(fig,'07_main_lomo_AP')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for metric,ax in zip(['AP','macro_F1'],axes):
    p=results.pivot(index=['motorway','model'],columns='feature_set',values=metric)
    p['Extended minus Core']=p.Extended-p.Core
    p['Extended minus Core'].unstack('model').reindex(ROADS).plot.bar(ax=ax,color=[MODEL_COLORS[n] for n in MODELS])
    ax.axhline(0,color='black',lw=1);ax.set(title=f'Extended − Core: {metric}',ylabel='Score difference',xlabel='Held-out motorway')
axes[0].legend(fontsize=8);axes[1].get_legend().remove()
fig.tight_layout();savefig(fig,'08_feature_set_comparison')
macro_average=results.groupby(['feature_set','model'])[['AP','macro_F1','KSI_recall','Brier']].mean().reset_index()
macro_average['aggregation']='Unweighted mean of four motorway scores'
pooled=[]
for (set_name,name),part in predictions.groupby(['feature_set','model']):
    # Threshold differs by outer training fold; predictions retain their actual fold-specific thresholds.
    pooled.append({'feature_set':set_name,'model':name,'aggregation':'Pooled outer predictions',
        'AP':average_precision_score(part.target_ksi,part.probability_ksi),
        'macro_F1':f1_score(part.target_ksi,part.prediction_ksi,average='macro',zero_division=0),
        'KSI_recall':recall_score(part.target_ksi,part.prediction_ksi,zero_division=0),
        'Brier':brier_score_loss(part.target_ksi,part.probability_ksi)})
save_table(pd.concat([macro_average,pd.DataFrame(pooled)],ignore_index=True),'road_average_and_pooled')

# %% [markdown]
# ## 12. Precision–recall and ROC curves
# PR curves are central for KSI detection. ROC curves are complementary and appear separately to avoid hiding minority-class performance.
# Each panel uses only that motorway's outer predictions; no curve is used to retune a threshold.

# %%
for kind in ['PR','ROC']:
    fig,axes=plt.subplots(2,2,figsize=(11,9),sharex=True,sharey=True)
    for road,ax in zip(ROADS,axes.flat):
        for name in MODELS:
            part=predictions.query('feature_set=="Core" and test_road==@road and model==@name')
            y=part.target_ksi.to_numpy();prob=part.probability_ksi.to_numpy()
            if kind=='PR':
                precision,recall,_=precision_recall_curve(y,prob)
                ax.step(recall,precision,where='post',label=f'{name}: AP {average_precision_score(y,prob):.3f}',color=MODEL_COLORS[name])
            else:
                fpr,tpr,_=roc_curve(y,prob)
                ax.plot(fpr,tpr,label=f'{name}: AUC {roc_auc_score(y,prob):.3f}',color=MODEL_COLORS[name])
        if kind=='PR':
            ax.axhline(y.mean(),ls='--',color='gray');ax.set(xlabel='KSI recall',ylabel='KSI precision')
        else:
            ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False-positive rate',ylabel='True-positive rate')
        ax.set(title=road,xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8)
    fig.tight_layout();savefig(fig,'09_precision_recall' if kind=='PR' else 'S01_ROC')

# %% [markdown]
# ## 13. Confusion matrices and calibration for a prespecified model
# CatBoost is shown here because it was selected for detailed diagnosis in advance, **not** because it necessarily wins.
# Confusion cells contain counts; the second figure normalizes each true class to show missed-KSI proportions clearly.
# Calibration checks whether, for example, predictions near 0.3 correspond to approximately 30% observed KSI.
# No post-test recalibration is fitted. Sparse high-probability bins are uncertain; the companion histogram shows support.

# %%
for normalize,label in [(None,'Counts'),('true','Proportion within true class')]:
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for road,ax in zip(ROADS,axes.flat):
        p=predictions.query('feature_set=="Core" and test_road==@road and model=="CatBoost"')
        cm=confusion_matrix(p.target_ksi,p.prediction_ksi,labels=[0,1],normalize=normalize)
        ConfusionMatrixDisplay(cm,display_labels=['Slight','KSI']).plot(ax=ax,colorbar=False,cmap='Blues',
            values_format='.2f' if normalize else 'd')
        ax.set_title(f'{road} | threshold {p.threshold.iloc[0]:.2f}')
    fig.suptitle(f'CatBoost core confusion matrices: {label}',y=1.01)
    fig.tight_layout();savefig(fig,'10_confusion_counts' if normalize is None else 'S02_confusion_normalized')
fig,axes=plt.subplots(2,4,figsize=(15,6),gridspec_kw={'height_ratios':[2,1]})
for j,road in enumerate(ROADS):
    p=predictions.query('feature_set=="Core" and test_road==@road and model=="CatBoost"')
    observed,predicted=calibration_curve(p.target_ksi,p.probability_ksi,n_bins=8,strategy='quantile')
    axes[0,j].plot(predicted,observed,'o-',color=ROAD_COLORS[road])
    axes[0,j].plot([0,1],[0,1],'--',color='gray')
    axes[0,j].set(title=f'{road} | Brier {brier_score_loss(p.target_ksi,p.probability_ksi):.3f}',
        xlabel='Mean predicted KSI probability',ylabel='Observed KSI fraction',xlim=(0,1),ylim=(0,1))
    axes[1,j].hist(p.probability_ksi,bins=np.linspace(0,1,16),color=ROAD_COLORS[road],alpha=.8)
    axes[1,j].set(xlabel='Predicted KSI probability',ylabel='Casualties')
fig.tight_layout();savefig(fig,'11_calibration')

# %% [markdown]
# ## 14. Conventional pooled random benchmark — grouped by collision
# A conventional row-random split could put casualties from one collision on both sides. We use a collision-grouped 80/20 split instead.
# The whole test set is held out before tuning. This benchmark has a different test population and training size from LOMO.
# **Do not interpret a direct subtraction of these scores as a pure geographic effect.** The next section supplies a controlled companion.

# %%
gss=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED)
pooled_train,pooled_test=next(gss.split(X_all,y_all,groups_all))
assert not set(groups_all[pooled_train]) & set(groups_all[pooled_test])
random_rows=[];random_prediction_parts=[]
for name in MODELS:
    fit=train_selected(pooled_train,name,CORE,'Pooled grouped random|Core')
    prob=fit['estimator'].predict_proba(X_all.loc[pooled_test,CORE])[:,1]
    r={'model':name,'protocol':'Pooled grouped random','train_casualties':len(pooled_train),
       'test_casualties':len(pooled_test),'test_KSI_prevalence':y_all[pooled_test].mean()}
    r.update(score_predictions(y_all[pooled_test],prob,fit['threshold']))
    r.update(cluster_intervals(y_all[pooled_test],prob,prob>=fit['threshold'],groups_all[pooled_test]))
    random_rows.append(r)
    random_prediction_parts.append(prediction_frame(pooled_test,prob,fit,name,'Core','Pooled grouped random','Pooled'))
save_table(pd.DataFrame(random_rows),'pooled_grouped_random_results')
pd.concat(random_prediction_parts,ignore_index=True).to_csv(OUT/'tables'/'pooled_random_predictions.csv',index=False)
pd.DataFrame({'row_id':data.row_id,'collision_index':groups_all,
    'role':np.where(data.index.isin(pooled_test),'test','train')}).to_csv(OUT/'splits'/'pooled_random_membership.csv',index=False)

# %% [markdown]
# ## 15. Controlled companion: identical test casualties and matched training-collision count
# For each road, reserve 20% of its collisions as a common test set.
# **External:** reuse the model trained on the other three roads; those common test cases were never seen.
# **Mixed:** sample the same number of training collisions from all roads, excluding every common-test collision.
# Refit the exact external-selected settings and reuse its threshold. There is no mixed-model retuning or test-selected threshold.
# AP differences therefore compare predictions on identical labels with matched collision count and fixed specifications.
# Training casualty counts and class mix can still differ; export them and avoid claiming perfect causal isolation.
# The paired bootstrap resamples the same collision weights for both predictions. A positive Mixed − External value favors mixed training.

# %%
def paired_cluster_delta(y,p_a,p_b,groups,repeats=BOOTSTRAPS):
    unique,inv=np.unique(groups,return_inverse=True);rng=np.random.default_rng(SEED)
    delta=[]
    for _ in range(repeats):
        w=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))[inv]
        if len(np.unique(y[w>0]))<2:continue
        delta.append(average_precision_score(y,p_b,sample_weight=w)-average_precision_score(y,p_a,sample_weight=w))
    return np.quantile(delta,[.025,.975])

matched_rows=[];matched_predictions=[];matched_membership=[]
if RUN_MATCHED_COMPARISON:
    for road in ROADS:
        road_idx=np.flatnonzero(data.motorway.eq(road).to_numpy())
        _,local_test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(
            road_idx,y_all[road_idx],groups_all[road_idx]))
        test_idx=road_idx[local_test];test_groups=set(groups_all[test_idx])
        external_idx=np.flatnonzero(data.motorway.ne(road).to_numpy())
        n_groups=len(np.unique(groups_all[external_idx]))
        pool=data.loc[~data.collision_index.isin(test_groups),'collision_index'].unique()
        selected=set(np.random.default_rng(SEED).choice(pool,size=n_groups,replace=False))
        mixed_idx=np.flatnonzero(data.collision_index.isin(selected).to_numpy())
        assert not selected & test_groups
        assert len(np.unique(groups_all[mixed_idx]))==n_groups
        assert road in set(data.loc[mixed_idx,'motorway'])
        for role,idx in [('common_test',test_idx),('external_train',external_idx),('mixed_train',mixed_idx)]:
            matched_membership.extend({'test_road':road,'role':role,'row_id':int(i),
                'collision_index':str(groups_all[i])} for i in idx)
        for name in MODELS:
            ext=fits[('Core',road,name)]
            external_prob=ext['estimator'].predict_proba(X_all.loc[test_idx,CORE])[:,1]
            mixed=make_estimator(name,ext['params'],CORE)
            fit_estimator(mixed,name,ext['params'],X_all.loc[mixed_idx,CORE],y_all[mixed_idx])
            mixed_prob=mixed.predict_proba(X_all.loc[test_idx,CORE])[:,1]
            low,high=paired_cluster_delta(y_all[test_idx],external_prob,mixed_prob,groups_all[test_idx])
            r={'motorway':road,'model':name,'external_AP':average_precision_score(y_all[test_idx],external_prob),
                'mixed_AP':average_precision_score(y_all[test_idx],mixed_prob),'delta_lo':low,'delta_hi':high,
                'common_test_casualties':len(test_idx),'training_collisions_each':n_groups,
                'external_train_casualties':len(external_idx),'mixed_train_casualties':len(mixed_idx),
                'external_train_KSI':y_all[external_idx].mean(),'mixed_train_KSI':y_all[mixed_idx].mean()}
            r['mixed_minus_external_AP']=r['mixed_AP']-r['external_AP'];matched_rows.append(r)
            matched_predictions.extend({'row_id':int(i),'collision_index':str(groups_all[i]),'motorway':road,
                'model':name,'target_ksi':int(y_all[i]),'external_probability':float(a),'mixed_probability':float(b)}
                for i,a,b in zip(test_idx,external_prob,mixed_prob))
    matched=pd.DataFrame(matched_rows)
    save_table(matched,'matched_test_comparison')
    pd.DataFrame(matched_predictions).to_csv(OUT/'tables'/'matched_predictions.csv',index=False)
    pd.DataFrame(matched_membership).to_csv(OUT/'splits'/'matched_membership.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharey=True)
    for road,ax in zip(ROADS,axes.flat):
        p=matched.loc[matched.motorway.eq(road)].set_index('model').reindex(MODELS)
        for i,name in enumerate(MODELS):
            r=p.loc[name];d=r.mixed_minus_external_AP
            ax.errorbar(i,d,yerr=[[max(0,d-r.delta_lo)],[max(0,r.delta_hi-d)]],fmt='o',capsize=3,color=MODEL_COLORS[name])
        ax.axhline(0,color='black',lw=1)
        ax.set(title=road,ylabel='Mixed − external AP',xticks=range(5),xticklabels=['Dummy','LR','RF','XGB','CatBoost'])
    fig.suptitle('Same test casualties; matched training-collision count; fixed model settings',y=1.02)
    fig.tight_layout();savefig(fig,'12_matched_generalization_comparison')
else:
    print('Controlled companion disabled in configuration; do not claim a controlled geographic gap.')

# %% [markdown]
# ## 16. SHAP on held-out motorway predictions
# We explain the **Core CatBoost** model in all four folds, irrespective of its ranking.
# Native CatBoost Tree SHAP uses the fitted trees' training distribution; no held-out data are fitted as a background or calibrator.
# The output scale is the model's **raw KSI log-odds**, not probability points. Contributions plus the base value must reconstruct the raw prediction.
# We use reproducible uniform samples of up to 400 held-out casualties per road for manageable runtime.
# Explanations describe this sample, fitted model and reference distribution. Correlated predictors can share importance.
# Differences across roads mix changes in the fitted model, its training reference and the evaluated casualty population.
# They do not establish causal effects or prove that a variable is universally stable.

# %%
shap_samples={};shap_arrays={};shap_bases={};importance_rows=[]
for road in ROADS:
    fit=fits[('Core',road,'CatBoost')]
    idx=np.flatnonzero(data.motorway.eq(road).to_numpy())
    idx=np.sort(np.random.default_rng(SEED).choice(idx,size=min(len(idx),SHAP_SAMPLE_PER_ROAD),replace=False))
    sample=X_all.loc[idx,CORE]
    pool=Pool(sample,cat_features=[c for c in CORE if c not in NUMERIC])
    native=fit['estimator'].get_feature_importance(pool,type='ShapValues',thread_count=N_JOBS)
    values=native[:,:-1];base=native[:,-1]
    raw=fit['estimator'].predict(sample,prediction_type='RawFormulaVal')
    assert np.allclose(values.sum(axis=1)+base,raw,atol=1e-5), 'SHAP additivity failed.'
    shap_samples[road]=sample;shap_arrays[road]=values;shap_bases[road]=base
    sample_export=sample.copy();sample_export.insert(0,'row_id',idx)
    sample_export.to_csv(OUT/'tables'/f'shap_sample_{road}.csv',index=False)
    np.savez_compressed(OUT/'tables'/f'shap_values_{road}.npz',values=values,base=base,row_ids=idx,features=np.array(CORE))
    importance_rows.extend({'motorway':road,'feature':c,'mean_abs_SHAP':float(a)}
        for c,a in zip(CORE,np.abs(values).mean(axis=0)))
importance=pd.DataFrame(importance_rows)
save_table(importance,'SHAP_importance',show=False)
importance_matrix=importance.pivot(index='feature',columns='motorway',values='mean_abs_SHAP').reindex(columns=ROADS)
# Display ordering only, chosen by average importance after evaluation. It does not modify fitted models.
top_features=importance_matrix.mean(axis=1).sort_values(ascending=False).head(12).index.tolist()
fig,axes=plt.subplots(2,2,figsize=(13,10),sharex=True,sharey=True)
rng=np.random.default_rng(SEED)
for road,ax in zip(ROADS,axes.flat):
    sample=shap_samples[road];values=shap_arrays[road]
    for j,c in enumerate(top_features[::-1]):
        v=values[:,CORE.index(c)];jitter=rng.uniform(-.25,.25,len(v))
        if c in NUMERIC:
            z=sample[c].to_numpy(float);known=np.isfinite(z)
            # Color is scaled within feature; it conveys values only for genuinely numeric predictors.
            lo,hi=np.nanquantile(z,[.05,.95]) if known.any() else (0,1)
            color=np.clip((np.nan_to_num(z,nan=lo)-lo)/max(hi-lo,1e-9),0,1)
            ax.scatter(v,j+jitter,c=color,cmap='coolwarm',vmin=0,vmax=1,s=8,alpha=.6,rasterized=True)
        else:ax.scatter(v,j+jitter,color='#668793',s=8,alpha=.45,rasterized=True)
    ax.axvline(0,color='gray',lw=1)
    ax.set(title=road,xlabel='SHAP contribution to KSI log-odds',yticks=range(len(top_features)),
        yticklabels=[pretty(c) for c in top_features[::-1]])
fig.suptitle('Held-out SHAP distributions: numeric values blue → red; categories neutral',y=1.01)
fig.tight_layout();savefig(fig,'13_SHAP_distributions')
fig,axes=plt.subplots(1,2,figsize=(13,8))
sns.heatmap(importance_matrix.loc[top_features],annot=True,fmt='.2f',cmap='Blues',ax=axes[0],
    cbar_kws={'label':'Mean absolute SHAP (log-odds)'})
ranks=importance_matrix.rank(ascending=False,method='average')
sns.heatmap(ranks.loc[top_features],annot=True,fmt='.0f',cmap='Blues_r',vmin=1,vmax=len(CORE),ax=axes[1],
    cbar_kws={'label':'Rank (1 = highest)'})
axes[0].set(title='Importance magnitude',xlabel='',ylabel='');axes[1].set(title='Importance ranks',xlabel='',ylabel='')
fig.tight_layout();savefig(fig,'14_SHAP_stability')
rank_similarity=importance_matrix.corr(method='spearman')
save_table(rank_similarity.reset_index(),'SHAP_rank_correlations')
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for road in ROADS:
    s=shap_samples[road];v=shap_arrays[road]
    for c,ax in zip(['age_of_casualty','speed_limit'],axes):
        ax.scatter(s[c],v[:,CORE.index(c)],s=9,alpha=.35,color=ROAD_COLORS[road],label=road,rasterized=True)
        ax.axhline(0,color='gray',lw=1);ax.set(xlabel=pretty(c),ylabel='SHAP contribution (log-odds)')
for ax in axes:ax.legend(fontsize=8)
fig.tight_layout();savefig(fig,'S03_SHAP_numeric_dependence')
# A reproducible example, not a hand-picked success story: first sampled M1 casualty.
road='M1';sample=shap_samples[road]
explanation=shap.Explanation(values=shap_arrays[road][0],base_values=shap_bases[road][0],
    data=sample.iloc[0].to_numpy(),feature_names=[pretty(c) for c in CORE])
shap.plots.waterfall(explanation,max_display=10,show=False)
fig=plt.gcf();fig.suptitle('Example explanation: first sampled M1 casualty',y=1.02)
savefig(fig,'S04_SHAP_example_waterfall')

# %% [markdown]
# ## 17. Optional time-forward robustness experiment
# When enabled, train on all selected roads in years before the latest observed year and test on that latest year.
# This evaluates future-year transfer on these roads, not simultaneously an unseen road and year.
# Hyperparameters and thresholds are again selected inside the earlier training data only.

# %%
temporal_rows=[]
if RUN_TEMPORAL:
    latest=int(data.collision_year.max())
    tr=np.flatnonzero(data.collision_year.lt(latest).to_numpy())
    te=np.flatnonzero(data.collision_year.eq(latest).to_numpy())
    assert not set(groups_all[tr]) & set(groups_all[te])
    for name in MODELS:
        fit=train_selected(tr,name,CORE,f'Temporal|Core|{latest}')
        prob=fit['estimator'].predict_proba(X_all.loc[te,CORE])[:,1]
        r={'model':name,'test_year':latest,'train_casualties':len(tr),'test_casualties':len(te)}
        r.update(score_predictions(y_all[te],prob,fit['threshold']))
        r.update(cluster_intervals(y_all[te],prob,prob>=fit['threshold'],groups_all[te]))
        temporal_rows.append(r)
        prediction_frame(te,prob,fit,name,'Core','Temporal',str(latest)).to_csv(
            OUT/'tables'/f'temporal_predictions_{name.replace(" ","_")}.csv',index=False)
    temporal=pd.DataFrame(temporal_rows);save_table(temporal,'temporal_results')
    fig,ax=plt.subplots(figsize=(9,4))
    ax.bar(temporal.model,temporal.AP,color=[MODEL_COLORS[n] for n in temporal.model])
    ax.axhline(y_all[te].mean(),color='gray',ls='--',label='Test KSI prevalence')
    ax.set(title=f'Train earlier years → test {latest}',ylabel='Average precision',ylim=(0,1));ax.legend()
    fig.tight_layout();savefig(fig,'S05_time_forward')
    pd.DataFrame({'row_id':data.row_id,'collision_index':groups_all,
        'role':np.where(data.collision_year.eq(latest),'test','train')}).to_csv(OUT/'splits'/'temporal_membership.csv',index=False)
else:print('Time-forward robustness experiment disabled in configuration.')

# %% [markdown]
# ## 18. Optional three-class severity experiment
# Set `RUN_THREE_CLASS=True` near the top and rerun to evaluate Fatal, Serious and Slight with the same four model families.
# The minority fatal class is small; show class support and per-class scores, not just a pooled accuracy.
# This optional task uses Core features and selects settings by inner macro-F1. It has no binary threshold.
# Its purpose and tuning criterion are different from the primary KSI experiment; do not mix the two leaderboards.

# %%
three_class_rows=[]
if RUN_THREE_CLASS:
    y3=data.casualty_severity.map({1:0,2:1,3:2}).to_numpy()
    for road in ROADS:
        tr=np.flatnonzero(data.motorway.ne(road).to_numpy());te=np.flatnonzero(data.motorway.eq(road).to_numpy())
        folds=list(StratifiedGroupKFold(INNER_FOLDS,shuffle=True,random_state=SEED).split(X_all.loc[tr],y3[tr],groups_all[tr]))
        for name in MODELS:
            best_score=-np.inf;best_params=None
            for params in CANDIDATES[name]:
                fold_scores=[]
                for a,b in folds:
                    assert not set(groups_all[tr[a]]) & set(groups_all[tr[b]])
                    model=make_estimator(name,params,CORE,multiclass=True)
                    fit_estimator(model,name,params,X_all.loc[tr[a],CORE],y3[tr[a]])
                    p=np.asarray(model.predict(X_all.loc[tr[b],CORE])).ravel().astype(int)
                    fold_scores.append(f1_score(y3[tr[b]],p,average='macro',labels=[0,1,2],zero_division=0))
                if np.mean(fold_scores)>best_score:best_score=float(np.mean(fold_scores));best_params=params
            model=make_estimator(name,best_params,CORE,multiclass=True)
            fit_estimator(model,name,best_params,X_all.loc[tr,CORE],y3[tr])
            pred=np.asarray(model.predict(X_all.loc[te,CORE])).ravel().astype(int)
            precision=np.asarray([precision_score(y3[te]==k,pred==k,zero_division=0) for k in range(3)])
            recall=np.asarray([recall_score(y3[te]==k,pred==k,zero_division=0) for k in range(3)])
            for k,label in enumerate(['Fatal','Serious','Slight']):
                three_class_rows.append({'motorway':road,'model':name,'class':label,'support':int((y3[te]==k).sum()),
                    'precision':precision[k],'recall':recall[k],'F1':f1_score(y3[te]==k,pred==k,zero_division=0),
                    'macro_F1':f1_score(y3[te],pred,average='macro',labels=[0,1,2],zero_division=0),
                    'parameters':json.dumps(best_params)})
            pd.DataFrame({'row_id':te,'collision_index':groups_all[te],'true_class':y3[te],
                'predicted_class':pred}).to_csv(OUT/'tables'/f'three_class_{road}_{name.replace(" ","_")}.csv',index=False)
    three_class=pd.DataFrame(three_class_rows);save_table(three_class,'three_class_results')
    fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for label,ax in zip(['Fatal','Serious','Slight'],axes):
        p=three_class.loc[three_class['class'].eq(label)].pivot(index='motorway',columns='model',values='F1')
        p.reindex(index=ROADS,columns=MODELS).plot.bar(ax=ax,legend=False,color=[MODEL_COLORS[n] for n in MODELS])
        ax.set(title=label,ylabel='Class F1',ylim=(0,1),xlabel='')
    axes[-1].legend(fontsize=7,bbox_to_anchor=(1.02,1));fig.tight_layout();savefig(fig,'S06_three_class_F1')
else:print('Three-class task not executed. Its results are not implied by the binary KSI run.')

# %% [markdown]
# ## 19. Validate the delivered outputs and write a run summary
# These checks verify row coverage, prediction bounds, key separation and the planned experiment count.
# They do not prove the absence of every possible data problem. Investigate large single-feature performance, unusual missingness,
# source revisions and reporting differences before treating the outputs as final publication evidence.

# %%
assert len(results)==len(FEATURE_SETS)*len(ROADS)*len(MODELS)
for set_name in FEATURE_SETS:
    for name in MODELS:
        p=predictions.query('feature_set==@set_name and model==@name')
        assert len(p)==len(data) and p.row_id.is_unique
        assert set(p.row_id)==set(data.row_id)
        assert np.isfinite(p.probability_ksi).all() and p.probability_ksi.between(0,1).all()
assert set(results.model)==set(MODELS)
assert all('severity' not in c for c in EXTENDED)
pd.DataFrame(search_records).to_csv(OUT/'tables'/'inner_search.csv',index=False)
integrity={'status':'passed','casualties':len(data),'distinct_collisions':data.collision_index.nunique(),
    'outer_result_rows':len(results),'core_features':len(CORE),'extended_features':len(EXTENDED),
    'all_models_reported':True,'one_outer_prediction_per_casualty_per_model_per_set':True,
    'input_hashes_unchanged':all(sha256_file(p)==entry['sha256'] for p,entry in zip(FILES.values(),input_manifest)),
    'three_class_executed':RUN_THREE_CLASS,'temporal_executed':RUN_TEMPORAL}
assert integrity['input_hashes_unchanged'], 'An input file changed during this run.'
(OUT/'integrity_checks.json').write_text(json.dumps(integrity,indent=2),encoding='utf-8')
lines=['# Run summary',f'Run: {RUN_ID}',f'Casualties: {len(data):,}; collisions: {data.collision_index.nunique():,}',
    'Primary task: retrospective casualty-level KSI classification.',
    'All four model families and the dummy are reported; model settings were selected inside training folds.',
    f'Cluster bootstrap replicates: {BOOTSTRAPS}; increase for a frozen manuscript run.',
    'Mean LOMO AP (equal motorway weighting), Core:']
for _,r in macro_average.query('feature_set=="Core"').sort_values('AP',ascending=False).iterrows():
    lines.append(f'- {r["model"]}: {r["AP"]:.4f}')
if matched_rows:
    lines.append('Controlled companion: mean Mixed minus External AP across four road test sets:')
    for name,value in pd.DataFrame(matched_rows).groupby('model').mixed_minus_external_AP.mean().items():
        lines.append(f'- {name}: {value:+.4f}')
lines.extend(['','These are observations from a compact initial search, not proof of algorithm superiority.',
    'Four roads are four geographic domains; casualty bootstrap CIs do not represent uncertainty over all motorways.',
    'No causal feature claims, pre-collision warning claims, or emergency-response validation are established.'])
(OUT/'RUN_SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')
(ROOT/'outputs'/'LATEST_RUN.txt').write_text(str(OUT),encoding='utf-8')
display(Markdown('\n'.join(lines)))
print('Integrity checks passed. Figures:',len(list((OUT/'figures').glob('*.png'))))
print('Results folder:',OUT)

# %% [markdown]
# ## 20. Interpretation checklist and references
# - Interpret AP against each road's KSI prevalence and retain all model results.
# - Report absolute scores alongside differences; distinguish road-average and pooled summaries.
# - A mixed-vs-external difference does not isolate a pure geographic cause: training casualty counts, population and recording practices can still differ.
# - KSI labels may differ with injury-based reporting adoption. Inspect the exported reporting audit; restriction to consistently reported records is a sensitivity analysis to plan before further testing.
# - The map is record coverage, not a danger map. No traffic-exposure denominator is available here.
# - SHAP explains fitted predictions. Numeric color scales are meaningful; arbitrary category codes are not treated as continuous colors.
# - The default run is binary. Three-class results exist only when that optional cell is enabled and successfully executed.
# - This notebook uses no SMOTE. Class weighting is compared within the declared search; any later oversampling must stay inside training folds and respect categorical features.
# - Before submission: review source revisions, justify the selected road population, increase bootstrap replicates, assess tuning-search adequacy, and preserve the frozen analysis and all exclusions.
#
# **Primary documentation**
# - [DfT road safety open data and codebook](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data)
# - [DfT STATS20 completion instructions](https://assets.publishing.service.gov.uk/media/6925a35433d088f6d5da2cf0/STATS20_2024_specification.pdf)
# - [DfT severity adjustment guidance](https://www.gov.uk/government/publications/guide-to-severity-adjustments-for-reported-road-casualty-statistics)
# - [Scikit-learn: avoiding leakage](https://scikit-learn.org/stable/common_pitfalls.html)
# - [Scikit-learn: StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
# - [CatBoost SHAP documentation](https://catboost.ai/docs/en/concepts/shap-values)
# - [SHAP TreeExplainer and reference distributions](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)
#
# **Figure precedents; our outputs are newly generated from the provided data**
# - [Gan et al. (2020): UK severity prediction](https://onlinelibrary.wiley.com/doi/10.1155/2020/1257627)
# - [Obasi & Benson (2023): UK severity prediction](https://pubmed.ncbi.nlm.nih.gov/37560691/)
# - [Le (2026): UK KSI prediction, PR/calibration/SHAP](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347873)
# - [Khanum et al. (2025): Indian highway severity framework](https://doi.org/10.1016/j.mex.2025.103728)
