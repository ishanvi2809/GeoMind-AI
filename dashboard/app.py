import sys
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data' / 'processed'
REPORTS = ROOT / 'reports'
st.set_page_config(page_title='GeoMind AI', page_icon='🌍', layout='wide')
st.markdown('''<style>
.stApp {background:#0e1726;color:#e2e8f0;color-scheme:dark}
[data-testid="stSidebar"] {background:#172437}
[data-testid="stMetric"] {background:#1e293b;padding:16px;border-radius:10px;border:1px solid #334155}
h1,h2,h3 {color:#e2e8f0!important}
.block-container {padding:2.5rem 2rem 1.5rem;max-width:1600px}
h1 {font-size:2.15rem!important} h2 {font-size:1.55rem!important} h3 {font-size:1.2rem!important}
[data-testid="stMetricValue"] {font-size:1.65rem!important}
[data-testid="stMetric"] {padding:12px;min-height:100px}
[data-testid="stSidebar"] {max-width:290px}
[data-testid="stVerticalBlock"] {gap:.85rem}
</style>''', unsafe_allow_html=True)

@st.cache_data
def read_csv(name):
    return pd.read_csv(DATA / name)

@st.cache_data
def read_json(name):
    return json.loads((DATA / name).read_text(encoding='utf-8'))

try:
    d = read_csv('delhi_environmental_risk_2025.csv')
    summary = read_csv('environmental_risk_summary.csv')
    priority = read_csv('environmental_priority_grids.csv').sort_values('Environmental_Stress_Index', ascending=False)
    meta = read_json('environmental_risk_metadata.json')
except Exception as exc:
    st.error(f'Unable to load project data: {exc}')
    st.stop()

YEARS = list(range(2020, 2026))
ORDER = ['Very Low','Low','Moderate','High','Very High']
COLORS = dict(zip(ORDER,['#15803d','#84cc16','#fbbf24','#f97316','#dc2626']))

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#0e1726', plot_bgcolor='#172437', margin=dict(l=15,r=15,t=40,b=15))
    st.plotly_chart(fig, use_container_width=True)

def pretty(value):
    return str(value).replace('_km2', ' (km²)').replace('_pct', ' (%)').replace('_Percentage', ' (%)').replace('_', ' ')

def display_table(frame):
    view = frame.copy()
    view.columns = [pretty(c) for c in view.columns]
    for c in view.select_dtypes(include='object'):
        if c in ('Dominant Stress Indicator',):
            view[c] = view[c].map(lambda v: pretty(v) if pd.notna(v) else v)
    st.dataframe(view.round(4), hide_index=True, use_container_width=True)

def metadata_table(values):
    rows = [{'Parameter': pretty(k), 'Value': json.dumps(v, ensure_ascii=False) if isinstance(v,(dict,list)) else str(v)} for k,v in values.items()]
    display_table(pd.DataFrame(rows, columns=['Parameter','Value']))

def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items):
        col.metric(label,value)

def grid_map(frame, field, label, categorical=False, scale='Viridis', bounds=None):
    frame = frame.dropna(subset=['Latitude','Longitude',field]).copy()
    if frame.empty:
        st.info('No matching valid grid cells.')
        return
    args = dict(data_frame=frame,lat='Latitude',lon='Longitude',color=field,hover_name='Grid_ID',hover_data={'Latitude':':.4f','Longitude':':.4f',field:True},zoom=9,center={'lat':28.65,'lon':77.10},height=490,labels={field:label})
    if categorical:
        args.update(color_discrete_map=COLORS if field=='Environmental_Risk_Category' else {},category_orders={field:ORDER} if field=='Environmental_Risk_Category' else {})
    else:
        args.update(color_continuous_scale=scale,range_color=bounds)
    if hasattr(px,'scatter_map'):
        fig=px.scatter_map(**args,map_style='open-street-map')
    else:
        fig=px.scatter_mapbox(**args,mapbox_style='open-street-map')
    fig.update_traces(marker=dict(size=9,opacity=.85))
    fig.update_layout(margin=dict(l=0,r=0,t=0,b=0),template='plotly_dark',paper_bgcolor='#0e1726', legend=dict(orientation='h', y=-0.03, x=0))
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Markers represent grid centroids, not exact grid boundaries. Street tiles require internet access.')

def report(name):
    p=REPORTS/name
    if not p.exists():
        st.warning(f'Report missing: {name}')
        return
    if p.suffix=='.png':
        st.image(str(p),use_container_width=True)
    else:
        components.html(p.read_text(encoding='utf-8'),height=650,scrolling=True)
        st.caption('Original satellite map. External imagery and tiles may require internet access or refreshed Earth Engine tile credentials.')
        st.download_button('Download original HTML map',p.read_bytes(),file_name=p.name,mime='text/html',key='report_'+name)

def annual(variable):
    rows=[{'Year':y,'Mean':d[f'{variable}_{y}'].mean(),'Valid cells':d[f'{variable}_{y}'].count()} for y in YEARS]
    a=pd.DataFrame(rows)
    chart(px.line(a,x='Year',y='Mean',markers=True,title=f'May {variable}: unweighted grid means'))
    display_table(a)

def table(name):
    display_table(read_csv(name))

loss=d['Loss_Area_km2'].sum()
valid=d['Valid_Area_km2'].sum()

st.sidebar.title('🌍 GeoMind AI')
st.sidebar.caption('ENVIRONMENTAL INTELLIGENCE')
page=st.sidebar.radio('Navigation',['Overview','Vegetation intelligence','Spatial hotspots','Thermal intelligence','Machine learning','Environmental risk','AI Assistant','Methodology','Data downloads'],label_visibility='collapsed')
st.sidebar.divider()
st.sidebar.caption('Delhi, India | May 2020–2025 | ~1 km grids')
st.sidebar.caption('Historical assessment • Not live monitoring')

if page=='Overview':
    st.title('Delhi environmental overview')
    st.caption('Satellite intelligence · May 2020–2025 · Unweighted grid means for LST')
    metrics([('Detected NDVI loss',f'{loss:.2f} km²'),('Grid mean LST change',f"{d['LST_Change_C'].mean():+.2f} °C"),('Priority grids',str(len(priority))),('Mean stress index',f"{d['Environmental_Stress_Index'].mean():.2f}/100")])
    left,right=st.columns([2,1])
    with left:
        st.subheader('Environmental stress map')
        grid_map(d,'Environmental_Risk_Category','Stress category',True)
    with right:
        st.subheader('Risk distribution')
        fig = px.bar(summary, y='Risk_Category', x='Grid_Cells', orientation='h', color='Risk_Category', color_discrete_map=COLORS, category_orders={'Risk_Category':ORDER}, text='Grid_Cells', labels={'Risk_Category':'Category','Grid_Cells':'Grids'})
        fig.update_layout(showlegend=False, height=350, yaxis=dict(autorange='reversed', title=None))
        fig.update_traces(textposition='auto')
        chart(fig)
        st.caption(f'{loss/valid*100:.2f}% of valid observed area experienced detected NDVI loss. This is not confirmed deforestation.')
    st.subheader('Priority locations')
    display_table(priority[['Latitude','Longitude','Environmental_Stress_Index','Dominant_Stress_Indicator','High_Priority_Stability_pct']])

elif page=='Vegetation intelligence':
    st.title('Vegetation intelligence')
    year=st.selectbox('Observation year',YEARS,index=5)
    metrics([('Mean NDVI',f"{d[f'NDVI_{year}'].mean():.3f}"),('Loss (2020–25)',f'{loss:.2f} km²'),('Recent loss (2024–25)',f"{d['Loss_Area_2024_2025_km2'].sum():.2f} km²")])
    tab1,tab2,tab3,tab4=st.tabs(['Annual NDVI','Vegetation change','Built-up index','Original maps'])
    with tab1:
        grid_map(d,f'NDVI_{year}',f'NDVI {year}',scale=['#8c510a','#dfc27d','#f6e8c3','#80cdc1','#01665e'],bounds=(-0.1,0.65))
        st.caption('Fixed display scale −0.10 to 0.65 for all years; values outside this range use endpoint colours. Hover for actual values.')
        annual('NDVI')
    with tab2:
        period=st.radio('Change period',['2020–2025','2024–2025'],horizontal=True)
        field='Loss_Percentage' if period=='2020–2025' else 'Loss_Percentage_2024_2025'
        grid_map(d,field,'Detected loss (%)',scale='YlOrRd',bounds=(0,100))
        table('vegetation_change_area_2020_2025.csv')
        st.caption('Area table above refers to 2020–2025. Pixel-level NDVI decline ≥0.10 defines detected loss; overlapping periods must not be added.')
    with tab3:
        grid_map(d,f'NDBI_{year}',f'NDBI {year}',scale='RdBu_r',bounds=(-1,1))
        annual('NDBI')
        st.caption('NDBI is a spectral built-up proxy, not proof of construction.')
    with tab4:
        name=st.selectbox('Original report',['delhi_ndvi_2024.html','delhi_vegetation_change_2020_2025.html','delhi_change_detection_2020_2025.html'])
        report(name)

elif page=='Spatial hotspots':
    st.title('Spatial vegetation-loss hotspots')
    h=d.copy()
    h['Cluster status']=h['Cluster_ID'].map(lambda x: f'Cluster {int(x)}' if pd.notna(x) and x>=0 else ('Isolated candidate' if x==-1 else 'Non-candidate'))
    clustered=h[h['Cluster_ID']>=0]
    metrics([('DBSCAN clusters',str(clustered['Cluster_ID'].nunique())),('Clustered cells',str(len(clustered))),('Clustered loss',f"{clustered['Loss_Area_km2'].sum():.2f} km²")])
    options=sorted(h['Cluster status'].unique(), key=lambda x: (0,int(x.split()[-1])) if x.startswith('Cluster ') else (1,x))
    selected=st.multiselect('Show clusters',options,default=[x for x in options if x!='Non-candidate'])
    grid_map(h[h['Cluster status'].isin(selected)],'Cluster status','Cluster',True)
    table('vegetation_hotspot_summary_2020_2025.csv')
    with st.expander('Parameter sensitivity'):
        table('hotspot_parameter_sensitivity.csv')
    with st.expander('Original hotspot map'):
        report('delhi_vegetation_hotspots_2020_2025.html')
    st.caption('DBSCAN: 1,600 m radius, minimum 3 samples, candidate loss area ≥0.15 km². Clusters are not confirmed hazard sites.')

elif page=='Thermal intelligence':
    st.title('Land surface temperature')
    year=st.selectbox('Observation year',YEARS,index=5)
    metrics([('Mean May LST (grids)',f"{d[f'LST_{year}'].mean():.2f} °C"),('2020–2025 mean change',f"{d['LST_Change_C'].mean():+.2f} °C")])
    mode=st.radio('Map layer',['Annual LST','2020–2025 change'],horizontal=True)
    if mode=='Annual LST':
        grid_map(d,f'LST_{year}','Surface temperature (°C)',scale='Inferno', bounds=(float(d[[f'LST_{y}' for y in YEARS]].min().min()), float(d[[f'LST_{y}' for y in YEARS]].max().max())))
    else:
        limit=float(d['LST_Change_C'].abs().max()) or 1
        grid_map(d,'LST_Change_C','LST change (°C)',scale='RdBu_r',bounds=(-limit,limit))
    annual('LST')
    st.caption('Dashboard values are unweighted grid means; change uses paired valid grids. The original annual LST CSV uses pixel-based regional statistics and may differ slightly.')
    st.caption('Surface temperature is not air temperature. Endpoint change is not a long-term climate trend.')
    with st.expander('Original Landsat map'):
        report('delhi_lst_2020_2025.html')

elif page=='Machine learning':
    st.title('Machine learning intelligence')
    st.caption('Historical 2024–2025 outcomes; predictors from 2020–2024. No validated future forecasts.')
    reg,clf=st.tabs(['NDVI regression','Vegetation-loss classification'])
    with reg:
        r=read_csv('ml_model_comparison.csv').sort_values('CV_RMSE')
        b=r.iloc[0]
        st.markdown(f"**Selected model: {b['Model']}**")
        metrics([('Test RMSE',f"{b['Test_RMSE']:.4f}"),('Test R²',f"{b['Test_R2']:.4f}")])
        display_table(r)
        mode=st.radio('Regression map',['Held-out predictions','Historical fitted values'],horizontal=True)
        field='Held_Out_Prediction' if mode=='Held-out predictions' else 'Fitted_NDVI_Change'
        grid_map(d,field,mode,scale='RdYlGn')
        report('ml_actual_vs_predicted.png')
        report('ml_feature_importance.png')
    with clf:
        c=read_csv('ml_classification_comparison.csv').sort_values('CV_Average_Precision',ascending=False)
        b=c.iloc[0]
        st.markdown(f"**Selected model: {b['Model']}**")
        metrics([('Test AP',f"{b['Test_Average_Precision']:.4f}"),('Test ROC-AUC',f"{b['Test_ROC_AUC']:.4f}"),('Test recall',f"{b['Test_Recall']:.1%}")])
        display_table(c)
        mode=st.radio('Classification map',['Held-out scores','Historical fitted scores'],horizontal=True)
        field='Held_Out_Classification_Score' if mode=='Held-out scores' else 'Fitted_Classification_Score'
        grid_map(d,field,mode,scale='YlOrRd',bounds=(0,1))
        st.caption('Scores are not calibrated probabilities. Fitted scores are not independent validation.')
        for name in ['ml_confusion_matrix.png','ml_precision_recall.png','ml_roc_curves.png','ml_classification_feature_importance.png']:
            report(name)
    st.caption('Models selected by training spatial cross-validation, not held-out test scores. Feature importance is not causal evidence.')

elif page=='Environmental risk':
    st.title('Environmental stress and priority mapping')
    st.caption('Citywide assessment totals (unaffected by map filters)')
    metrics([('Assessed grids',f"{d['Environmental_Stress_Index'].count():,}"),('High priority',str(len(priority))),('Robust priority',str((priority['High_Priority_Stability_pct']>=80).sum())),('Mean stability',f"{d['Risk_Category_Stability_pct'].mean():.2f}%")])
    categories=st.multiselect('Stress categories',ORDER,default=ORDER)
    filtered=d[d['Environmental_Risk_Category'].isin(categories)]
    st.caption(f'Selected categories: {len(filtered):,} grid cells')
    layer=st.selectbox('Map layer',['Risk category','Stress index','Category stability','Priority stability'])
    fields={'Risk category':'Environmental_Risk_Category','Stress index':'Environmental_Stress_Index','Category stability':'Risk_Category_Stability_pct','Priority stability':'High_Priority_Stability_pct'}
    grid_map(filtered,fields[layer],layer,layer=='Risk category',scale='YlOrRd' if layer=='Stress index' else 'Viridis',bounds=(0,100))
    st.subheader('Citywide risk distribution')
    display_table(summary)
    st.subheader('Priority grid assessment')
    if not priority.empty:
        i=st.selectbox('Select priority grid',list(range(len(priority))),format_func=lambda i:f"{i+1}. {priority.iloc[i]['Latitude']:.4f}, {priority.iloc[i]['Longitude']:.4f} | {priority.iloc[i]['Environmental_Stress_Index']:.2f}")
        row=priority.iloc[i]
        display_table(pd.DataFrame({'Indicator':[pretty(k) for k in row.index], 'Value':[str(v) for v in row.values]}))
    for name in ['environmental_indicator_contributions.png','environmental_risk_sensitivity.png','environmental_stress_histogram.png']:
        with st.expander(name.replace('_',' ').replace('.png','').title()):
            report(name)
    st.caption('Relative screening index with analyst-defined weights. Sensitivity is not statistical confidence; exposure and field verification are not included.')

elif page=='AI Assistant':
    st.title('GeoMind AI Assistant')
    st.caption('Evidence-grounded assistant · deterministic statistics · methodology retrieval · optional LLM synthesis')
    if 'geomind_chat' not in st.session_state:
        st.session_state.geomind_chat=[]
    if st.button('Clear conversation'):
        st.session_state.geomind_chat=[]
        if 'geomind_assistant' in st.session_state:
            st.session_state.geomind_assistant.clear_history()
        st.rerun()
    def show_answer(result):
        st.markdown(result['answer'])
        st.caption('Response mode: '+result.get('mode','Unknown'))
        with st.expander('Evidence and sources'):
            for source in result.get('sources',[]):
                st.write(f"[{source['id']}] {source['title']} — {source['source']}")
    for item in st.session_state.geomind_chat:
        with st.chat_message('user'):
            st.write(item['question'])
        with st.chat_message('assistant'):
            show_answer(item['result'])
    st.caption('Example: How much vegetation was lost from 2020 to 2025?')
    question=st.chat_input('Ask about Delhi environmental conditions')
    if question:
        with st.chat_message('user'):
            st.write(question)
        with st.chat_message('assistant'):
            try:
                with st.spinner('Retrieving project evidence...'):
                    if 'geomind_assistant' not in st.session_state:
                        from src.llm.assistant import GeoMindAssistant
                        st.session_state.geomind_assistant=GeoMindAssistant()
                    result=st.session_state.geomind_assistant.ask(question)
                show_answer(result)
                st.session_state.geomind_chat.append({'question':question,'result':result})
            except Exception as exc:
                st.error('Assistant unavailable. Check the knowledge base and application logs.')
                import logging
                logging.exception('GeoMind assistant error')
    st.info('Complex answers may fall back to source excerpts. Citation identifiers do not guarantee factual accuracy. Ask standalone questions.')

elif page=='Methodology':
    st.title('Methodology and limitations')
    st.markdown('''**Observation scope:** Delhi, May 2020–2025, approximately 1 km spatial grids.\n\n**Vegetation:** Sentinel-2 SR Harmonized, cloud and scene classification masking, median per-image NDVI. Detected loss is a pixel-level NDVI decline of at least 0.10.\n\n**Thermal:** Landsat 8/9 Collection 2 Level 2 surface temperature, quality masking and annual May median composites.\n\n**Built-up proxy:** NDBI derived from Sentinel-2 SWIR and NIR bands.\n\n**Spatial validation:** grouped training cross-validation and held-out spatial blocks; no future-year validation.\n\n**Risk screening:** five normalized indicators combined with analyst-defined weights. Categories use 20-point thresholds.\n\n**Limitations:** no population exposure, field validation or causal inference; grid centroids do not establish exact site boundaries. Historical ML scores are not calibrated probabilities.''')
    st.subheader('Indicator weights')
    metadata_table(meta.get('indicator_weights',{}))
    st.subheader('Normalization')
    table('risk_indicator_normalization.csv')
    st.subheader('Project metadata')
    metadata_table(meta)

elif page=='Data downloads':
    st.title('Data and analytical reports')
    folder=st.radio('File collection',['Processed datasets','Analytical reports'],horizontal=True)
    base=DATA if folder=='Processed datasets' else REPORTS
    files=sorted(p for p in base.iterdir() if p.is_file() and p.suffix in {'.csv','.json','.png','.html'} and 'original' not in p.stem and not p.stem.endswith('_t10'))
    if files:
        name=st.selectbox('Select file',[p.name for p in files])
        p=base/name
        st.download_button('Download '+name,p.read_bytes(),file_name=name,mime={'.csv':'text/csv','.json':'application/json','.png':'image/png','.html':'text/html'}[p.suffix])
        if p.suffix=='.csv':
            display_table(pd.read_csv(p).head(100))
            st.caption('Preview: first 100 rows. Download contains the full dataset.')
        elif p.suffix=='.png':
            st.image(str(p))
        elif p.suffix=='.json':
            st.json(json.loads(p.read_text(encoding='utf-8')))

st.divider()
st.caption('GeoMind AI | Historical environmental intelligence | Research and screening use')
