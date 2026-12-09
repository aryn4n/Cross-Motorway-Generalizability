from pathlib import Path
import json, os, sys, time
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

root=Path(__file__).resolve().parent
os.chdir(root)
os.environ['JUPYTER_PATH']=str(root/'.jupyter'/'share'/'jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'.jupyter'/'runtime')
os.environ['IPYTHONDIR']=str(root/'.jupyter'/'ipython')
os.environ['MPLCONFIGDIR']=str(root/'.jupyter'/'matplotlib')
os.environ['PYTHONIOENCODING']='utf-8'
for key in ['JUPYTER_RUNTIME_DIR','IPYTHONDIR','MPLCONFIGDIR']:
    Path(os.environ[key]).mkdir(parents=True,exist_ok=True)
path=root/'Motorway_Severity_Study.ipynb'
nb=nbformat.read(path,as_version=4)
log=root/'notebook_execution.log'
def report(message):
    line=time.strftime('%H:%M:%S')+' '+message
    print(line,flush=True)
    with log.open('a',encoding='utf-8') as handle:handle.write(line+'\n')
def started(cell,cell_index,**kwargs):
    if cell.cell_type=='code':report(f'Running code cell {cell_index+1}: '+cell.source.splitlines()[0][:90])
def finished(cell,cell_index,**kwargs):
    nbformat.write(nb,path)
    if cell.cell_type=='code':report(f'Completed code cell {cell_index+1}; outputs={len(cell.get("outputs",[]))}')
client=NotebookClient(nb,timeout=7200,kernel_name='majorproject',allow_errors=False,
    resources={'metadata':{'path':str(root)}},on_cell_start=started,on_cell_executed=finished)
try:
    client.execute()
    report('Notebook completed without execution errors.')
finally:
    nbformat.write(nb,path)
    html,_=HTMLExporter().from_notebook_node(nb)
    (root/'Motorway_Severity_Study.html').write_text(html,encoding='utf-8')
    errors=[{'cell':i+1,'name':o.get('ename'),'message':o.get('evalue')}
        for i,c in enumerate(nb.cells) for o in c.get('outputs',[]) if o.output_type=='error']
    summary={'cells':len(nb.cells),'code_cells':sum(c.cell_type=='code' for c in nb.cells),
        'executed_code_cells':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),
        'embedded_images':sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[])),
        'errors':errors}
    (root/'notebook_validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report(json.dumps(summary))
